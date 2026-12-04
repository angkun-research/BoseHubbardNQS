"""Centered, batch-normalized ridge SR for real log-amplitude NQS."""

import math
import time


def damping_at_update(initial, final, hold_updates, total_updates, step):
    """Keep the initial damping through the hold, then decay in log space."""
    if step <= hold_updates:
        return initial
    if step == total_updates:
        return final
    progress = (step - hold_updates) / (total_updates - hold_updates)
    return initial * (final / initial) ** progress


def workload(samples, parameters, requested_chunk, workspace_mib, *, spring_momentum=None):
    dimension = min(samples, parameters)
    solver = "sample" if samples < parameters else "parameter"
    # Float64 Jacobian and dense solve workspace plus float32 Jacobian blocks.
    # Model activations and backend allocations are outside this estimate.
    fixed_bytes = 8 * samples * parameters + 32 * dimension**2 + 24 * (samples + parameters)
    # Budget for the carried direction, scaled prior and shifted sample residual.
    prior_flops = 0
    if spring_momentum:
        fixed_bytes += 24 * parameters + 16 * samples
        prior_flops = 2 * samples * parameters + 2 * parameters + samples
    bytes_per_chunk_row = 16 * parameters
    limit = workspace_mib * 1024**2
    rows = min(samples, requested_chunk, (limit - fixed_bytes) // bytes_per_chunk_row)
    if rows < 1:
        raise ValueError(f"SR workspace needs at least {fixed_bytes + bytes_per_chunk_row} bytes for one Jacobian row")
    return {
        "solver": solver, "solve_dimension": dimension, "samples": samples, "parameters": parameters,
        "jacobian_chunk_requested": requested_chunk, "jacobian_chunk": rows, "jacobian_memory_throttled": (
            rows < min(samples, requested_chunk)
        ),
        "estimated_workspace_bytes": fixed_bytes + bytes_per_chunk_row * rows,
        "estimated_linear_algebra_flops": (
            2 * samples * parameters * (dimension + 1) + round(dimension**3 / 3) + prior_flops
        ),
    }


def ridge_direction(jacobian, energies, damping, solver="auto", *, overwrite=False, prior=None):
    """Solve the centered ridge equations with an optional already-decayed prior."""
    import torch

    if not math.isfinite(damping) or damping <= 0:
        raise ValueError("SR damping must be finite and positive")
    if jacobian.ndim != 2 or min(jacobian.shape) == 0 or jacobian.is_complex() or energies.is_complex():
        raise ValueError("SR needs a nonempty real Jacobian and real energies")
    samples, parameters = jacobian.shape
    if solver == "auto":
        solver = "sample" if samples < parameters else "parameter"
    if solver not in ("sample", "parameter"):
        raise ValueError("SR solver must be auto, sample, or parameter")
    with torch.no_grad():
        A = jacobian.detach().to(dtype=torch.float64, copy=not overwrite)
        energy = energies.detach().to(device=A.device, dtype=torch.float64).reshape(-1)
        if energy.numel() != samples:
            raise ValueError("SR requires one energy per Jacobian row")
        # Keep the elementwise isfinite temporaries small even near the parameter ceiling.
        finite = torch.isfinite(energy).all()
        rows_per_check = max(1, 8_000_000 // parameters)
        for block in A.split(rows_per_check):
            finite.logical_and_(torch.isfinite(block).all())
        if not finite.item():
            raise ValueError("SR requires finite Jacobian rows and one finite energy per sample")
        A.sub_(A.mean(dim=0)).div_(math.sqrt(samples))
        b = (energy - energy.mean()) * (2 / math.sqrt(samples))
        # Solve for the increment from the prior in either space.
        if prior is not None:
            if prior.shape != (parameters,) or prior.is_complex():
                raise ValueError("SPRING needs one real prior component per parameter")
            prior = prior.detach().to(device=A.device, dtype=A.dtype)
            if not torch.isfinite(prior).all().item():
                raise ValueError("SPRING prior must be finite")
            b.sub_(A @ prior)
        if solver == "sample":
            gram, rhs = A @ A.T, b
        else:
            gram, rhs = A.T @ A, A.T @ b
        gram.diagonal().add_(damping)
        factor = torch.linalg.cholesky(gram)
        reduced = torch.cholesky_solve(rhs[:, None], factor).flatten()
        direction = A.T @ reduced if solver == "sample" else reduced
        if prior is not None:
            direction = direction + prior
        if not torch.isfinite(direction).all().item():
            raise RuntimeError("non-finite centered SR direction")
        residual = torch.linalg.vector_norm(gram @ reduced - rhs).item()
    return direction, residual


def spring_step_scale(learning_rate, cap, direction_norm):
    if not math.isfinite(direction_norm):
        raise RuntimeError("non-finite SPRING direction norm")
    return min(learning_rate, cap / direction_norm) if direction_norm else learning_rate


def update(model, samples, energies, config, workspace, *, spring_state=None):
    import torch
    from vmc_utils_gpu import compute_log_psi_jacobian_vmap, occupancy_tensor_to_onehot

    def synchronize():
        if samples.is_cuda:
            torch.cuda.synchronize(samples.device)

    params = [p for p in model.parameters() if p.requires_grad]
    synchronize()
    start = time.perf_counter()
    jacobian = torch.empty((len(samples), workspace["parameters"]), dtype=torch.float64, device=samples.device)
    begin = 0
    for block in samples.split(workspace["jacobian_chunk"]):
        inputs = occupancy_tensor_to_onehot(block, config["nmax"], params[0].dtype)
        jacobian[begin:begin + len(block)].copy_(compute_log_psi_jacobian_vmap(model, inputs))
        begin += len(block)
    synchronize()
    solve_started = time.perf_counter()
    momentum = config["spring_momentum"] if spring_state is not None else 0
    previous = spring_state.get("direction") if momentum else None
    prior = momentum * previous if previous is not None else None
    direction, residual = ridge_direction(jacobian, energies, config["sr_lambda"], workspace["solver"],
                                          overwrite=True, prior=prior)
    synchronize()
    update_started = time.perf_counter()
    learning_rate = config["lr"]
    if spring_state is not None:
        norm = direction.norm().item()
        learning_rate = spring_step_scale(learning_rate, config["spring_step_cap"], norm)
    with torch.no_grad():
        begin = 0
        for param in params:
            end = begin + param.numel()
            param.add_(direction[begin:end].reshape_as(param).to(param.dtype), alpha=-learning_rate)
            begin = end
    if spring_state is None:
        norm = direction.norm().item()
    metrics = dict(workspace, jacobian_seconds=solve_started - start, solve_seconds=update_started - solve_started,
                   apply_seconds=time.perf_counter() - update_started, solve_residual_l2=residual, direction_l2=norm,
                   jacobian_rows=len(samples))
    if spring_state is not None:
        if momentum:
            spring_state["direction"] = direction
        metrics.update(effective_lr=learning_rate, applied_step_l2=learning_rate * norm)
    return metrics
