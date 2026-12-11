"""Sampled Adam and centered SR for periodic rings with fixed particle number."""

from functools import partial
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import random
import time

import torch

from ed_fit import build_model, configure_runtime
from ed_protocol import PHASES
from vmc_sr import damping_at_update, update as sr_update, workload as sr_workload
from vmc_utils_gpu import Obtain_Sampling_batch_gpu, generate_initial_state, native_vmc_update


def load_initial_checkpoint(config):
    """Read only weights from a compatible large-ring checkpoint."""
    path = Path(config["init_checkpoint"])
    contents = path.read_bytes()
    checkpoint = torch.load(BytesIO(contents), map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("arm") != "large_vmc" or checkpoint.get("schema_version") != 1:
        raise ValueError("initial checkpoint must use the large_vmc schema")
    source, step, weights = checkpoint.get("config"), checkpoint.get("step"), checkpoint.get("state_dict")
    if not isinstance(source, dict) or type(step) is not int or step < 0 or not isinstance(weights, dict):
        raise ValueError("initial checkpoint requires config, a nonnegative step and model weights")
    model_fields = ("arch", "width", "length", "nmax", "particles", "pbc", "boundary", "t", "mu")
    for key in model_fields:
        actual, expected = source.get(key), config[key]
        if actual != expected or (key in ("width", "length", "nmax", "particles", "pbc") and type(actual) is not type(expected)):
            raise ValueError(f"initial checkpoint {key}={source.get(key)!r} disagrees with requested {config[key]!r}")
    # Match the source coupling to its own phase. The target may use a different phase.
    phase = source.get("phase")
    if not isinstance(phase, str) or phase not in PHASES:
        raise ValueError("initial checkpoint must declare a supported source phase")
    coupling = PHASES[phase]
    if source.get("u_phys_over_t") != coupling or source.get("legacy_u_code") != coupling / 2:
        raise ValueError("initial checkpoint coupling disagrees with its source phase")
    if "coupling_ramp" in config:
        first = config["coupling_ramp"][0]["u_phys_over_t"]
        target = config["u_phys_over_t"]
        if not (coupling < first < target or coupling > first > target):
            raise ValueError("the first ramp coupling must be strictly between the source checkpoint and target")
    return weights, {
        "path": str(path), "sha256": hashlib.sha256(contents).hexdigest(), "arm": "large_vmc", "step": step,
        "source": {key: source[key] for key in (*model_fields, "phase", "u_phys_over_t")},
        "source_seed": source.get("seed"), "source_sampler_seed": source.get("sampler_seed"),
        "target_phase": config["phase"], "target_u_phys_over_t": config["u_phys_over_t"],
    }


def save_checkpoint(model, config, output, step, elapsed, *, coupling=None):
    if not all(torch.isfinite(param).all().item() for param in model.parameters()):
        raise RuntimeError(f"non-finite model parameters at checkpoint {step}")
    name = f"vmc-{step:06d}.pt"
    partial = output / f"{name}.tmp"
    weights = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    settings = config
    if coupling is not None and coupling != config["u_phys_over_t"]:
        # The frozen evaluator checks these fields against the requested phase.
        phase = next((name for name, value in PHASES.items() if value == coupling), config["phase"])
        settings = dict(config, phase=phase, u_phys_over_t=coupling, legacy_u_code=coupling / 2,
                        target_phase=config["phase"], target_u_phys_over_t=config["u_phys_over_t"])
    torch.save({"schema_version": 1, "config": settings, "state_dict": weights,
                "arm": "large_vmc", "step": step}, partial)
    partial.replace(output / name)
    result = {"step": step, "path": name, "elapsed_seconds_before_save": elapsed}
    if coupling is not None:
        result["u_phys_over_t"] = coupling
    return result


def sample_update_batch(model, options, walkers, steps, keep_adam_graph):
    if keep_adam_graph:
        return Obtain_Sampling_batch_gpu(model, **options, initial_states=walkers, n_steps=steps)
    trainable = [param for param in model.parameters() if param.requires_grad]
    try:
        for param in trainable:
            param.requires_grad_(False)
        return Obtain_Sampling_batch_gpu(model, **options, initial_states=walkers, n_steps=steps)
    finally:
        for param in trainable:
            param.requires_grad_(True)


def train(config, output, expected_parameters, *, initial_weights=None):
    started = time.perf_counter()
    device = configure_runtime(config)
    length, nmax, chains = config["length"], config["nmax"], config["walkers"]
    model = build_model(config["arch"], length, nmax, config["width"]).to(device).eval()
    if sum(param.numel() for param in model.parameters() if param.requires_grad) != expected_parameters:
        raise RuntimeError("model parameter count differs from the unchanged ED architecture formula")
    if initial_weights is not None:
        model.load_state_dict(initial_weights, strict=True)
    use_adam = config["optimizer"] == "adam"
    spring_state = {} if config["optimizer"] == "spring" else None
    direct_sr = config["optimizer"] == "sr"
    scheduled_lr = direct_sr and "lr_final" in config
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], foreach=False) if use_adam else None
    workspace = None if use_adam else sr_workload(chains * config["sample_steps"], expected_parameters,
                                                  config["sr_jacobian_chunk"], config["sr_workspace_mib"],
                                                  spring_momentum=config.get("spring_momentum"))
    random.seed(config["sampler_seed"])
    torch.manual_seed(config["sampler_seed"])
    walkers = [generate_initial_state(length, length, nmax) for _ in range(chains)]
    options = {"L": length, "Nmax": nmax, "t": config["t"], "U": config["legacy_u_code"], "mu": config["mu"],
               "pbc": config["pbc"], "evaluation_batch_size": config["chunk_size"]}
    jumps = {segment["first_update"]: segment["u_phys_over_t"] for segment in config.get("coupling_ramp", [])}
    active_coupling = config["ramp_source_u_phys_over_t"] if jumps else None
    if jumps:
        options["U"] = active_coupling / 2
    if "nonlocal_transfer_fraction" in config:
        from vmc_proposals import mixed_proposal

        options["Sampler"] = partial(mixed_proposal, fraction=config["nonlocal_transfer_fraction"])

    # The sampler evaluates one cached current amplitude per walker per call,
    # then one per attempted proposal and one amplitude per
    # retained configuration. All other rows in the retained call are valid
    # connected neighbors evaluated by local energy. It reuses the retained logs.
    forwarded_rows = 0

    def count_rows(_model, inputs):
        nonlocal forwarded_rows
        forwarded_rows += inputs[0].shape[0]

    hook = model.register_forward_pre_hook(count_rows)
    totals = {"attempted_proposals": 0, "burn_in_proposals": 0, "measurement_proposals": 0,
              "retained_samples": 0, "valid_local_energy_neighbor_evaluations": 0,
              "forward_amplitude_rows": 0}
    checkpoints = []
    checkpoint_seconds = 0.0
    update_seconds = 0.0
    initial_burn_in = config.get("initial_burn_in", 0)
    initial_burn_in_seconds = 0.0
    ramp_events = []
    try:
        checkpoint_started = time.perf_counter()
        checkpoints.append(save_checkpoint(model, config, output, 0, checkpoint_started - started,
                                           coupling=active_coupling))
        checkpoint_seconds += time.perf_counter() - checkpoint_started
        if initial_burn_in:
            burn_started = time.perf_counter()
            _, _, walkers, _ = Obtain_Sampling_batch_gpu(
                model, **options, initial_states=walkers, n_steps=initial_burn_in, burnin=True,
            )
            initial_proposals = chains * initial_burn_in
            if forwarded_rows != chains + initial_proposals:
                raise RuntimeError("initial burn-in forward accounting has changed")
            totals.update(initial_burn_in_proposals=initial_proposals,
                          initial_burn_in_forward_amplitude_rows=forwarded_rows)
            totals["attempted_proposals"] += initial_proposals
            totals["forward_amplitude_rows"] += forwarded_rows
            initial_burn_in_seconds = time.perf_counter() - burn_started
        with (output / "updates.jsonl").open("w", buffering=1) as history:
            for step in range(1, config["steps"] + 1):
                jump = None
                if step in jumps:
                    burn_started = time.perf_counter()
                    previous_coupling, active_coupling = active_coupling, jumps[step]
                    options["U"] = active_coupling / 2
                    forwarded_rows = 0
                    _, _, walkers, _ = Obtain_Sampling_batch_gpu(
                        model, **options, initial_states=walkers, n_steps=config["ramp_burn_in"], burnin=True,
                    )
                    proposals = chains * config["ramp_burn_in"]
                    if forwarded_rows != chains + proposals:
                        raise RuntimeError("ramp burn-in forward accounting has changed")
                    jump = {"before_update": step, "previous_u_phys_over_t": previous_coupling,
                            "u_phys_over_t": active_coupling, "proposals": proposals,
                            "forward_amplitude_rows": forwarded_rows, "wall_seconds": time.perf_counter() - burn_started}
                    ramp_events.append(jump)
                    totals["attempted_proposals"] += proposals
                    totals["forward_amplitude_rows"] += forwarded_rows
                step_started = time.perf_counter()
                forwarded_rows = 0
                discarded = chains * config["burn_in"]
                if config["burn_in"]:
                    _, _, walkers, _ = Obtain_Sampling_batch_gpu(
                        model, **options, initial_states=walkers, n_steps=config["burn_in"], burnin=True,
                    )
                    if forwarded_rows != chains + discarded:
                        raise RuntimeError("legacy burn-in forward accounting has changed")
                burn_rows = forwarded_rows
                logpsi, energies, walkers, samples = sample_update_batch(
                    model, options, walkers, config["sample_steps"], keep_adam_graph=use_adam)
                measured = chains * config["sample_steps"]
                retained = len(samples)
                if retained != measured or len(energies) != measured or logpsi.numel() != measured:
                    raise RuntimeError("legacy sampler returned unexpected retained counts")
                neighbor_rows = forwarded_rows - burn_rows - chains - measured - retained
                if not 0 <= neighbor_rows <= 2 * length * retained:
                    raise RuntimeError("legacy local-energy forward accounting is inconsistent")
                if not ((samples.sum(dim=1) == length).all() & (samples >= 0).all() & (samples <= nmax).all()).item():
                    raise RuntimeError("sampler left the requested particle sector or cutoff")
                if not (torch.isfinite(energies).all() & torch.isfinite(logpsi).all()).item():
                    raise RuntimeError(f"non-finite sampled wavefunction or energy at step {step}")
                sampling_rows = forwarded_rows
                diagnostics = {}
                if use_adam:
                    loss = native_vmc_update(model, samples, energies, length, nmax, optimizer, logpsis=logpsi)
                    if not math.isfinite(loss):
                        raise RuntimeError(f"non-finite Adam surrogate at step {step}")
                else:
                    if logpsi.requires_grad:
                        raise RuntimeError("SR unexpectedly retained the sampled Adam graph")
                    update_config = config
                    if "sr_lambda_final" in config:
                        actual_damping = damping_at_update(
                            config["sr_lambda"], config["sr_lambda_final"], config["sr_lambda_decay_after"],
                            config["steps"], step,
                        )
                        update_config = dict(config, sr_lambda=actual_damping)
                    if scheduled_lr:
                        actual_lr = damping_at_update(
                            config["lr"], config["lr_final"], config["lr_decay_after"], config["steps"], step,
                        )
                        update_config = dict(update_config, lr=actual_lr)
                    diagnostics["sr"] = sr_update(model, samples, energies, update_config, workspace,
                                                  spring_state=spring_state)
                    if direct_sr:
                        diagnostics["sr"]["lr"] = update_config["lr"]
                    if "sr_lambda_final" in config:
                        diagnostics["sr"]["damping"] = actual_damping
                mean, std = energies.double().mean().item() / length, energies.double().std(unbiased=False).item() / length
                wall = time.perf_counter() - step_started
                update_seconds += wall
                counts = {"attempted_proposals": discarded + measured, "burn_in_proposals": discarded,
                          "measurement_proposals": measured, "retained_samples": retained,
                          "valid_local_energy_neighbor_evaluations": neighbor_rows,
                          "forward_amplitude_rows": sampling_rows}
                for name, value in counts.items():
                    totals[name] += value
                if jumps:
                    diagnostics["u_phys_over_t"] = active_coupling
                if jump is not None:
                    diagnostics["ramp_burn_in"] = jump
                history.write(json.dumps({"step": step, **counts, "pre_update_energy_per_site_mean": mean,
                                          "pre_update_local_energy_per_site_std": std,
                                          "wall_seconds": wall, **diagnostics}, allow_nan=False) + "\n")
                if step % config["checkpoint_every"] == 0 or step == config["steps"]:
                    checkpoint_started = time.perf_counter()
                    checkpoints.append(save_checkpoint(model, config, output, step, checkpoint_started - started,
                                                       coupling=active_coupling))
                    checkpoint_seconds += time.perf_counter() - checkpoint_started
                    print(f"step={step} pre_update_energy_per_site={mean:.8g} checkpoint={checkpoints[-1]['path']}",
                          flush=True)
    finally:
        hook.remove()
    optimizer_metadata = {"class": "Adam", "lr": config["lr"], "betas": [0.9, 0.999], "eps": 1e-8,
                          "objective": "legacy centered local-energy gradient for total energy"} if use_adam else {
        "class": "centered normalized ridge SR", "lr": config["lr"], "lambda": config["sr_lambda"],
        "solve_dtype": "float64", "workspace": workspace, "update": "direct negative ridge direction",
    }
    if "sr_lambda_final" in config:
        optimizer_metadata.update(lambda_final=config["sr_lambda_final"],
                                  lambda_decay_after=config["sr_lambda_decay_after"])
    if scheduled_lr:
        optimizer_metadata.update(lr_final=config["lr_final"], lr_decay_after=config["lr_decay_after"])
    if spring_state is not None:
        optimizer_metadata.update({
            "class": "SPRING with centered normalized ridge",
            "update": "negative projected direction with a Euclidean step cap",
            "momentum": config["spring_momentum"], "step_cap": config["spring_step_cap"],
            "momentum_state": "zero at launch, then carry the uncapped direction across updates",
        })
    result = {
        "updates": "updates.jsonl", "checkpoints": checkpoints, "counts": totals,
        "optimizer": optimizer_metadata,
        "timing": {"wall_seconds": time.perf_counter() - started, "sampling_and_update_seconds": update_seconds,
                   "checkpoint_seconds": checkpoint_seconds},
        "runtime": {"device": str(device), "job_id": os.environ["SLURM_JOB_ID"], "torch": str(torch.__version__),
                    "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                    "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None},
        "counting": "Attempted moves include invalid self moves. Connected rows include duplicates when evaluated. Forward rows count sampler amplitudes. SR Jacobian work is logged separately.",
    }
    if initial_burn_in:
        result["timing"]["initial_burn_in_seconds"] = initial_burn_in_seconds
        result["counting"] += " Attempted proposals and forward rows include the separately recorded initial burn-in."
    if ramp_events:
        result["coupling_jumps"] = ramp_events
        totals["ramp_burn_in_proposals"] = sum(event["proposals"] for event in ramp_events)
        totals["ramp_burn_in_forward_amplitude_rows"] = sum(event["forward_amplitude_rows"] for event in ramp_events)
        result["timing"]["ramp_burn_in_seconds"] = sum(event["wall_seconds"] for event in ramp_events)
        result["counting"] += " Attempted proposals and forward rows include the separately recorded ramp burn-ins."
    return result
