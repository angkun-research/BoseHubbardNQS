#!/usr/bin/env python3
"""Compare fixed-checkpoint exact, IID and local-MCMC energy gradients on Slurm."""

import argparse
import hashlib
import math
import os
from pathlib import Path
import random
import subprocess
import sys

sys.dont_write_bytecode = True

from ed_fidelity import print_json, require_compute_node, runtime_options, source_provenance
from ed_protocol import CONFIRM_SEEDS, GATE, PHASES
from ed_vmc_bridge import load_initial_checkpoint
from vmc_targets import read_result
from vmc_train import qualification


ARCH = "DihedralConv1D"
LENGTH, NMAX = 10, 6
SAMPLE_COUNTS = (512, 2048, 8192)
RETAINED_PER_WALKER = 8
ARMS = ("iid", "mcmc32", "mcmc-long")


def gradient(model, chunks, weights, channels):
    """Accumulate weighted log-amplitude VJPs without a per-sample Jacobian."""
    import torch
    from ed_fit import one_hot

    params = tuple(model.parameters())
    total = [torch.zeros_like(param, dtype=torch.float64) for param in params]
    for states, weight in zip(chunks, weights.split([len(chunk) for chunk in chunks])):
        logits = model(one_hot(states, channels))
        part = torch.autograd.grad(logits, params, grad_outputs=weight.to(logits))
        for buffer, grad in zip(total, part):
            buffer.add_(grad)
    result = torch.cat([buffer.flatten() for buffer in total])
    if not torch.isfinite(result).all().item():
        raise ValueError("non-finite energy gradient")
    return result


def mcmc_indices(model, sector, seed, burn_in, chunk_size):
    import numpy as np
    import torch
    from vmc_utils_gpu import Obtain_Sampling_batch_gpu, generate_initial_state

    # Both MCMC arms use the same starts and prefix of the proposal stream.
    random.seed(100_000 + seed)
    torch.manual_seed(200_000 + seed)
    walkers = SAMPLE_COUNTS[-1] // RETAINED_PER_WALKER
    starts = [generate_initial_state(LENGTH, LENGTH, NMAX) for _ in range(walkers)]
    options = dict(L=LENGTH, Nmax=NMAX, t=1.0, U=PHASES["mott"] / 2,
                   mu=0.0, pbc=True, evaluation_batch_size=chunk_size)
    model.requires_grad_(False)
    try:
        _, _, states, _ = Obtain_Sampling_batch_gpu(model, **options, initial_states=starts,
                                                     n_steps=burn_in, burnin=True)
        _, _, _, states = Obtain_Sampling_batch_gpu(model, **options, initial_states=states,
                                                     n_steps=RETAINED_PER_WALKER)
    finally:
        model.requires_grad_(True)
    keys = states.cpu().numpy() @ sector.place
    indices = np.searchsorted(sector.keys, keys)
    if np.any(indices >= len(sector.keys)) or not np.array_equal(sector.keys[indices], keys):
        raise ValueError("local sampler left the full fixed sector")
    return indices.reshape(RETAINED_PER_WALKER, walkers)


def metrics(sample, exact, exact_norm, energy):
    import torch

    norm = torch.linalg.vector_norm(sample).item()
    error = torch.linalg.vector_norm(sample - exact).item()
    return dict(gradient_norm=norm, absolute_gradient_error=error,
                relative_gradient_error=error / exact_norm if exact_norm else None,
                cosine=torch.dot(sample, exact).item() / (norm * exact_norm) if norm and exact_norm else None,
                sampled_energy=energy, sampled_energy_per_site=energy / LENGTH)


def run(args, report_path):
    import numpy as np
    import torch
    from bridge_fit import FullSectorEvaluation
    from ed_fit import build_model, configure_runtime

    qualified = qualification(report_path, LENGTH, ARCH)
    settings = dict(arch=ARCH, length=LENGTH, nmax=NMAX, phase="mott", width=args.width)
    checkpoint, provenance = load_initial_checkpoint(str(args.checkpoint), settings, torch)
    checkpoint_seed = provenance["model_config"]["seed"]
    report_score = read_result(report_path)["l10_screen"][ARCH]["phases"]["mott"]["seed_infidelities"][str(checkpoint_seed)]
    if report_score != provenance["supervised_infidelity"] or report_score > GATE:
        raise ValueError("checkpoint does not match a passing Mott seed in the qualification report")

    device = configure_runtime(dict(device=args.device, threads=args.threads, seed=checkpoint_seed))
    model = build_model(ARCH, LENGTH, NMAX, args.width).to(device).eval()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    evaluator = FullSectorEvaluation(LENGTH, NMAX, PHASES["mott"], device, args.chunk_size)
    log_fidelity, psi = evaluator.wavefunction(model)
    infidelity = -math.expm1(min(0.0, log_fidelity))
    if not math.isfinite(log_fidelity) or log_fidelity > 1e-12 or infidelity > GATE:
        raise ValueError("recomputed checkpoint infidelity fails the supervised gate")
    probability = psi**2
    h_psi = evaluator.sector.hamiltonian @ psi
    energy = float(psi @ h_psi)
    local_energy = np.divide(h_psi, psi, out=np.full_like(psi, np.nan), where=psi != 0)
    exact_weights = torch.from_numpy(2 * psi * (h_psi - energy * psi)).to(device)
    exact = gradient(model, evaluator.chunks, exact_weights, evaluator.channels)
    exact_norm = torch.linalg.vector_norm(exact).item()

    rows = []
    for seed in ((args.seed,) if args.seed is not None else CONFIRM_SEEDS):
        for arm in ((args.arm,) if args.arm != "all" else ARMS):
            burn_in = {"iid": 0, "mcmc32": 32, "mcmc-long": args.long_burn_in}[arm]
            if arm == "iid":
                rng = np.random.default_rng(300_000 + seed)
                indices = rng.choice(len(psi), SAMPLE_COUNTS[-1], replace=True, p=probability / probability.sum())
            else:
                indices = mcmc_indices(model, evaluator.sector, seed, burn_in, args.chunk_size)
            for count in SAMPLE_COUNTS:
                selected = (indices[:count] if arm == "iid" else
                            indices[:, :count // RETAINED_PER_WALKER].reshape(-1))
                energies = local_energy[selected]
                if not np.isfinite(energies).all():
                    raise ValueError(f"non-finite sparse local energy for {arm}, seed {seed}, N={count}")
                sampled_energy = float(energies.mean())
                states = torch.as_tensor(evaluator.sector.basis[selected], device=device, dtype=torch.long)
                weights = torch.from_numpy(2 * (energies - sampled_energy) / count).to(device)
                estimate = gradient(model, states.split(args.chunk_size), weights, evaluator.channels)
                rows.append(dict(arm=arm, seed=seed, samples=count, burn_in=burn_in,
                                 walkers=None if arm == "iid" else count // RETAINED_PER_WALKER,
                                 **metrics(estimate, exact, exact_norm, sampled_energy)))
    source = source_provenance()
    repo = Path(__file__).resolve().parents[2]
    for path in ("ScalingStudy/1D/mott_gradient_diagnostic.py", "ScalingStudy/1D/bridge_fit.py",
                 "pythonTest/vmc_utils_gpu.py"):
        source["source_sha256"][path] = hashlib.sha256((repo / path).read_bytes()).hexdigest()
    print_json({
        "checkpoint": provenance, "qualification": qualified, "source": source,
        "job_id": os.environ["SLURM_JOB_ID"], "device": str(device), "torch": str(torch.__version__),
        "exact": dict(energy=energy, energy_per_site=energy / LENGTH, gradient_norm=exact_norm,
                      ed_energy_per_site=evaluator.reference["energy_per_site"], ed_infidelity=infidelity),
        "sampling": {"local_energy": "Sparse H psi / psi for every arm",
                     "centering": "Exact energy for exact force, global sample mean for each finite batch",
                     "pairing": "Nested sample sizes; paired MCMC starts and proposal streams by seed; independent IID stream",
                     "mcmc_retained_per_walker": RETAINED_PER_WALKER},
        "results": rows,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="qualifying L=10 Mott supervised best.pt")
    parser.add_argument("--screen-l10", type=Path, help="defaults to report.json above the archived confirmation tree")
    parser.add_argument("--width", type=int, default=12)
    parser.add_argument("--arm", choices=("all", *ARMS), default="all")
    parser.add_argument("--seed", type=int, choices=CONFIRM_SEEDS, help="omit for all three independent replicates")
    parser.add_argument("--long-burn-in", type=int, default=512)
    runtime_options(parser)
    args = parser.parse_args()
    try:
        try:
            allocated = require_compute_node()
        except ValueError as error:
            raise ValueError("run this diagnostic on a Slurm compute node") from error
        if not 0 < args.threads <= allocated or args.chunk_size < 1 or args.long_burn_in <= 32:
            raise ValueError("use allocated threads, a positive chunk size, and a long burn-in above 32")
        args.checkpoint = args.checkpoint.resolve()
        report_path = (args.screen_l10 or args.checkpoint.parents[4] / "report.json").resolve()
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[name] = str(args.threads)
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        run(args, report_path)
    except (OSError, ValueError, IndexError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
