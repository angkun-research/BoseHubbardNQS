#!/usr/bin/env python3
"""Audit sampled training energy forces at fixed 1D checkpoints on Slurm."""

import argparse
from functools import partial
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter

sys.dont_write_bytecode = True

from ed_fidelity import require_compute_node, source_provenance
from ed_protocol import PHASES
from mott_gradient_diagnostic import gradient

CASES = {
    "l16-mott": ("dihedral-l16-mott-p15k-1024-cold-cohort", 250101, 16, "mott", "DihedralConv1D", 14723),
    "l48-bkt": ("conv-l48-bkt-p240k-matched-512-plus512-half-lr-4096", 900101, 48, "bkt", "Conv1DNet", 236881),
    "l64-sf": ("conv-l64-sf-p240k-512", 250101, 64, "sf", "Conv1DNet", 239609),
}
SIZES = (2048, 4096, 8192)
L48_REPORT = "bhnqs-cap-report-conv-l48-bkt-p240k-matched-512-plus512-half-lr-4096-6723748.json"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(path):
    return dict(path=str(path.resolve()), sha256=digest(path))


def read_evidence(archive, case):
    run, eval_seed, length, phase, arch, parameters = CASES[case]
    root = archive / "capacity-20261202" / run / "seed-101"
    eval_path = root / f"eval-{eval_seed}" / "result.json"
    fit_path = root / "fit/result.json"
    frozen, fit = read(eval_path), read(fit_path)
    train, eval_config, checkpoint = fit["config"], frozen["config"], frozen["checkpoint"]
    coupling = PHASES[phase]
    expected = dict(length=length, phase=phase, nmax=6)
    if (any(train[key] != value or eval_config[key] != value for key, value in expected.items())
            or (train["arch"], train["width"], train["seed"], train["sampler_seed"], train["steps"])
            != (arch, checkpoint["width"], checkpoint["training_seed"], checkpoint["training_sampler_seed"], checkpoint["step"])
            or checkpoint["arch"] != arch or checkpoint["arm"] != "large_vmc" or train["seed"] != 101
            or fit["planned"]["parameter_count"] != parameters or eval_config["seed"] != eval_seed
            or (train["particles"], train["t"], train["mu"], train["pbc"], train["legacy_u_code"],
                train["u_phys_over_t"], frozen["u_phys_over_t"]) != (length, 1.0, 0.0, True, coupling / 2, coupling, coupling)
            or not fit["checkpoints"] or fit["checkpoints"][-1]["step"] != train["steps"]
            or Path(eval_config["checkpoint"]).resolve() != root / "fit" / fit["checkpoints"][-1]["path"]):
        raise ValueError(f"frozen checkpoint and training metadata disagree for {case}")
    evidence = dict(frozen_evaluation=identity(eval_path), training_result=identity(fit_path))
    if case == "l48-bkt":
        report_path = archive / L48_REPORT
        report = read(report_path)
        row = next(row for row in report["seeds"] if row["seed"] == train["seed"])
        item = next(item for item in row["evaluations"] if item["seed"] == eval_seed)
        if (Path(item["result"]) != eval_path or item["checkpoint_sha256"] != checkpoint["sha256"]
                or row["training_result"] != str(fit_path)):
            raise ValueError("L48 checkpoint differs from report 6723748")
        evidence["continuation_report"] = identity(report_path)
    return frozen, train, parameters, evidence


def observations(values, walkers, retained):
    from vmc_eval_fit import summarize_series

    series = values[:, :walkers].cpu().numpy()
    blocks = [size for size in (1, 2) if retained % size == 0 and retained // size >= 4]
    stats = summarize_series(series, blocks, confidence=0.95, family_size=1)
    return dict(mean=stats["mean"], short_chain_ess_proxy=stats["ess"],
                between_walker_sem=stats["between_chain_sem"], blocking=stats["blocking"],
                second_half_minus_first=float(series[retained // 2:].mean() - series[:retained // 2].mean()))


def sample_stream(model, train, seed, distances, chunks, initial_burn_in, sample_counts):
    import torch
    from vmc_eval_fit import local_g1
    from vmc_utils_gpu import Obtain_Sampling_batch_gpu, generate_initial_state

    length, nmax, retained = (train[key] for key in ("length", "nmax", "sample_steps"))
    walkers = sample_counts[-1] // retained
    options = dict(L=length, Nmax=nmax, t=train["t"], U=train["legacy_u_code"], mu=train["mu"],
                   pbc=train["pbc"], evaluation_batch_size=train["chunk_size"])
    proposal = train.get("nonlocal_transfer_fraction")
    if proposal is not None:
        from vmc_proposals import mixed_proposal

        options["Sampler"] = partial(mixed_proposal, fraction=proposal)
    random.seed(seed)
    torch.manual_seed(seed)
    start_time = perf_counter()
    starts = [generate_initial_state(length, length, nmax) for _ in range(walkers)]
    burn_in = train["burn_in"] + initial_burn_in
    if burn_in:
        _, _, starts, _ = Obtain_Sampling_batch_gpu(model, **options, initial_states=starts,
                                                     n_steps=burn_in, burnin=True)
    premeasurement = torch.as_tensor(starts)
    logs, energies, _, states = Obtain_Sampling_batch_gpu(model, **options, initial_states=starts, n_steps=retained)
    if logs.requires_grad or not (states.shape == (walkers * retained, length) and logs.numel() == states.shape[0]
                                  and energies.numel() == states.shape[0]):
        raise ValueError("unexpected sampler output or attached graph")
    if not ((states.sum(1) == length).all() & (states >= 0).all() & (states <= nmax).all()).item():
        raise ValueError("sampled configurations left the fixed sector")
    sample_seconds = perf_counter() - start_time
    start_time = perf_counter()
    energies = energies.double().reshape(retained, walkers)
    with torch.no_grad():
        values = {"energy_per_site": energies / length}
        for distance in distances:
            values[f"g1_r{distance}"] = local_g1(model, states, logs, distance, nmax, train["chunk_size"]).reshape(
                retained, walkers)
    if not torch.isfinite(logs).all().item() or not all(torch.isfinite(item).all().item() for item in values.values()):
        raise ValueError(f"nonfinite local estimator for stream {seed}")
    positions = states.reshape(retained, walkers, length)
    preceding = torch.cat((premeasurement.unsqueeze(0), positions[:-1]), dim=0)
    moved = (positions != preceding).any(dim=-1)
    observable_seconds = perf_counter() - start_time

    batches, vectors = [], {}
    model.requires_grad_(True)
    try:
        for size in sample_counts:
            count = size // retained
            start_time = perf_counter()
            subset = positions[:, :count].reshape(size, length)
            local_energy = energies[:, :count].reshape(size)
            weights = 2 * (local_energy - local_energy.mean()) / size
            vectors[size] = gradient(model, subset.split(chunks), weights, nmax + 1)
            gradient_seconds = perf_counter() - start_time
            batches.append(dict(samples=size, walkers=count, discarded_proposals=count * burn_in,
                                sampled_energy_force_norm=vectors[size].norm().item(),
                                gradient_seconds=gradient_seconds,
                                move_fraction=float(moved[:, :count].double().mean()),
                                observables={name: observations(value, count, retained)
                                             for name, value in values.items()}))
    finally:
        model.requires_grad_(False)
    return dict(seed=seed, shared_sampling_seconds=sample_seconds, shared_observables_seconds=observable_seconds,
                batches=batches), vectors


def cosine(left, right):
    norm = left.norm().item() * right.norm().item()
    return max(-1.0, min(1.0, left.dot(right).item() / norm)) if norm > 0 else None


def run(args):
    import torch
    from ed_fit import configure_runtime
    from vmc_eval_fit import load_frozen_model

    started = perf_counter()
    frozen, train, parameters, evidence = read_evidence(args.archive.resolve(), args.case)
    retained = train["sample_steps"]
    sample_counts = sorted(set(args.sample_counts))
    if retained < 4 or any(size < 2 * retained or size % retained for size in sample_counts):
        raise ValueError("archived retained steps must divide the requested batch sizes and allow a split-half check")
    eval_config = frozen["config"]
    model, header = load_frozen_model(eval_config, configure_runtime(
        dict(device="cpu", threads=args.threads, seed=args.seed_base)))
    if header != frozen["checkpoint"] or sum(p.numel() for p in model.parameters()) != parameters:
        raise ValueError("loaded checkpoint disagrees with the archived frozen result")
    seeds = list(range(args.seed_base, args.seed_base + args.streams))
    if set(seeds) & {train["seed"], train["sampler_seed"], eval_config["seed"]}:
        raise ValueError("audit streams overlap the archived streams")
    distances = (train["length"] // 4, train["length"] // 2)
    source = source_provenance()
    repo = Path(__file__).resolve().parents[2]
    for path in ("ScalingStudy/1D/training_batch_audit.py", "ScalingStudy/1D/mott_gradient_diagnostic.py",
                 "ScalingStudy/1D/vmc_eval_fit.py", "ScalingStudy/1D/vmc_proposals.py", "pythonTest/vmc_utils_gpu.py"):
        source["source_sha256"][path] = digest(repo / path)

    streams, vectors = {}, {}
    for seed in seeds:
        print(f"{args.case}: start stream {seed}", flush=True)
        stream_started = perf_counter()
        streams[seed], vectors[seed] = sample_stream(
            model, train, seed, distances, args.vjp_chunk, args.initial_burn_in, sample_counts)
        streams[seed]["elapsed_seconds"] = perf_counter() - stream_started
    across = [dict(samples=size, seeds=[a, b], cosine=cosine(vectors[a][size], vectors[b][size]))
              for size in sample_counts for a, b in combinations(seeds, 2)]
    within = [dict(seed=seed, sample_counts=[a, b], cosine=cosine(vectors[seed][a], vectors[seed][b]))
              for seed in seeds for a, b in combinations(sample_counts, 2)]

    return dict(schema_version=1, diagnostic="fixed_checkpoint_training_batch_audit",
                exclude_from_cold_start_capacity=True, case=args.case, parameters=parameters, source=source,
                checkpoint=dict(path=eval_config["checkpoint"], **header), evidence=evidence,
                sampling=dict(length=train["length"], phase=train["phase"], nmax=train["nmax"],
                              u_phys_over_t=train["u_phys_over_t"], legacy_u_code=train["legacy_u_code"],
                              t=train["t"], mu=train["mu"], pbc=train["pbc"], burn_in_per_walker=train["burn_in"],
                              initial_burn_in_applied=args.initial_burn_in,
                              archived_initial_burn_in=train.get("initial_burn_in", 0),
                              retained_per_walker=retained, nonlocal_transfer_fraction=train.get("nonlocal_transfer_fraction"),
                              sampling_chunk=train["chunk_size"], vjp_chunk=args.vjp_chunk,
                              pairing="Fresh independent streams. Within each stream, smaller batches are prefixes of the walker axis.",
                              ess_scope="Short-chain proxy conditional on independent stationary walkers. Eight retained steps cannot resolve slow modes."),
                force_definition="Sampled 2*mean((E_loc-mean(E_loc))*grad(log psi)) using the total local energy.",
                streams=list(streams.values()), cosine_across_streams=across, cosine_nested_within_stream=within,
                runtime=dict(device="cpu", torch=str(torch.__version__), threads=args.threads,
                             job_id=os.environ["SLURM_JOB_ID"],
                             elapsed_seconds=perf_counter() - started))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=CASES)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--streams", type=int, choices=(3, 4), default=3)
    parser.add_argument("--seed-base", type=int)
    parser.add_argument("--vjp-chunk", type=int, default=128)
    parser.add_argument("--initial-burn-in", type=int, default=0,
                        help="extra proposals per fresh walker before the archived per-update burn-in")
    parser.add_argument("--sample-counts", nargs="+", type=int, default=SIZES,
                        help="nested numbers of retained configurations, varied by walker count")
    args = parser.parse_args()
    if args.seed_base is None:
        args.seed_base = 832000 + 100 * CASES[args.case][2]
    if (not 0 < args.threads <= require_compute_node() or not 0 <= args.seed_base <= 2**32 - args.streams
            or args.vjp_chunk < 1 or args.initial_burn_in < 0):
        parser.error("use allocated threads, uint32 seeds, a positive VJP chunk, and nonnegative extra burn-in")
    output = args.output.resolve()
    if not args.output.is_absolute() or Path("/lustre") not in output.parents or output.exists() or not output.parent.is_dir():
        parser.error("choose a new absolute JSON path in an existing Lustre directory")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(args.threads)
    result = run(args)
    partial = output.with_suffix(output.suffix + ".tmp")
    with partial.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    partial.rename(output)
    print(f"report={output}", flush=True)


if __name__ == "__main__":
    main()
