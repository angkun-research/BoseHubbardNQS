#!/usr/bin/env python3
"""Estimate the unit-filled/isolated-pair contribution to long-range Mott G1."""

import argparse
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
import tomllib

sys.dont_write_bytecode = True

CASES = {
    "l16-d4": (16, 101, 4, "dihedral-l16-mott-p15k-1024-cold-cohort"),
    "l32-d4": (32, 707, 4, "dihedral-l32-mott-p15k-1024-cold"),
    "l32-d5": (32, 707, 5, "diagnostic-l32-mott-dilation5-20261204"),
}
SAMPLE_SEEDS = {"l16-d4": 982101, "l32-d4": 982707, "l32-d5": 983707}


def read(path):
    return json.loads(Path(path).read_text())


def identity(path):
    path = Path(path).resolve()
    with path.open("rb") as stream:
        return dict(path=str(path), sha256=hashlib.file_digest(stream, "sha256").hexdigest())


def verify(record):
    if identity(record["path"]) != record:
        raise ValueError(f"artifact changed: {record['path']}")
    return Path(record["path"])


def source_check(root, hashes):
    for name, expected in hashes.items():
        if identity(root / name)["sha256"] != expected:
            raise ValueError(f"source changed: {name}")


def evidence(archive, case, repo):
    length, training_seed, dilation, run_name = CASES[case]
    root = archive / "capacity-20261202"
    run = root / run_name
    pair_path = root / f"mott-pair-profile-l{length}-20261204/profile-L{length}.json"
    pair = read(pair_path)
    mps = pair["mps"]
    verify(mps["export"])
    profile = next(item for item in pair["nqs"] if item["checkpoint_header"]["arch"] == "DihedralConv1D"
                   and item["checkpoint_header"]["width"] == 34
                   and item["checkpoint_header"]["training_seed"] == training_seed)
    if profile["rows"][-1]["r"] != length // 2:
        raise ValueError("baseline pair profile lacks the half-ring separation")
    ratio = profile["rows"][-1]["nqs_log_ratio"]
    provenance = dict(baseline_pair_profile=identity(pair_path))
    if dilation == 5:
        diagnostic_path = run / "diagnostic-report.json"
        diagnostic = read(diagnostic_path)
        snapshot_path = verify(diagnostic["snapshot"])
        snapshot = read(snapshot_path)
        if snapshot["dilation"] != [1, 2, 5] or snapshot["pair_reference"] != mps["export"]:
            raise ValueError("dilation-5 snapshot reference differs")
        repo = snapshot_path.parent / "source"
        source_check(repo, snapshot["snapshot_sha256"])
        result = diagnostic["pair_profile"]
        if result["reference"]["export"] != mps["export"] or result["rows"][-1]["r"] != length // 2:
            raise ValueError("dilation-5 pair profile differs")
        checkpoint = result["checkpoint"].copy()
        checkpoint_path = checkpoint.pop("path")
        ratio = result["rows"][-1]["dilation5"]
        recorded = diagnostic["frozen_summary"]["seeds"][0]["evaluations"]
        paths = [Path(item["result"]) for item in recorded]
        if any(item["task"]["status"] != "completed" for item in recorded):
            raise ValueError("dilation-5 frozen pair is incomplete")
        provenance.update(dilation5_report=identity(diagnostic_path), snapshot=diagnostic["snapshot"])
    else:
        checkpoint, checkpoint_path = profile["checkpoint_header"], profile["checkpoint"]
        paths = [run / f"seed-{training_seed}/eval-{base + training_seed}/result.json" for base in (250000, 260000)]
        if verify(profile["frozen_result"]) != paths[0]:
            raise ValueError("saved pair profile does not identify the selected frozen endpoint")
    frozen = [read(path) for path in paths]
    if dilation == 5 and any(item["config"] != row["config"] or item["checkpoint_sha256"] != checkpoint["sha256"]
                             for item, row in zip(recorded, frozen, strict=True)):
        raise ValueError("dilation-5 frozen settings differ from report 6726050")
    settings = []
    for row in frozen:
        config = row["config"]
        if (config["checkpoint"] != checkpoint_path or row["checkpoint"] != checkpoint
                or (config["length"], config["phase"], config["nmax"], row["u_phys_over_t"],
                    row["particles"], row["boundary"], config["device"])
                != (length, "mott", 6, 8.0, length, "periodic", "cpu")):
            raise ValueError("frozen endpoint identity or Hamiltonian differs")
        source_check(repo, row["provenance"]["source_sha256"])
        settings.append({key: value for key, value in config.items() if key not in ("seed", "checkpoint", "output")})
    if settings[0] != settings[1] or len({row["config"]["seed"] for row in frozen}) != 2 or not math.isfinite(ratio):
        raise ValueError("need matched independent frozen protocols and a finite pair log ratio")
    provenance["frozen_evaluations"] = list(map(identity, paths))
    return repo, frozen, mps, ratio, provenance


def mps_contribution(mps, r):
    export = tomllib.loads(verify(mps["export"]).read_text())
    row = mps["rows"][-1]
    if row["r"] != r or row["status"] != "resolved_positive" or mps["anchor"]["status"] != "resolved_positive":
        raise ValueError("MPS anchor or pair unresolved")
    gauge = mps["anchor"]["global_sign"]
    anchor = gauge * export["anchor_real"]
    orbit = export["pairs"][-1]
    if (orbit["r"] != r or anchor <= 0 or export["anchor_imag"] != 0.0
            or len(orbit["real"]) != 2 * r or any(value != 0.0 for value in orbit["imag"])
            or any(not math.isfinite(value) or gauge * value <= 0 for value in orbit["real"])):
        raise ValueError("MPS orbit contains an unresolved amplitude")
    weight = anchor**2
    pair = 2 * math.sqrt(2) * anchor * math.fsum(gauge * value for value in orbit["real"]) / len(orbit["real"])
    g1 = export["g1"][r - 1]
    return dict(export=mps["export"], p_unit=weight, canonical_pair_log_ratio=row["log_ratio"],
                orbit_log_spread=row["positive_orbit_log_spread"], orbit_averaged_pair_g1=pair,
                full_g1=g1, remaining_g1=g1 - pair,
                scope="Deterministic contraction of the normalized finite-bond MPS; no truncation uncertainty included.")


def sample_unit(model, config, seed):
    import random
    import numpy as np
    import torch
    from vmc_eval_fit import summarize_series
    from vmc_utils_gpu import Obtain_Sampling_batch_gpu, generate_initial_state

    length, nmax, chains, steps = (config[key] for key in ("length", "nmax", "chains", "steps"))
    stride = config.get("retain_every", 1)
    options = dict(L=length, Nmax=nmax, t=1.0, U=4.0, mu=0.0, pbc=True,
                   evaluation_batch_size=config["chunk_size"], burnin=True)
    if "nonlocal_transfer_fraction" in config:
        from vmc_proposals import mixed_proposal

        options["Sampler"] = partial(mixed_proposal, fraction=config["nonlocal_transfer_fraction"])
    random.seed(seed)
    torch.manual_seed(seed)
    walkers = [generate_initial_state(length, length, nmax) for _ in range(chains)]
    with torch.inference_mode():
        _, _, walkers, _ = Obtain_Sampling_batch_gpu(model, **options, initial_states=walkers,
                                                     n_steps=config["burn_in"])
        trace = np.empty((steps, chains), dtype=np.bool_)
        for index in range(steps):
            _, _, walkers, _ = Obtain_Sampling_batch_gpu(model, **options, initial_states=walkers, n_steps=stride)
            trace[index] = (walkers == 1).all(dim=1).numpy()
    stats = summarize_series(trace.astype(np.float64), config["block_sizes"], confidence=0.975, family_size=1)
    if stats["interval"] is not None:
        stats["interval"] = [max(0.0, stats["interval"][0]), min(1.0, stats["interval"][1])]
    return dict(stats, unit_hits=int(trace.sum()), unit_hits_by_chain=trace.sum(axis=0).tolist(),
                split_half_shift=float(trace[steps // 2:].mean() - trace[:steps // 2].mean()))


def audit(args):
    started = perf_counter()
    canonical = Path(__file__).resolve().parents[2]
    repo, frozen, mps, archived_ratio, pins = evidence(args.archive.resolve(), args.case, canonical)
    sys.path.insert(0, str(repo / "ScalingStudy/1D"))
    from ed_fidelity import require_compute_node

    allocated = require_compute_node()
    config = frozen[0]["config"]
    if config["threads"] > allocated:
        raise ValueError("match the archived CPU thread count")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(config["threads"])

    from vmc_eval_fit import _log_amplitudes, configure_runtime, load_frozen_model
    from scipy.stats import t as student_t
    import torch

    seed = SAMPLE_SEEDS[args.case]
    seeds = {row["config"]["seed"] for row in frozen}
    header = frozen[0]["checkpoint"]
    if seed in seeds | {header["training_seed"], header["training_sampler_seed"]}:
        raise ValueError("new Born sampler must use a fresh seed")
    model, loaded = load_frozen_model(config, configure_runtime(dict(device="cpu", threads=config["threads"], seed=seed)))
    if (header != loaded or sum(p.numel() for p in model.parameters()) != 14723
            or model.group_conv_d4.dilation != (CASES[args.case][2],)):
        raise ValueError("loaded model or dilation differs")
    length = config["length"]
    r = length // 2
    states = torch.ones((2, length), dtype=torch.long)
    states[1, 0], states[1, r] = 0, 2
    with torch.inference_mode():
        values = _log_amplitudes(model, states, 6).double()
        log_ratio = (values[1] - values[0]).item()
    if not math.isclose(log_ratio, archived_ratio, rel_tol=0, abs_tol=2e-5):
        raise ValueError("loaded model pair log ratio differs from archive")
    mps_result = mps_contribution(mps, r)
    print(f"{args.case}: start Born occupancy count with seed {seed}", flush=True)
    p_unit = sample_unit(model, config, seed)
    coefficient = 2 * math.sqrt(2) * math.exp(log_ratio)
    interval = p_unit["interval"]
    pair = dict(mean=coefficient * p_unit["mean"], sem=coefficient * p_unit["sem"] if interval else None,
                interval_97_5=[coefficient * value for value in interval] if interval else None)
    components = []
    for row in frozen:
        stats = row["observables"][f"g1_r{r}"]
        mean, sem = stats["mean"], stats["sem"]
        half = float(student_t.isf(0.0125, df=row["config"]["chains"] - 1)) * sem
        full_interval = [mean - half, mean + half] if stats["interval"] is not None else None
        pair_interval = pair["interval_97_5"]
        remaining_interval = ([full_interval[0] - pair_interval[1], full_interval[1] - pair_interval[0]]
                              if full_interval and pair_interval else None)
        components.append(dict(seed=row["config"]["seed"], full_g1=dict(mean=mean, sem=sem, ess=stats["ess"],
                                archived_interval=stats["interval"], interval_97_5=full_interval),
                               remaining_g1=dict(mean=mean - pair["mean"],
                                                 sem_independent=math.hypot(sem, pair["sem"]) if remaining_interval else None,
                                                 interval_95_conservative=remaining_interval)))
    return dict(schema_version=1, diagnostic="mott_unit_pair_contribution", exclude_from_cold_start_capacity=True,
                case=args.case, seed=seed, length=length, separation=r, checkpoint=dict(path=config["checkpoint"], **header),
                model_source=identity(repo / "ScalingStudy/1D/ed_fit.py"), code=identity(__file__), evidence=pins,
                sampling=dict(frozen_config=config, starts="generate_initial_state(L, L, nmax)",
                              stride_implementation="burnin=True per archived stride; no local observable evaluations",
                              rng="fresh stream independent of both archived full G1 estimates"),
                p_unit=p_unit, log_ratio=log_ratio, archived_log_ratio=archived_ratio,
                pair_g1=pair, archived_full_and_remaining_g1=components, mps=mps_result,
                interpretation="The isolated-pair term is 2 sqrt(2) P(unit) exp(log ratio) for the symmetric NQS. "
                               "Remaining G1 subtracts that term from each independent archived full estimate. "
                               "Its interval subtracts separate 97.5% component intervals for at least 95% nominal coverage "
                               "per endpoint, conditional on stationary sampling and reliable block errors. "
                               "No mixing, truncation, or model error is included; negative estimates are retained.",
                runtime=dict(job_id=os.environ["SLURM_JOB_ID"], torch=str(torch.__version__),
                             elapsed_seconds=perf_counter() - started))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not args.output.is_absolute() or Path("/lustre") not in output.parents or output.exists() or not output.parent.is_dir():
        parser.error("choose a new absolute output file on Lustre")
    result = audit(args)
    with output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"report={output}", flush=True)


if __name__ == "__main__":
    main()
