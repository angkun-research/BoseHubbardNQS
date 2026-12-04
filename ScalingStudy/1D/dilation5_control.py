#!/usr/bin/env python3
"""Prepare and report the isolated L32 Mott dilation-5 diagnostic."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True

from ed_fidelity import require_compute_node

KIND = "l32_mott_dilation_1_2_5_control_seed707"
BASELINE = "bhnqs-cap-report-dihedral-l32-mott-p15k-1024-cold-6723722.json"
PAIR = "capacity-20261202/mott-pair-profile-l32-20261204/profile-L32.json"
BASELINE_SOURCE = "capacity-20261202/continuation-review-20261203"
MODEL = "ScalingStudy/1D/ed_fit.py"
OLD = 'self.group_conv_d4 = nn.Conv1d(2 * width, width, 3, dilation=4, padding=4, padding_mode="circular")'
NEW = OLD.replace("dilation=4, padding=4", "dilation=5, padding=5")


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=digest(path))


def verify(record):
    if identity(record["path"]) != record:
        raise ValueError(f"artifact changed: {record['path']}")
    return Path(record["path"])


def check_sources(source, hashes):
    for name, expected in hashes.items():
        if digest(source / name) != expected:
            raise ValueError(f"source differs from verified hash: {name}")


def prepare(repo, archive, work, baseline_source):
    baseline_path, pair_path = archive / BASELINE, archive / PAIR
    baseline, pair = read(baseline_path), read(pair_path)
    manifest_path = Path(baseline["manifest"])
    plan = read(manifest_path)
    row, = baseline["seeds"]
    fit_path = Path(row["training_result"])
    fit = read(fit_path)
    eval_paths = [Path(item["result"]) for item in row["evaluations"]]
    evals = list(map(read, eval_paths))
    training = plan["training"]
    if (Path(plan["archive"]) != archive or plan["schema_version"] != 1
            or (plan["model"], plan["phase"], plan["length"], plan["width"], plan["parameters"], plan["seeds"])
            != ("DihedralConv1D", "mott", 32, 34, 14723, [707])
            or row["training_config"] != fit["config"] or fit["planned"] != plan["planned_training"]
            or (training["optimizer"], training["steps"], training["walkers"], training["sample_steps"])
            != ("sr", 1024, 512, 8)
            or training.get("init_checkpoint") or training.get("coupling_ramp") or "fit_root" in plan
            or [evaluation["config"]["seed"] for evaluation in evals] != [250707, 260707]
            or any(item["config"] != evaluation["config"] or item["checkpoint_sha256"] != evaluation["checkpoint"]["sha256"]
                   for item, evaluation in zip(row["evaluations"], evals, strict=True))):
        raise ValueError("archive is not the matched L32 baseline")
    reference = plan["reference"]
    reference_id = {key: reference[key] for key in ("path", "sha256")}
    if read(verify(reference_id))[reference["key"]] != reference["data"]:
        raise ValueError("archived frozen reference group differs")
    for screen in plan["qualification"]:
        verify({key: screen[key] for key in ("path", "sha256")})
    baseline_nqs, = pair["nqs"]
    if (baseline_nqs["checkpoint_header"] != evals[0]["checkpoint"]
            or baseline_nqs["checkpoint"] != evals[0]["config"]["checkpoint"]
            or pair["mps"]["metadata"]["length"] != 32):
        raise ValueError("pair profile does not refer to the baseline")
    verify(pair["mps"]["export"])
    snapshot_hashes = {}
    for artifact in (fit, *evals):
        for name, expected in artifact["provenance"]["source_sha256"].items():
            if snapshot_hashes.setdefault(name, expected) != expected:
                raise ValueError(f"baseline fit and evaluations disagree about {name}")
    check_sources(baseline_source, snapshot_hashes)
    check_sources(repo, {"ScalingStudy/1D/mott_pair_profile.py": pair["code"]["sha256"]})

    work.mkdir()
    source, run = work / "source", work / "run"
    for folder in ("ScalingStudy/1D", "CriticalBehavior/src", "pythonTest"):
        destination = source / folder
        destination.mkdir(parents=True)
        for file in sorted((baseline_source / folder).glob("*.py")):
            shutil.copyfile(file, destination / file.name)
    code = source / "ScalingStudy/1D"
    for name in ("dilation5_control.py", "mott_pair_profile.py"):
        shutil.copyfile(repo / "ScalingStudy/1D" / name, code / name)
    shutil.copyfile(baseline_source / "ScalingStudy/1D/adaptive-vmc.sbatch", code / "adaptive-vmc.sbatch")
    check_sources(source, snapshot_hashes)
    model = source / MODEL
    original = model.read_bytes()
    if original.count(OLD.encode()) != 1:
        raise ValueError("expected one last-layer dilation/padding declaration")
    model.write_bytes(original.replace(OLD.encode(), NEW.encode(), 1))

    run.mkdir()
    variant = dict(kind=KIND, dilation=[1, 2, 5], baseline_dilation=[1, 2, 4],
                   exclude_from_cold_start_capacity=True, baseline_report=identity(baseline_path))
    write(run / "manifest.json", dict(plan, root=str(run), diagnostic_variant=variant))
    baseline_step0 = fit_path.with_name("vmc-000000.pt")
    baseline_terminal = identity(evals[0]["config"]["checkpoint"])
    if any(evaluation["checkpoint"]["sha256"] != baseline_terminal["sha256"] for evaluation in evals):
        raise ValueError("baseline terminal checkpoint differs from its evaluations")
    record = dict(**variant, base_manifest=identity(manifest_path), variant_manifest=identity(run / "manifest.json"),
                  baseline_fit=identity(fit_path), baseline_eval=list(map(identity, eval_paths)),
                  baseline_step0=identity(baseline_step0), baseline_terminal=baseline_terminal,
                  frozen_reference=reference_id, baseline_pair_profile=identity(pair_path), pair_reference=pair["mps"]["export"],
                  checkout_revision=subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip(),
                  baseline_source=str(baseline_source),
                  baseline_source_sha256=snapshot_hashes, prep_job_id=os.environ["SLURM_JOB_ID"],
                  ld_preload=os.environ.get("LD_PRELOAD"),
                  snapshot_sha256={str(path.relative_to(source)): digest(path)
                                   for path in sorted(source.rglob("*")) if path.is_file()})
    write(work / "snapshot.json", record)


def check(work):
    snapshot = read(work / "snapshot.json")
    check_sources(work / "source", snapshot["snapshot_sha256"])
    for key in ("base_manifest", "variant_manifest", "frozen_reference", "pair_reference"):
        verify(snapshot[key])
    return snapshot


def preflight(work):
    import adaptive_vmc as adaptive

    snapshot = check(work)
    plan = read(snapshot["variant_manifest"]["path"])
    baseline = read(snapshot["base_manifest"]["path"])
    run = work / "run"
    if {key: value for key, value in plan.items() if key not in ("root", "diagnostic_variant")} != {
            key: value for key, value in baseline.items() if key != "root"}:
        raise ValueError("variant manifest changed more than the output root and study label")
    config, qualification, estimate = adaptive.vmc_train.prepare(adaptive.training_args(plan, run, 707))
    old_fit = read(verify(snapshot["baseline_fit"]))
    if (config != dict(old_fit["config"], output=str(run / "seed-707/fit"))
            or qualification != old_fit["qualification"] or estimate != old_fit["planned"]):
        raise ValueError("resolved training recipe differs from baseline")
    for pair, pinned_result in enumerate(snapshot["baseline_eval"]):
        old = read(verify(pinned_result))["config"]
        expected = vars(adaptive.evaluation_args(plan, run, 707, pair)).copy()
        expected.pop("dry_run")
        expected.update(output=str(expected["output"]), checkpoint=str(expected["checkpoint"]),
                        block_sizes=sorted(expected["block_sizes"]))
        if expected != dict(old, output=expected["output"], checkpoint=expected["checkpoint"]):
            raise ValueError("resolved evaluation recipe differs from baseline")
    print(f"verified matched variant manifest: {run / 'manifest.json'}", flush=True)


def pair_comparison(work, snapshot, evaluation):
    # Import the evaluator before Torch, as in the archived adaptive workflow.
    from mott_pair_profile import reference_profile
    from vmc_eval_fit import _log_amplitudes, load_frozen_model
    import torch

    torch.set_num_threads(1)
    config = evaluation["config"]
    model, header = load_frozen_model(config, torch.device("cpu"))
    if (header != evaluation["checkpoint"] or model.group_conv_d4.dilation != (5,)
            or model.group_conv_d4.padding != (5,)):
        raise ValueError("variant checkpoint or last layer differs")
    state0 = torch.load(verify(snapshot["baseline_step0"]), weights_only=True, map_location="cpu")["state_dict"]
    variant0 = work / "run/seed-707/fit/vmc-000000.pt"
    state1 = torch.load(variant0, weights_only=True, map_location="cpu")["state_dict"]
    if state0.keys() != state1.keys() or any(not torch.equal(state0[key], state1[key]) for key in state0):
        raise ValueError("seed-707 step-zero tensors differ")
    reference = reference_profile(verify(snapshot["pair_reference"]), 32)
    baseline = read(verify(snapshot["baseline_pair_profile"]))["nqs"][0]["rows"]
    states = torch.ones((17, 32), dtype=torch.long)
    distances = torch.arange(1, 17)
    states[distances, 0] = 0
    states[distances, distances] = 2
    with torch.inference_mode():
        values = _log_amplitudes(model, states, 6).double()
        ratios = (values[1:] - values[0]).tolist()
    rows = []
    for ref, old, new in zip(reference["rows"], baseline, ratios, strict=True):
        r, expected = ref["r"], ref["log_ratio"]
        if old["r"] != r or old["mps_log_ratio"] != expected:
            raise ValueError("pair reference differs from the baseline profile")
        prior = old["nqs_log_ratio"]
        new = new if math.isfinite(new) else None
        rows.append(dict(r=r, mps_status=ref["status"], mps_log_ratio=expected, dilation4=prior, dilation5=new,
                         dilation5_minus_dilation4=new - prior if new is not None and prior is not None else None,
                         dilation5_minus_mps=new - expected if new is not None and expected is not None else None))
    return dict(reference=reference, baseline_step0=snapshot["baseline_step0"], variant_step0=identity(variant0),
                step0_weights_identical=True, checkpoint=dict(path=config["checkpoint"], **header), rows=rows)


def report(work):
    snapshot = check(work)
    run = work / "run"
    command = [sys.executable, "-B", str(work / "source/ScalingStudy/1D/adaptive_vmc.py"), "report", str(run)]
    native = json.loads(subprocess.check_output(command, text=True))
    result = dict(diagnostic=KIND, exclude_from_cold_start_capacity=True, snapshot=identity(work / "snapshot.json"),
                  baseline_report=snapshot["baseline_report"], frozen_summary=native)
    row, = native["seeds"]
    if row.get("training_config"):
        baseline_config = read(verify(snapshot["baseline_fit"]))["config"]
        if row["training_config"] != dict(baseline_config, output=str(run / "seed-707/fit")):
            raise ValueError("recorded variant training settings differ")
    completed = [item for item in row["evaluations"] if item.get("observables")]
    if completed:
        evaluations = [read(item["result"]) for item in completed]
        old_evals = [read(verify(item)) for item in snapshot["baseline_eval"]]
        old_by_seed = {item["config"]["seed"]: item for item in old_evals}
        for evaluation in evaluations:
            config = evaluation["config"]
            prior = old_by_seed[config["seed"]]["config"]
            if config != dict(prior, output=config["output"], checkpoint=config["checkpoint"]):
                raise ValueError("recorded variant evaluation settings differ")
        result["pair_profile"] = pair_comparison(work, snapshot, evaluations[0])
    write(work / "diagnostic-report.json", result)
    print(f"diagnostic report: {work / 'diagnostic-report.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "check", "preflight", "report"))
    parser.add_argument("work", type=Path)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--baseline-source", type=Path,
                        help="checkout containing the verified baseline fit and evaluation source")
    args = parser.parse_args()
    require_compute_node()
    work = args.work.resolve()
    if not args.work.is_absolute() or Path("/lustre") not in work.parents:
        parser.error("use an absolute Lustre study directory")
    if args.stage == "prepare":
        if not args.repo or not args.archive:
            parser.error("preparation requires --repo and --archive")
        archive = args.archive.resolve()
        baseline_source = (args.baseline_source or archive / BASELINE_SOURCE).resolve()
        prepare(args.repo.resolve(), archive, work, baseline_source)
    else:
        {"check": check, "preflight": preflight, "report": report}[args.stage](work)


if __name__ == "__main__":
    main()
