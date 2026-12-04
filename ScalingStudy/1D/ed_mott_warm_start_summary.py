#!/usr/bin/env python3
"""Compare the completed Mott warm-start array with its archived controls."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import subprocess
import sys

sys.dont_write_bytecode = True

from ed_fidelity import print_json, require_compute_node
from ed_protocol import CONFIRM_SEEDS, GATE, PHASES
from ed_vmc_bridge import model_config


ARCH = "ConvTransformer"
DISTANCES = (2, 3, 5)
ARMS = ("vmc", "exact_energy")
CONTROL_ARRAY = 6666736
REFERENCE_TOLERANCE = 1e-9


def read_json(path):
    return json.loads(path.read_text())


def observables(score):
    values = {"energy_per_site": score["energy_per_site"]}
    values.update({f"g1_r{r}": score["g1"][r - 1] for r in DISTANCES})
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("non-finite energy or correlation")
    return values


def scored_point(row, reference):
    score = row["exact_score"]
    infidelity = score["infidelity"]
    if not 0 <= infidelity <= 1 or not math.isclose(
        score["fidelity"] + infidelity, 1.0, rel_tol=0.0, abs_tol=1e-12,
    ):
        raise ValueError(f"invalid fidelity at step {row['step']}")
    values = observables(score)
    return {
        "step": row["step"], "fidelity": score["fidelity"], "infidelity": infidelity,
        "passes_ed_gate": infidelity <= GATE, **values,
        "absolute_errors": {key: abs(value - reference[key]) for key, value in values.items()},
    }


def trajectory(result, reference):
    config = result["config"]
    updates = list(range(1, config["steps"] + 1))
    expected_scores = sorted({*range(config["score_every"], config["steps"] + 1, config["score_every"]),
                              config["steps"]})
    if result["initial"]["step"] != 0:
        raise ValueError("missing shared step-zero score")
    arms = {}
    for name in ARMS:
        arm = result[name]
        if [row["update"] for row in arm["updates"]] != updates:
            raise ValueError(f"{name} has incomplete updates")
        if [row["step"] for row in arm["checkpoints"]] != expected_scores:
            raise ValueError(f"{name} has incomplete or unmatched scored steps")
        points = [scored_point(row, reference) for row in arm["checkpoints"]]
        arms[name] = {"intermediate_scores": points[:-1], "terminal": points[-1]}
    return {"shared_initial": scored_point(result["initial"], reference), "arms": arms}


def verify_initialization(archive, warm_path, warm, seed):
    trial = archive / "ed-l10-screen" / f"{ARCH}-split" / "confirmation" / ARCH / f"seed-{seed}" / "mott"
    checkpoint = (trial / "best.pt").resolve()
    supervised = read_json(trial / "result.json")
    settings = model_config(supervised["config"])
    if settings != model_config(warm["config"]):
        raise ValueError("archived supervised config does not match the warm-start config")
    expected = {
        "path": str(checkpoint), "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "model_config": settings, "supervised_step": supervised["best"]["step"],
        "supervised_infidelity": supervised["best"]["infidelity"],
    }
    if warm["config"]["init_checkpoint"] != str(checkpoint) or warm["provenance"]["initial_checkpoint"] != expected:
        raise ValueError("recorded initialization provenance differs from the archived checkpoint")
    run_record = read_json(warm_path.with_name("config.json"))
    if run_record["config"] != warm["config"] or run_record["provenance"]["initial_checkpoint"] != expected:
        raise ValueError("warm-start config.json disagrees with result.json")
    return expected


def compare_seed(archive, warm_root, seed):
    relative = Path(ARCH) / f"seed-{seed}" / "batch-512" / "result.json"
    warm_path = warm_root / relative
    control_path = archive / "ed-l10-mott-bridge" / f"production-{CONTROL_ARRAY}" / relative
    warm, control = read_json(warm_path), read_json(control_path)
    warm_config, control_config = warm["config"], control["config"]
    exceptions = {"output", "init_checkpoint"}
    matched = {key: value for key, value in warm_config.items() if key not in exceptions}
    if matched != {key: value for key, value in control_config.items() if key not in exceptions}:
        raise ValueError("training configs differ beyond output and checkpoint initialization")
    expected = dict(command="train", arch=ARCH, width=40, length=10, nmax=6, phase="mott",
                    seed=seed, sampler_seed=11000 + seed, steps=256, score_every=32, exact_energy=True)
    if any(matched[key] != value for key, value in expected.items()) or "init_checkpoint" in control_config:
        raise ValueError("unexpected seed, protocol, or control initialization")
    initialization = verify_initialization(archive, warm_path, warm, seed)

    settings, coupling = model_config(matched), PHASES["mott"]
    for run in (warm, control):
        if (run["model_config"] != settings or run["u_phys_over_t"] != coupling
                or run["legacy_u_code"] != coupling / 2):
            raise ValueError("result has unmatched model or Hamiltonian metadata")
    reference = observables(warm["reference"])
    control_reference = observables(control["reference"])
    if (warm["reference"]["dimension"] != control["reference"]["dimension"]
            or any(abs(value - control_reference[key]) > REFERENCE_TOLERANCE for key, value in reference.items())):
        raise ValueError("warm and control ED references disagree")
    return {
        "seed": seed, "matched_config": matched, "initial_checkpoint": initialization,
        "warm_start": {"result": str(warm_path), "ed_reference": reference, **trajectory(warm, reference)},
        "random_start": {"result": str(control_path), "ed_reference": control_reference,
                         **trajectory(control, control_reference)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="pilot archive containing array 6666736")
    parser.add_argument("--warm-root", type=Path, required=True, help="warm-start production-<array ID> directory")
    args = parser.parse_args()
    try:
        try:
            require_compute_node()
        except ValueError as error:
            raise ValueError("run this summary on a Slurm compute node") from error
        archive, warm_root = args.archive.resolve(), args.warm_root.resolve()
        rows = []
        for seed in CONFIRM_SEEDS:
            try:
                rows.append(compare_seed(archive, warm_root, seed))
            except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
                raise ValueError(f"seed {seed}: {error}") from error
        terminal_gate = {}
        for start in ("warm_start", "random_start"):
            terminal_gate[start] = {}
            for arm in ARMS:
                middle = median(row[start]["arms"][arm]["terminal"]["infidelity"] for row in rows)
                terminal_gate[start][arm] = {"median_infidelity": middle, "passes_ed_gate": middle <= GATE}
        print_json({"control_array": CONTROL_ARRAY, "ed_infidelity_gate": GATE,
                    "terminal_median_ed_gate": terminal_gate, "seeds": rows})
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
