"""Match model capacity, select SR settings, and report the 1D CNN comparison."""

import argparse
import hashlib
from pathlib import Path
from statistics import mean

from ed_fidelity import print_json, require_compute_node
from ed_protocol import model_cost
from vmc_targets import compare, read_result


MODELS = ("FCNet", "Conv1DNet", "DihedralConv1D")
SEEDS = (101, 202, 303)
TARGET_PARAMETERS = 15_000
REFERENCE_KEY = "L16-U3.275-n6"


def matched_width(model):
    return min(range(1, 257), key=lambda width: abs(model_cost(model, 16, 6, width)[0] - TARGET_PARAMETERS))


def select(base, reference):
    reference_row = next(row for row in reference["runs"] if row["cap"] == reference["reference"])
    targets = {"energy_per_site": (reference_row["energy_density"], 0.001, reference["energy_margin"])}
    for key, margin in reference["g1_margins"].items():
        value = reference_row["g1"][int(key) - 1]
        targets[f"g1_r{key}"] = (value, 0.05 * abs(value) + 0.0005, margin)

    trials = []
    for setting in range(4):
        trial = base / f"tune-{setting}"
        config = read_result(trial / "fit/result.json")["config"]
        values = read_result(trial / "eval/result.json")["observables"]
        errors = []
        for key, (target, tolerance, margin) in targets.items():
            interval = values[key]["interval"]
            if interval is None:
                break
            errors.append((max(abs(bound - target) for bound in interval) + margin) / tolerance)
        if len(errors) == len(targets):
            trials.append((max(errors), setting, config))
    if not trials:
        raise ValueError(f"no tuning setting yielded scorable intervals for {base.name}")
    return min(trials)[2]


def summarize_seed(base, seed, reference):
    run = base / f"seed-{seed}"
    fit = read_result(run / "fit/result.json")
    checkpoint = run / "fit/vmc-000256.pt"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assessments = []
    for eval_seed in (250000 + seed, 260000 + seed):
        result = read_result(run / f"eval-{eval_seed}/result.json")
        if (result["checkpoint"]["sha256"] != digest or result["config"]["checkpoint"] != str(checkpoint.resolve())
                or result["config"]["seed"] != eval_seed or result["checkpoint"]["training_seed"] != seed):
            raise ValueError(f"checkpoint or seed differs for {base.name} seed {seed}")
        assessments.append(result)

    diagnostics = {
        run["config"]["seed"]: {
            name: {"ess": row["ess"], "blocking": row["blocking"], "chain_means": row["chain_means"],
                   "second_half_minus_first": mean(row["second_half_chain_means"])
                   - mean(row["first_half_chain_means"])}
            for name, row in run["observables"].items()
        }
        for run in assessments
    }
    return {"seed": seed, "training_config": fit["config"], "training_counts": fit["counts"],
            "training_timing": fit["timing"], "planned_cost": fit["planned"], "checkpoint_sha256": digest,
            "target": compare(assessments, reference), "diagnostics": diagnostics}


def report(root, archive, reference):
    results = {}
    gate_roots = {
        "FCNet": (archive / "ed-l8-screen/FCNet-6653047", archive / "ed-l10-screen/FCNet-split"),
        "Conv1DNet": (archive / "ed-l8-screen/Conv1DNet-6653080", archive / "ed-l10-screen/Conv1DNet-split"),
        "DihedralConv1D": tuple(root / f"ed-l{length}-screen/DihedralConv1D-split" for length in (8, 10)),
    }
    for model in MODELS:
        base = root / "vmc" / model
        entry = {"ed": {}}
        results[model] = entry
        for length, gate_root in zip((8, 10), gate_roots[model]):
            path = gate_root / "report.json"
            entry["ed"][length] = {"report": str(path), "result": (
                read_result(path)[f"l{length}_screen"][model] if path.is_file() and path.stat().st_size else None
            )}
        if not base.is_dir():
            entry["status"] = "no_vmc_results"
            continue
        entry.update(width=matched_width(model), phases={})
        for phase in ("sf", "bkt"):
            rows = []
            for seed in SEEDS:
                try:
                    rows.append(summarize_seed(base / phase, seed, reference))
                except FileNotFoundError as error:
                    rows.append({"seed": seed, "missing_artifact": error.filename})
            counts = {status: sum(row.get("target", {}).get("status") == status for row in rows)
                      for status in ("pass", "miss", "unresolved", "reference_unresolved")}
            if any("missing_artifact" in row for row in rows):
                status = "incomplete"
            else:
                status = next((name for name in ("pass", "miss") if counts[name] >= 2), "unresolved")
            entry["phases"][phase] = {
                "seeds": rows, "conditional_target_counts": counts, "conditional_status": status,
            }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    width = commands.add_parser("width")
    width.add_argument("model", choices=MODELS)
    for command, help_text in (("select", "model tuning directory"), ("report", "campaign directory")):
        subparser = commands.add_parser(command)
        subparser.add_argument("directory", type=Path, help=help_text)
        subparser.add_argument("reference", type=Path)
        if command == "report":
            subparser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "width":
        print(matched_width(args.model))
    else:
        require_compute_node()
        reference = read_result(args.reference)
        if args.command == "select":
            config = select(args.directory, reference[REFERENCE_KEY])
            print(config["width"], config["lr"], config["sr_lambda"])
        else:
            print_json({"reference": str(args.reference), "models": report(args.directory, args.archive, reference)})


if __name__ == "__main__":
    main()
