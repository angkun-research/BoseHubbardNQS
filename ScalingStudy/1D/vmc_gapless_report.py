"""Compare terminal frozen evaluations with the pilot's matched DMRG reference."""

import argparse
import hashlib
from pathlib import Path
from statistics import mean

from ed_fidelity import print_json, require_compute_node
from vmc_targets import compare, read_result


def verify_control(fit, control, config, change):
    archived = read_result(control / "result.json")["config"]
    differences = {key for key in config.keys() | archived.keys() if config.get(key) != archived.get(key)}
    if differences != {"output", change}:
        raise ValueError(f"unexpected training differences from {control}: {sorted(differences)}")
    if change == "width":
        return

    import scipy.linalg  # Load the SciPy runtime before Torch on ISAAC.
    import torch

    def weights(run):
        return torch.load(run / "vmc-000000.pt", map_location="cpu", weights_only=True)["state_dict"]

    current, prior = weights(fit), weights(control)
    if current.keys() != prior.keys() or not all(torch.equal(current[key], prior[key]) for key in current):
        raise ValueError(f"step-zero weights differ from {control}")


def summarize(arm, train, evaluation, reference, seeds, control_root, change):
    rows = []
    for seed in seeds:
        fit = arm / f"train-{train}" / f"seed-{seed}"
        training = read_result(fit / "result.json")
        config = training["config"]
        control = control_root / f"seed-{seed}"
        verify_control(fit, control, config, change)
        checkpoint = fit / f"vmc-{config['steps']:06d}.pt"
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        seed_root = arm / f"eval-{evaluation}" / f"seed-{seed}"
        evaluations = [read_result(path) for path in sorted(seed_root.glob("eval-*/result.json"))]
        if len(evaluations) != 2 or config["seed"] != seed:
            raise ValueError(f"seed {seed} requires one training run and two independent evaluations")
        for run in evaluations:
            header = run["checkpoint"]
            if (run["config"]["checkpoint"] != str(checkpoint.resolve())
                    or header["sha256"] != digest or header["training_seed"] != seed
                    or header["step"] != config["steps"]):
                raise ValueError(f"seed {seed} checkpoint provenance mismatch")
        target = compare(evaluations, reference)
        diagnostics = {}
        for run in evaluations:
            diagnostics[run["config"]["seed"]] = {
                name: {"interval": result["interval"], "ess": result["ess"],
                       "blocking": result["blocking"],
                       "chain_means": result["chain_means"],
                       "second_half_minus_first": mean(result["second_half_chain_means"])
                       - mean(result["first_half_chain_means"])}
                for name, result in run["observables"].items()
            }
        rows.append({"seed": seed, "training": config, "control": str(control),
                     "parameters": training["planned"]["parameter_count"],
                     "training_counts": training["counts"], "training_timing": training["timing"],
                     "checkpoint_sha256": digest, "target": target, "diagnostics": diagnostics})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", type=Path, help="Lustre output directory for the experiment arm")
    parser.add_argument("train", help="training Slurm array ID")
    parser.add_argument("evaluation", help="evaluation Slurm array ID")
    parser.add_argument("reference", type=Path, help="verified pilot DMRG reference JSON")
    parser.add_argument("seeds", type=int, nargs="+", help="training seeds to report")
    args = parser.parse_args()
    require_compute_node()
    control_name, changed_setting = {
        "sf-width24": ("vmc-l48-sf-w20-6667583", "width"),
        "bkt-burn64": ("vmc-l32-bkt-w20-512-6667650", "burn_in"),
        "bkt-mix10": ("vmc-l32-bkt-w20-512-6667650", "nonlocal_transfer_fraction"),
    }[args.arm.name]
    rows = summarize(args.arm, args.train, args.evaluation, read_result(args.reference), args.seeds,
                     args.reference.parent / control_name, changed_setting)
    counts = {status: sum(row["target"]["status"] == status for row in rows)
              for status in ("pass", "miss", "unresolved", "reference_unresolved")}
    print_json({"arm": str(args.arm), "training_array": args.train, "evaluation_array": args.evaluation,
                "reference": str(args.reference), "conditional_target_counts": counts, "seeds": rows})


if __name__ == "__main__":
    main()
