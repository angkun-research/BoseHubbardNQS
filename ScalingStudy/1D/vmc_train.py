#!/usr/bin/env python3
"""Train gated large-ring VMC with Adam or centered SR on a Slurm compute node.

Provide both completed JSON outputs from ed_fidelity.py report-screen.
--dry-run checks qualification and configuration without numerical imports.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

sys.dont_write_bytecode = True

from ed_fidelity import REPO, print_json, require_compute_node, runtime_options, source_provenance
from ed_protocol import (
    TWO_BODY,
    ATTENTION, CONFIRM_SEEDS, GATE, GUTZWILLER_JASTROW, PHASES, SCREEN_MODELS, TRANSLATION_CONV, model_cost,
    validate_gj_width,
)
from vmc_sr import workload as sr_workload


LENGTHS = (16, 24, 32, 48, 64)
NMAX = 6
NONLOCAL_TRANSFER_FRACTION = 0.25
UNQUALIFIED_DIAGNOSTIC_MODELS = (GUTZWILLER_JASTROW, TRANSLATION_CONV, TWO_BODY)


def allow_unqualified_diagnostic(args, arch):
    allowed = getattr(args, "allow_unqualified", False)
    if allowed and (not getattr(args, "diagnostic", False) or arch not in UNQUALIFIED_DIAGNOSTIC_MODELS):
        raise ValueError("--allow-unqualified requires --diagnostic and a supported diagnostic model")
    return allowed


def qualification(path, length, arch, *, allow_unqualified=False):
    """Validate the current report-screen schema and the selected candidate's evidence."""
    if allow_unqualified and arch not in UNQUALIFIED_DIAGNOSTIC_MODELS:
        raise ValueError("qualification overrides are restricted to supported diagnostic arms")
    if path is None:
        if allow_unqualified:
            return dict(length=length, arch=arch, ed_gate_status="not_screened")
        raise ValueError(f"{arch} requires an L={length} confirmation report")
    raw = path.read_bytes()
    report = json.loads(raw)
    if not isinstance(report, dict):
        raise ValueError(f"L={length} requires a completed report-screen JSON object")
    screen = report.get(f"l{length}_screen")
    if not isinstance(screen, dict) or not screen:
        raise ValueError(f"{path} has no L={length} confirmation results")
    expected_tasks = len(screen) * len(PHASES) * len(CONFIRM_SEEDS)
    if report.get("missing_results") != [] or report.get("completed_tasks") != expected_tasks:
        raise ValueError(f"L={length} confirmation report is incomplete")
    entry = screen.get(arch)
    if not isinstance(entry, dict) or (not allow_unqualified and entry.get(f"l{length}_all_three_pass") is not True):
        raise ValueError(f"exact model {arch} must pass all three phases at L={length}")
    phases = entry.get("phases")
    if not isinstance(phases, dict) or phases.keys() != PHASES.keys():
        raise ValueError(f"L={length} report must include the three study phases for {arch}")
    expected_seeds = {str(seed) for seed in CONFIRM_SEEDS}
    medians = {}
    for phase, outcome in phases.items():
        scores = outcome.get("seed_infidelities") if isinstance(outcome, dict) else None
        if not isinstance(scores, dict) or scores.keys() != expected_seeds or outcome.get("missing_seeds") != []:
            raise ValueError(f"L={length} {arch} {phase} requires all confirmation seeds")
        if any(type(score) not in (int, float) or not 0 <= score <= 1 for score in scores.values()):
            raise ValueError(f"L={length} {arch} {phase} has an invalid seed infidelity")
        middle = median(scores.values())
        passed = middle <= GATE
        if (outcome.get("default_pass") is not passed or outcome.get("median_infidelity") != middle
                or (not passed and not allow_unqualified)):
            raise ValueError(f"L={length} {arch} {phase} fails the median infidelity gate")
        medians[phase] = middle
    result = {"length": length, "arch": arch, "path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest(),
              "completed_tasks": expected_tasks, "median_infidelity": medians}
    if allow_unqualified:
        phase_passes = {phase: middle <= GATE for phase, middle in medians.items()}
        passed = all(phase_passes.values())
        if entry.get(f"l{length}_all_three_pass") is not passed:
            raise ValueError(f"L={length} {arch} all-phase result disagrees with its medians")
        result.update(ed_gate_status="passed" if passed else "failed", phase_pass=phase_passes)
    return result


def coupling_schedule(tokens, steps, target):
    segments = []
    start = 1
    for token in tokens:
        try:
            coupling_text, duration_text = token.split(":")
            coupling, duration = float(coupling_text), int(duration_text)
        except ValueError as error:
            raise ValueError(f"invalid coupling segment {token!r}; use U:updates") from error
        if not math.isfinite(coupling) or coupling <= 0 or duration <= 0:
            raise ValueError("ramp couplings must be finite and positive and durations must be positive")
        segments.append({"u_phys_over_t": coupling, "first_update": start, "last_update": start + duration - 1})
        start += duration
    if start > steps:
        raise ValueError("the coupling ramp must leave at least one update at the canonical target")
    segments.append({"u_phys_over_t": target, "first_update": start, "last_update": steps})
    couplings = [segment["u_phys_over_t"] for segment in segments]
    direction = 1 if couplings[0] < target else -1
    if any(direction * (right - left) <= 0 for left, right in zip(couplings, couplings[1:])):
        raise ValueError("ramp couplings must move strictly in one direction toward the canonical target")
    return segments


def prepare(args):
    allow_unqualified = allow_unqualified_diagnostic(args, args.arch)
    validate_gj_width(args.arch, args.width)
    if args.width <= 0 or (args.arch in ATTENTION and args.width % 4):
        raise ValueError("width must be positive and divisible by four for attention models")
    if min(args.steps, args.walkers, args.sample_steps, args.checkpoint_every, args.threads, args.chunk_size) <= 0:
        raise ValueError("steps, walkers, sample steps, checkpoint interval, threads and chunk size must be positive")
    if args.burn_in < 0 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("burn-in must be nonnegative and learning rate finite and positive")
    initial_burn_in = getattr(args, "initial_burn_in", 0)
    if initial_burn_in < 0:
        raise ValueError("initial burn-in must be nonnegative")
    init_checkpoint = getattr(args, "init_checkpoint", None)
    if init_checkpoint is not None and not init_checkpoint.is_file():
        raise ValueError("initial checkpoint must name an existing large_vmc checkpoint file")
    coupling = PHASES[args.phase]
    ramp = getattr(args, "coupling_ramp", None)
    ramp_burn_in = getattr(args, "ramp_burn_in", None)
    if ramp:
        if init_checkpoint is None or ramp_burn_in is None or ramp_burn_in <= 0:
            raise ValueError("a coupling ramp requires --init-checkpoint and an explicit positive --ramp-burn-in")
        ramp = coupling_schedule(ramp, args.steps, coupling)
    elif ramp_burn_in is not None:
        raise ValueError("--ramp-burn-in requires --coupling-ramp")
    fraction = args.nonlocal_transfer_fraction
    if fraction is not None and not 0 < fraction <= 1:
        raise ValueError("nonlocal transfer fraction must be in (0, 1]")
    if not math.isfinite(args.sr_lambda) or args.sr_lambda <= 0 or min(args.sr_jacobian_chunk, args.sr_workspace_mib) <= 0:
        raise ValueError("SR lambda must be finite and positive, with positive Jacobian chunk and workspace limit")
    spring_momentum = getattr(args, "spring_momentum", None)
    spring_step_cap = getattr(args, "spring_step_cap", None)
    if args.optimizer == "spring":
        if (spring_momentum is None or not 0 <= spring_momentum < 1 or spring_step_cap is None
                or not math.isfinite(spring_step_cap) or spring_step_cap <= 0):
            raise ValueError("SPRING requires --spring-momentum in [0, 1) and a finite positive --spring-step-cap")
    elif spring_momentum is not None or spring_step_cap is not None:
        raise ValueError("SPRING options require --optimizer spring")
    scheduled_damping = args.sr_lambda_final is not None or args.sr_lambda_decay_after is not None
    if scheduled_damping and (
        args.optimizer not in ("sr", "spring") or args.sr_lambda_final is None or args.sr_lambda_decay_after is None
        or not math.isfinite(args.sr_lambda_final) or not 0 < args.sr_lambda_final < args.sr_lambda
        or not 1 <= args.sr_lambda_decay_after < args.steps
    ):
        raise ValueError("SR decay requires a smaller positive final lambda and a hold strictly inside the update budget")
    lr_final = getattr(args, "lr_final", None)
    lr_decay_after = getattr(args, "lr_decay_after", None)
    scheduled_lr = lr_final is not None or lr_decay_after is not None
    if scheduled_lr and (
        args.optimizer != "sr" or lr_final is None or lr_decay_after is None
        or not math.isfinite(lr_final) or not 0 < lr_final < args.lr
        or not 1 <= lr_decay_after < args.steps
    ):
        raise ValueError("LR decay requires direct SR, a smaller positive final LR, and a hold strictly inside the update budget")
    sampler_seed = args.sampler_seed if args.sampler_seed is not None else (args.seed + 1) % 2**32
    if not 0 <= args.seed < 2**32 or not 0 <= sampler_seed < 2**32 or sampler_seed == args.seed:
        raise ValueError("initialization and sampler seeds must be distinct integers in [0, 2**32)")
    if args.output.exists():
        raise ValueError("choose a new output directory")
    reports = [qualification(path, length, args.arch, allow_unqualified=allow_unqualified)
               for path, length in ((args.screen_l8, 8), (args.screen_l10, 10))]
    if allow_unqualified and args.arch == TRANSLATION_CONV and not any(
        report["ed_gate_status"] == "failed" for report in reports
    ):
        raise ValueError("a TranslationConv1D qualification override requires a completed failing confirmation report")
    config = vars(args).copy()
    config.pop("diagnostic", None)
    config.pop("allow_unqualified", None)
    if allow_unqualified:
        config.update(diagnostic=True, allow_unqualified=True)
    config.pop("spring_momentum", None)
    config.pop("spring_step_cap", None)
    config.pop("lr_final", None)
    config.pop("lr_decay_after", None)
    for key in ("dry_run", "screen_l8", "screen_l10", "nonlocal_transfer_fraction"):
        config.pop(key)
    for key in ("initial_burn_in", "init_checkpoint", "coupling_ramp", "ramp_burn_in"):
        config.pop(key, None)
    if not scheduled_damping:
        config.pop("sr_lambda_final")
        config.pop("sr_lambda_decay_after")
    config.update(output=str(args.output.resolve()), nmax=NMAX, particles=args.length, t=1.0, mu=0.0,
                  boundary="periodic", pbc=True, u_phys_over_t=coupling, legacy_u_code=coupling / 2,
                  sampler_seed=sampler_seed)
    parameters, forward_flops = model_cost(args.arch, args.length, NMAX, args.width)
    planned = {
        "parameter_count": parameters, "forward_flops_per_amplitude_estimate": forward_flops,
        "burn_in_proposals": args.walkers * args.burn_in * args.steps,
        "measurement_proposals": args.walkers * args.sample_steps * args.steps,
        "retained_samples": args.walkers * args.sample_steps * args.steps,
        "sampler_policy": {
            "initial_walkers": "Seeded fixed-number configurations from the legacy initializer",
            "initial_extra_burn_in": 0, "burn_in_before_each_update": args.burn_in,
            "between_updates": "Persistent walkers across optimizer updates",
        },
        "initialization": "Fresh seeded ED model constructor at target L. Original initializers and tensor shapes. No rescaling or checkpoint transfer.",
        "capacity": "Explicit width at each L. Parameter count follows the unchanged architecture at that L.",
    }
    if init_checkpoint is not None:
        config["init_checkpoint"] = str(init_checkpoint.resolve())
        planned["initialization"] = "Weight-only large_vmc checkpoint transfer with fresh seeded walkers and optimizer state."
        planned["initial_checkpoint_metadata_validated_at_runtime"] = True
    if initial_burn_in:
        config["initial_burn_in"] = initial_burn_in
        planned["sampler_policy"]["initial_extra_burn_in"] = initial_burn_in
        planned["initial_burn_in_proposals"] = args.walkers * initial_burn_in
        planned["initial_burn_in_forward_amplitude_rows"] = args.walkers + planned["initial_burn_in_proposals"]
    if ramp:
        config.update(coupling_ramp=ramp, ramp_burn_in=ramp_burn_in)
        planned["sampler_policy"]["burn_in_after_each_coupling_jump"] = ramp_burn_in
        planned["ramp_burn_in_proposals"] = len(ramp) * args.walkers * ramp_burn_in
        planned["ramp_burn_in_forward_amplitude_rows"] = len(ramp) * args.walkers * (1 + ramp_burn_in)
    if fraction is not None:
        config["nonlocal_transfer_fraction"] = fraction
        planned["sampler_policy"]["proposal"] = (
            f"{1 - fraction:.6g} probability of a legacy nearest-neighbor hop and "
            f"{fraction:.6g} probability of a uniform ordered distinct-site transfer. "
            "Invalid transfers are self moves."
        )
    if args.optimizer in ("sr", "spring"):
        planned["sr"] = sr_workload(args.walkers * args.sample_steps, parameters,
                                    args.sr_jacobian_chunk, args.sr_workspace_mib,
                                    spring_momentum=spring_momentum)
        planned["sr_step_policy"] = "Fixed learning rate and ridge. Direct update without clipping or retries. Numerical failure stops the run."
        if scheduled_damping:
            planned["sr_step_policy"] = (
                "Fixed learning rate and scheduled ridge. Direct update without clipping or retries. Numerical failure stops the run."
            )
            planned["sr_damping_schedule"] = {
                "rule": "log-linear after the hold",
                "initial": args.sr_lambda, "hold_through_update": args.sr_lambda_decay_after,
                "final": args.sr_lambda_final, "final_update": args.steps,
            }
        if scheduled_lr:
            config.update(lr_final=lr_final, lr_decay_after=lr_decay_after)
            ridge_policy = "scheduled ridge" if scheduled_damping else "fixed ridge"
            planned["sr_step_policy"] = (
                f"Scheduled learning rate and {ridge_policy}. Direct update without clipping or retries. "
                "Numerical failure stops the run."
            )
            planned["sr_lr_schedule"] = {
                "rule": "log-linear after the hold",
                "initial": args.lr, "hold_through_update": lr_decay_after,
                "final": lr_final, "final_update": args.steps,
            }
        if args.optimizer == "spring":
            config.update(spring_momentum=spring_momentum, spring_step_cap=spring_step_cap)
            planned["sr_step_policy"] = (
                "Project the decayed previous uncapped direction into the centered ridge system and cap the "
                "Euclidean update norm. Start with a zero prior. Numerical failure stops the run."
            )
    return config, reports, planned


def run(args):
    config, reports, planned = prepare(args)
    if args.dry_run:
        print_json({"config": config, "qualification": reports, "planned": planned})
        return
    if args.threads > require_compute_node():
        raise ValueError("requested threads exceed Slurm CPUs per task")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(args.threads)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    from vmc_train_fit import load_initial_checkpoint, train

    provenance = source_provenance()
    initial_weights = None
    if "init_checkpoint" in config:
        load_started = time.perf_counter()
        initial_weights, initialization = load_initial_checkpoint(config)
        load_seconds = time.perf_counter() - load_started
        config["init_checkpoint_sha256"] = initialization["sha256"]
        if "coupling_ramp" in config:
            config["ramp_source_u_phys_over_t"] = initialization["source"]["u_phys_over_t"]
        provenance["initial_checkpoint"] = initialization
    paths = ["ScalingStudy/1D/vmc_train.py", "ScalingStudy/1D/vmc_train_fit.py", "ScalingStudy/1D/vmc_sr.py",
             "pythonTest/vmc_utils.py", "pythonTest/vmc_utils_gpu.py"]
    if "nonlocal_transfer_fraction" in config:
        paths.append("ScalingStudy/1D/vmc_proposals.py")
    for path in paths:
        provenance["source_sha256"][path] = hashlib.sha256((REPO / path).read_bytes()).hexdigest()
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=False)
    metadata = {"schema_version": 1, "config": config, "qualification": reports, "planned": planned,
                "provenance": provenance}
    (output / "config.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    result = train(config, output, planned["parameter_count"], initial_weights=initial_weights)
    if initial_weights is not None:
        result["timing"]["init_checkpoint_load_seconds"] = load_seconds
    result.update(metadata)
    partial = output / "result.json.tmp"
    partial.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    partial.replace(output / "result.json")
    print(f"result={output / 'result.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--screen-l8", type=Path, help="completed L=8 report-screen JSON")
    parser.add_argument("--screen-l10", type=Path, help="completed L=10 report-screen JSON")
    parser.add_argument("--diagnostic", action="store_true", help="label an explicit unqualified run as diagnostic")
    parser.add_argument("--allow-unqualified", action="store_true", help="allow targeted diagnostics for the two new arms")
    parser.add_argument("--arch", choices=(*SCREEN_MODELS, TWO_BODY), required=True, help="exact passing model name")
    parser.add_argument("--length", choices=LENGTHS, type=int, required=True)
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--width", type=int, required=True, help="original constructor width or RBM hidden-unit count")
    parser.add_argument("--seed", type=int, required=True, help="run seed, also the seed for fresh model weights")
    parser.add_argument("--init-checkpoint", type=Path,
                        help="transfer weights from a compatible large_vmc checkpoint, including from another phase")
    parser.add_argument("--coupling-ramp", nargs="+", metavar="U:updates",
                        help="intermediate physical couplings before the remaining updates at the target phase")
    parser.add_argument("--ramp-burn-in", type=int, metavar="N",
                        help="extra discarded proposals per walker after each coupling jump")
    parser.add_argument("--sampler-seed", type=int, help="defaults to the initialization seed plus one modulo 2**32")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-final", type=float, help="optional final step size for direct SR")
    parser.add_argument("--lr-decay-after", type=int, help="last update at the initial direct-SR step size")
    parser.add_argument("--steps", type=int, required=True, help="number of optimizer updates")
    parser.add_argument("--optimizer", choices=("adam", "sr", "spring"), default="adam")
    parser.add_argument("--spring-momentum", type=float, help="decay of the previous uncapped SPRING direction")
    parser.add_argument("--spring-step-cap", type=float, help="maximum Euclidean parameter displacement per update")
    parser.add_argument("--sr-lambda", type=float, default=1e-3, help="initial or fixed positive ridge in the centered SR system")
    parser.add_argument("--sr-lambda-final", type=float, help="optional positive damping at the final SR update")
    parser.add_argument("--sr-lambda-decay-after", type=int, help="last update at the initial damping before log-linear decay")
    parser.add_argument("--sr-jacobian-chunk", type=int, default=32, help="maximum SR Jacobian rows per autodiff batch")
    parser.add_argument("--sr-workspace-mib", type=int, default=4096, help="cap on estimated dense SR workspace")
    parser.add_argument("--walkers", type=int, default=64)
    parser.add_argument("--initial-burn-in", type=int, default=0,
                        help="extra discarded proposals per walker before the first update")
    parser.add_argument("--burn-in", type=int, default=32, help="discarded proposals per walker per update")
    parser.add_argument("--sample-steps", type=int, default=8, help="retained configurations per walker per update")
    mixture = parser.add_mutually_exclusive_group()
    mixture.add_argument("--mix-nonlocal", dest="nonlocal_transfer_fraction", action="store_const",
                         const=NONLOCAL_TRANSFER_FRACTION,
                         help="mix 25%% uniform distinct-site transfers into the study training proposals")
    mixture.add_argument("--nonlocal-transfer-fraction", type=float,
                         help="probability of a uniform distinct-site transfer, in (0, 1]")
    parser.add_argument("--checkpoint-every", type=int, default=25, help="write checkpoints every this many updates")
    parser.add_argument("--output", type=Path, required=True, help="new output directory on Lustre")
    parser.add_argument("--dry-run", action="store_true")
    runtime_options(parser)
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
