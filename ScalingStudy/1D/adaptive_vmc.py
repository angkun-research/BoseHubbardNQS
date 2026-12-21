#!/usr/bin/env python3
"""Plan, run and report one independently submitted 1D VMC capacity point."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys

sys.dont_write_bytecode = True

from dmrg_report import deep_mott_scoring_reference
from ed_fidelity import print_json, require_compute_node, runtime_options
from ed_protocol import TWO_BODY, CONFIRM_SEEDS, GJ_DIHEDRAL, GUTZWILLER_JASTROW, PHASES, TRANSLATION_CONV, model_cost
import vmc_evaluate
import vmc_train
from vmc_targets import compare, read_result


MODELS = (TWO_BODY, "FCNet", "Conv1DNet", "DihedralConv1D", GJ_DIHEDRAL, GUTZWILLER_JASTROW, TRANSLATION_CONV)
CAP = 1_000_000
SCREENS = {
    "FCNet": ("ed-l8-screen/FCNet-6653047", "ed-l10-screen/FCNet-split"),
    "Conv1DNet": ("ed-l8-screen/Conv1DNet-6653080", "ed-l10-screen/Conv1DNet-split"),
    "DihedralConv1D": tuple(f"convolution-20261202/ed-l{length}-screen/DihedralConv1D-split" for length in (8, 10)),
}
REFERENCES = {
    (24, "sf"): "dmrg-l24-gapless-vmc-reference.json",
    (24, "bkt"): "dmrg-l24-gapless-vmc-reference.json",
    (32, "bkt"): "dmrg-l32-bkt-vmc-reference-6667650.json",
    (48, "sf"): "dmrg-l48-sf-vmc-reference-6667583.json",
    (48, "bkt"): "dmrg-l48-bkt-vmc-reference-20261202.json",
}


def match_width(model, length, band):
    if not 1 <= band <= CAP:
        raise ValueError(f"choose a parameter band in [1, {CAP}]")
    if model in (GUTZWILLER_JASTROW, TWO_BODY):
        parameters, flops = model_cost(model, length, vmc_train.NMAX, 1)
        return dict(width=1, parameters=parameters, forward_flops=flops)
    width, before = 1, None
    while True:
        parameters, flops = model_cost(model, length, vmc_train.NMAX, width)
        if parameters > CAP:
            return before
        point = {"width": width, "parameters": parameters, "forward_flops": flops}
        if parameters >= band:
            if before is not None and band - before["parameters"] < parameters - band:
                return before
            return point
        before = point
        width += 1


def write_json(path, value, mode="x"):
    with path.open(mode) as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def fit_dir(root, seed):
    return root / f"seed-{seed}" / "fit"


def training_args(plan, root, seed):
    root = Path(plan.get("fit_root", root))
    options = dict(plan["training"], arch=plan["model"], width=plan["width"], length=plan["length"],
                   phase=plan["phase"], seed=seed, sampler_seed=10_000 + seed,
                   output=fit_dir(root, seed), dry_run=False)
    options["screen_l8"], options["screen_l10"] = (Path(path) if path is not None else None for path in plan["screens"])
    if "continuation" in plan:
        source = plan["continuation"]["source_by_seed"][str(seed)]
        options.update(init_checkpoint=source["checkpoint"]["path"], sampler_seed=source["continuation_sampler_seed"])
    if options.get("init_checkpoint"):
        options["init_checkpoint"] = Path(options["init_checkpoint"])
    return argparse.Namespace(**options)


def evaluation_args(plan, root, seed, pair):
    eval_seed = plan.get("evaluation_seed_base", 250_000) + 10_000 * pair + seed
    steps = plan["training"]["steps"]
    distances = plan["distances"]
    return argparse.Namespace(
        **plan["evaluation"], seed=eval_seed, length=plan["length"], nmax=vmc_train.NMAX,
        phase=plan["phase"], distances=distances, number_blocks=distances, dry_run=False,
        checkpoint=fit_dir(Path(plan.get("fit_root", root)), seed) / f"vmc-{steps:06d}.pt",
        output=root / f"seed-{seed}" / f"eval-{eval_seed}",
    )


def evaluation_proposal(evaluation, fraction):
    if fraction is not None:
        if not 0 < fraction <= 1:
            raise ValueError("evaluation nonlocal transfer fraction must lie in (0, 1]")
        evaluation["nonlocal_transfer_fraction"] = fraction


def pinned_json(path):
    raw = path.read_bytes()
    return json.loads(raw), {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}


def failed_prefix(plan, seed):
    return plan.get("continuation", {}).get("failed_source_by_seed", {}).get(str(seed))


def eligible_indices(plan, stage):
    train = [index for index, seed in enumerate(plan["seeds"]) if not failed_prefix(plan, seed)]
    return [2 * index + pair for index in train for pair in range(2)] if stage == "eval" else train


def initial_digest(plan, seed):
    if "continuation" in plan:
        return plan["continuation"]["source_by_seed"][str(seed)]["checkpoint"]["sha256"]
    return plan.get("initial_checkpoint_sha256")


def verify_fit(plan, root, seed, fit):
    args = training_args(plan, root, seed)
    expected = {key: value for key, value in plan["training"].items() if value is not None}
    expected.update(arch=args.arch, length=args.length, phase=args.phase, width=args.width, seed=seed,
                    sampler_seed=args.sampler_seed, nmax=vmc_train.NMAX, output=str(args.output))
    if getattr(args, "init_checkpoint", None):
        expected["init_checkpoint"] = str(args.init_checkpoint)
    if "coupling_ramp" in expected:
        expected["coupling_ramp"] = vmc_train.coupling_schedule(
            expected["coupling_ramp"], args.steps, PHASES[args.phase]
        )
    if (any(fit["config"].get(key) != value for key, value in expected.items())
            or fit["planned"] != plan["planned_training"] or fit["qualification"] != plan["qualification"]):
        raise ValueError("training metadata disagrees with the manifest")
    if fit["config"].get("init_checkpoint_sha256") != initial_digest(plan, seed):
        raise ValueError("training initialization digest disagrees with the manifest")


def continuation_plan(args, plan, *, single_seed=None):
    if args.continuation_sampler_seed_base is None or args.continuation_eval_seed_base is None:
        raise ValueError("--continue-from requires explicit continuation sampler and evaluation seed bases")
    require_compute_node()
    from vmc_train_fit import load_initial_checkpoint

    source = args.continue_from.resolve()
    original, manifest = pinned_json(source / "manifest.json")
    if (original["schema_version"] != 1 or Path(original["root"]) != source
            or (sorted(original["seeds"]) != sorted(CONFIRM_SEEDS) if single_seed is None else original["seeds"] != [single_seed])
            or "fit_root" in original or "continuation" in original
            or original["training"].get("init_checkpoint") or original["training"].get("coupling_ramp")):
        raise ValueError("continuation requires an original, cold-start three-seed training plan")
    for field in ("model", "phase", "length", "width", "parameters"):
        if original[field] != plan[field]:
            raise ValueError(f"source and continuation {field} differ")

    seeds = original["seeds"]
    prefix_steps = original["training"]["steps"]
    source_eval_seeds = [evaluation_args(original, source, seed, pair).seed
                         for seed in seeds for pair in range(2)]
    used_seeds = set(seeds) | set(source_eval_seeds)
    entries = {}
    failed = {}
    for index, seed in enumerate(seeds):
        path = fit_dir(source, seed)
        result_path = path / "result.json"
        task, task_file = pinned_json(task_path(source, "train", index))
        if task["stage"] != "train" or task["seed"] != seed or task["index"] != index or not task.get("job_id"):
            raise ValueError(f"source task identity differs for seed {seed}")
        if task["status"] == "failed" and not result_path.exists() and not result_path.is_symlink():
            failed[str(seed)] = {
                "status": "training_failed", "failure_stage": "prefix",
                "training_task": task_file, "source_job_id": str(task["job_id"]),
                "reason": task.get("reason"), "expected_training_result": str(result_path),
            }
            used_seeds.add(training_args(original, source, seed).sampler_seed)
            continue
        if task["status"] != "completed":
            raise ValueError(f"source training did not complete for seed {seed}")
        fit, result = pinned_json(result_path)
        if str(task["job_id"]) != str(fit["runtime"]["job_id"]):
            raise ValueError(f"source training did not complete for seed {seed}")
        verify_fit(original, source, seed, fit)
        if fit["planned"]["parameter_count"] != plan["parameters"]:
            raise ValueError(f"source fit parameter count differs for seed {seed}")
        filename = f"vmc-{prefix_steps:06d}.pt"
        checkpoints = fit["checkpoints"]
        if not checkpoints or (checkpoints[-1]["path"], checkpoints[-1]["step"]) != (filename, prefix_steps):
            raise ValueError(f"source seed {seed} has no completed terminal checkpoint at {prefix_steps}")
        checkpoint = (path / filename).resolve()
        _, provenance = load_initial_checkpoint(dict(fit["config"], init_checkpoint=str(checkpoint)))
        source_sampler = fit["config"]["sampler_seed"]
        if (provenance["step"], provenance["source"]["phase"], provenance["source_seed"],
                provenance["source_sampler_seed"]) != (prefix_steps, plan["phase"], seed, source_sampler):
            raise ValueError(f"source checkpoint step, phase or seed metadata differs for seed {seed}")
        used_seeds.add(source_sampler)
        entries[str(seed)] = {
            "checkpoint": {"path": str(checkpoint), "sha256": provenance["sha256"]},
            "training_result": result, "training_task": task_file, "source_job_id": str(task["job_id"]),
            "source_sampler_seed": source_sampler,
            "continuation_sampler_seed": args.continuation_sampler_seed_base + seed,
        }
    if len(entries) < (2 if single_seed is None else 1):
        raise ValueError("continuation requires at least two verified source fits")
    for field in ("path", "sha256"):
        if len({entry["checkpoint"][field] for entry in entries.values()}) != len(entries):
            raise ValueError(f"source checkpoints must have distinct {field} values")

    plan.update(seeds=seeds, evaluation_seed_base=args.continuation_eval_seed_base)
    evaluation_seeds = [evaluation_args(plan, Path(plan["root"]), seed, pair).seed
                        for seed in seeds if str(seed) in entries for pair in range(2)]
    new_seeds = [entry["continuation_sampler_seed"] for entry in entries.values()] + evaluation_seeds
    if (not all(0 <= seed < 2**32 for seed in new_seeds) or len(set(new_seeds)) != len(new_seeds)
            or used_seeds.intersection(new_seeds)):
        raise ValueError("continuation sampler and evaluation seeds must be distinct uint32 values unused by the source")
    plan["continuation"] = dict(
        kind="same_phase_weight_only", source_manifest=manifest, source_by_seed=entries, prefix_steps=prefix_steps,
        failed_source_by_seed=failed,
        additional_steps=plan["training"]["steps"], total_updates=prefix_steps + plan["training"]["steps"],
        source_stream_seeds=sorted(used_seeds), original_continuation_eval_seeds=evaluation_seeds,
        optimizer_and_walkers="fresh for each continuation seed",
    )


def plan_run(args):
    diagnostic_seed = getattr(args, "diagnostic_seed", None)
    if diagnostic_seed is not None and not args.diagnostic:
        raise ValueError("--diagnostic-seed requires --diagnostic")
    allow_unqualified = vmc_train.allow_unqualified_diagnostic(args, args.model)
    root, archive = args.output.resolve(), args.archive.resolve()
    band = args.band
    if band is None:
        if args.model not in (GUTZWILLER_JASTROW, TWO_BODY):
            raise ValueError("--band is required for width-adjustable models")
        band = model_cost(args.model, args.length, vmc_train.NMAX, 1)[0]
    point = match_width(args.model, args.length, band)
    reference_path = (args.reference or archive / REFERENCES.get((args.length, args.phase), "dmrg-coverage.json")).resolve()
    raw = reference_path.read_bytes()
    reference_key = f"L{args.length}-U{PHASES[args.phase]:g}-n{vmc_train.NMAX}"
    reference = json.loads(raw).get(reference_key)
    if not reference:
        raise ValueError(f"{reference_path} lacks a scorable {reference_key}; supply a matched --reference")
    reference_record = dict(path=str(reference_path), sha256=hashlib.sha256(raw).hexdigest(),
                            key=reference_key, data=reference)
    if args.phase == "mott":
        reference_record["scoring"] = deep_mott_scoring_reference(reference)
    elif reference["status"] not in ("crossing", "no_certified_crossing_below_reference"):
        raise ValueError(f"{reference_path} lacks a scorable {reference_key}; supply a matched --reference")
    distances = sorted(map(int, reference_record.get("scoring", reference)["g1_margins"]))
    if args.phase != "mott" and not {args.length // 4, args.length // 2}.issubset(distances):
        raise ValueError("the reference must cover both L/4 and L/2")
    screen_overrides = (args.screen_l8, args.screen_l10)
    if args.model not in SCREENS:
        if not allow_unqualified and None in screen_overrides:
            raise ValueError(f"{args.model} requires explicit --screen-l8 and --screen-l10 confirmation reports")
        screens = [str(path.resolve()) if path is not None else None for path in screen_overrides]
    else:
        screens = [str((override or archive / folder / "report.json").resolve())
                   for override, folder in zip(screen_overrides, SCREENS[args.model])]
    environment = {"cpu": "torch-cpu-6652940", "cuda": "torch-cu124-6658551"}[args.device]
    python = (args.python or archive / environment / "bin/python").absolute()
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError(f"Python executable is unavailable: {python}")
    if args.optimizer in ("sr", "spring") and args.sr_lambda is None:
        raise ValueError(f"{args.optimizer.upper()} requires an explicit --sr-lambda")
    train_fields = ("optimizer", "lr", "steps", "walkers", "sample_steps", "burn_in", "checkpoint_every",
                    "sr_lambda", "sr_lambda_final", "sr_lambda_decay_after", "sr_jacobian_chunk",
                    "sr_workspace_mib", "nonlocal_transfer_fraction", "device", "threads", "chunk_size")
    training = {key: getattr(args, key) for key in train_fields}
    if allow_unqualified:
        training.update(diagnostic=True, allow_unqualified=True)
    for key in ("spring_momentum", "spring_step_cap", "lr_final", "lr_decay_after"):
        value = getattr(args, key, None)
        if value is not None:
            training[key] = value
    if args.initial_burn_in:
        training["initial_burn_in"] = args.initial_burn_in
    if args.init_checkpoint:
        training["init_checkpoint"] = str(args.init_checkpoint.resolve())
    if args.coupling_ramp:
        training["coupling_ramp"] = args.coupling_ramp
    if args.ramp_burn_in is not None:
        training["ramp_burn_in"] = args.ramp_burn_in
    if training["sr_lambda"] is None:
        training["sr_lambda"] = 0.001  # The base trainer validates this unused field for Adam.
    evaluation = dict(device=args.eval_device or args.device, threads=args.threads, chunk_size=args.chunk_size,
                      chains=args.eval_chains,
                      steps=args.eval_steps, burn_in=args.eval_burn_in, retain_every=args.retain_every,
                      batch_steps=16, block_sizes=args.block_sizes, confidence=0.95)
    evaluation_proposal(evaluation, args.eval_nonlocal_fraction)
    if (args.eval_chains < 2 or min(args.eval_steps, args.eval_burn_in, args.retain_every) <= 0
            or len(set(args.block_sizes)) != len(args.block_sizes)
            or any(size <= 0 or args.eval_steps % size or args.eval_steps // size < 4 for size in args.block_sizes)):
        raise ValueError("invalid frozen-evaluation schedule; use at least two chains and four complete blocks per chain")
    seeds = [707 if diagnostic_seed is None else diagnostic_seed] if args.diagnostic else list(CONFIRM_SEEDS)
    plan = dict(schema_version=1, root=str(root), archive=str(archive), python=str(python), model=args.model,
                length=args.length, phase=args.phase, requested_parameters=band, **point, seeds=seeds,
                screens=screens, training=training, evaluation=evaluation, distances=distances,
                reference=reference_record)
    if getattr(args, "continue_from", None):
        if args.diagnostic or args.init_checkpoint or args.coupling_ramp:
            raise ValueError("--continue-from requires the three-seed plan and cannot combine with another transfer or ramp")
        continuation_plan(args, plan)
    elif (getattr(args, "continuation_sampler_seed_base", None) is not None
          or getattr(args, "continuation_eval_seed_base", None) is not None):
        raise ValueError("continuation seed bases require --continue-from")
    train_indices = eligible_indices(plan, "train")
    eval_indices = eligible_indices(plan, "eval")
    train_args = training_args(plan, root, plan["seeds"][train_indices[0]])
    if args.diagnostic:
        streams = (train_args.seed, train_args.sampler_seed,
                   *(evaluation_args(plan, root, train_args.seed, pair).seed for pair in eval_indices))
        if not all(0 <= seed < 2**32 for seed in streams):
            raise ValueError("diagnostic initialization, sampler and paired evaluation seeds must fit uint32")
    _, qualifications, estimate = vmc_train.prepare(train_args)
    plan.update(qualification=qualifications, planned_training=estimate)
    if args.init_checkpoint:
        plan["initial_checkpoint_sha256"] = hashlib.sha256(args.init_checkpoint.read_bytes()).hexdigest()
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "manifest.json", plan)
    summary = dict(manifest=str(root / "manifest.json"), requested_parameters=band, **point,
                   train_tasks=len(train_indices), evaluation_tasks=len(eval_indices))
    if allow_unqualified:
        summary.update(qualification=qualifications, exclude_from_cold_start_capacity=True)
    if "continuation" in plan:
        summary.update(train_array=",".join(map(str, train_indices)), eval_array=",".join(map(str, eval_indices)),
                       cohort_size=len(plan["seeds"]))
    print_json(summary)


def task_path(root, stage, index):
    return root / f"{stage}-{index}.json"


def refine_evaluations(args):
    source, root = args.source.resolve(), args.output.resolve()
    plan = read_result(source / "manifest.json")
    if Path(plan["root"]) != source or "fit_root" in plan:
        raise ValueError("supply the original training point")
    evaluation = plan["evaluation"]
    device = args.eval_device or evaluation["device"]
    fraction = args.eval_nonlocal_fraction
    changed_recipe = (device != evaluation["device"]
                      or (fraction is not None and fraction != evaluation.get("nonlocal_transfer_fraction")))
    if (args.steps < evaluation["steps"]
            or (args.steps == evaluation["steps"] and not changed_recipe)
            or any(args.steps % size for size in evaluation["block_sizes"])):
        raise ValueError("use longer evaluations or change the device or proposal mixture, preserving complete blocks")
    if args.burn_in < evaluation["burn_in"] or args.seed_base < 300_000:
        raise ValueError("keep at least the original burn-in and use a fresh evaluation seed base of at least 300000")
    evaluation.update(device=device, steps=args.steps, burn_in=args.burn_in)
    evaluation_proposal(evaluation, fraction)
    plan.update(root=str(root), fit_root=str(source), evaluation_seed_base=args.seed_base)
    if "continuation" in plan:
        lineage = plan["continuation"]
        reserved = set(lineage["source_stream_seeds"] + lineage["original_continuation_eval_seeds"])
        reserved.update(entry["continuation_sampler_seed"] for entry in lineage["source_by_seed"].values())
        fresh = [evaluation_args(plan, root, plan["seeds"][index // 2], index % 2).seed
                 for index in eligible_indices(plan, "eval")]
        if not all(0 <= seed < 2**32 for seed in fresh) or reserved.intersection(fresh):
            raise ValueError("refinement seeds must be uint32 values unused by the source and continuation")
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "manifest.json", plan)
    summary = dict(manifest=str(root / "manifest.json"), fit_root=str(source))
    if "continuation" in plan:
        summary["eval_array"] = ",".join(map(str, eligible_indices(plan, "eval")))
    print_json(summary)


def run_task(stage, plan, root, index, *, retry=False):
    seeds = plan["seeds"]
    if not 0 <= index < len(seeds) * (2 if stage == "eval" else 1):
        raise ValueError(f"invalid {stage} array index {index}")
    seed, pair = (seeds[index], None) if stage == "train" else (seeds[index // 2], index % 2)
    if failed_prefix(plan, seed):
        raise ValueError(f"seed {seed} has a failed prefix and must not be scheduled")
    record_path = task_path(root, stage, index)
    record = dict(stage=stage, index=index, seed=seed, pair=pair, status="started", job_id=os.environ["SLURM_JOB_ID"],
                  array_job_id=os.environ.get("SLURM_ARRAY_JOB_ID"))
    if retry:
        previous = read_result(record_path)
        if (stage != "eval" or previous["status"] != "failed"
                or evaluation_args(plan, root, seed, pair).output.exists()):
            raise ValueError("retry requires a failed evaluation with no output directory")
        archived = record_path.with_name(f"{record_path.stem}.failed-{previous['job_id']}.json")
        write_json(archived, previous)
        record["prior_failure"] = str(archived)
        record_path.unlink()
    write_json(record_path, record)
    try:
        if stage == "train":
            args = training_args(plan, root, seed)
            _, qualification, estimate = vmc_train.prepare(args)
            if qualification != plan["qualification"] or estimate != plan["planned_training"]:
                raise ValueError("qualification or training estimate has changed since planning")
            if "continuation" in plan:
                lineage = plan["continuation"]
                source = lineage["source_by_seed"][str(seed)]
                for evidence in (lineage["source_manifest"], source["training_result"], source["training_task"]):
                    if hashlib.sha256(Path(evidence["path"]).read_bytes()).hexdigest() != evidence["sha256"]:
                        raise ValueError(f"continuation source file changed since planning: {evidence['path']}")
            if (getattr(args, "init_checkpoint", None)
                    and hashlib.sha256(args.init_checkpoint.read_bytes()).hexdigest() != initial_digest(plan, seed)):
                raise ValueError("initial checkpoint changed since planning")
            vmc_train.run(args)
            if "continuation" in plan:
                verify_fit(plan, root, seed, read_result(args.output / "result.json"))
            record["status"] = "completed"
        else:
            args = evaluation_args(plan, root, seed, pair)
            fit_root = Path(plan.get("fit_root", root))
            result = fit_dir(fit_root, seed) / "result.json"
            if "continuation" in plan and task_record(fit_root, "train", index // 2)["status"] != "completed":
                record.update(status="skipped", reason="continuation training has no verified completion")
            elif result.is_file():
                vmc_evaluate.run(args)
                record["status"] = "completed"
            else:
                record.update(status="skipped", reason="training result is absent")
    except Exception as error:
        record.update(status="failed", reason=f"{type(error).__name__}: {error}")
        raise
    finally:
        temporary = record_path.with_suffix(".tmp")
        write_json(temporary, record, mode="w")
        temporary.replace(record_path)


def run_fit_eval(plan, root, index):
    if not 0 <= index < len(plan["seeds"]):
        raise ValueError(f"invalid fit-eval array index {index}")
    if failed_prefix(plan, plan["seeds"][index]):
        raise ValueError(f"fit-eval index {index} has a failed prefix and must not be scheduled")
    failures = []
    for stage, task in (("train", index), ("eval", 2 * index), ("eval", 2 * index + 1)):
        # SciPy's evaluator must initialize its C++ runtime before Torch.
        command = (sys.executable, "-B", str(Path(__file__).resolve()), stage, str(root), "--index", str(task))
        if subprocess.run(command, check=False).returncode:
            failures.append(f"{stage}-{task}")
    if failures:
        raise RuntimeError(f"fit-eval failed in {', '.join(failures)}; see the per-stage task records")


def task_record(root, stage, index):
    path = task_path(root, stage, index)
    try:
        record = read_result(path)
        if not isinstance(record, dict) or "status" not in record:
            raise ValueError("missing task status")
        return record
    except FileNotFoundError:
        return {"status": "missing", "path": str(path)}
    except (OSError, ValueError) as error:
        return {"status": "invalid", "path": str(path), "reason": str(error)}


def summarize_seed(plan, root, index, seed):
    prefix = failed_prefix(plan, seed)
    if prefix:
        row = dict(seed=seed, evaluations=[], continuation_source=prefix, failure_stage="prefix")
        try:
            manifest = plan["continuation"]["source_manifest"]
            _, current_manifest = pinned_json(Path(manifest["path"]))
            task, current_task = pinned_json(Path(prefix["training_task"]["path"]))
            if (current_manifest != manifest or current_task != prefix["training_task"]
                    or task["status"] != "failed" or task["seed"] != seed or task["index"] != index):
                raise ValueError(f"failed-prefix provenance changed since planning for seed {seed}")
            return dict(row, status="training_failed", reason=task.get("reason"), prefix_training_task=task)
        except (OSError, ValueError) as error:
            return dict(row, status="invalid_artifact", reason=str(error))
    fit_root = Path(plan.get("fit_root", root))
    training_path = fit_dir(fit_root, seed) / "result.json"
    row = dict(seed=seed, training_result=str(training_path), training_task=task_record(fit_root, "train", index),
               evaluations=[])
    if "continuation" in plan:
        row["continuation_source"] = plan["continuation"]["source_by_seed"][str(seed)]
    for pair in range(2):
        args = evaluation_args(plan, root, seed, pair)
        row["evaluations"].append(dict(seed=args.seed, result=str(args.output / "result.json"),
                                       task=task_record(root, "eval", 2 * index + pair)))
    if not training_path.is_file():
        return dict(row, status="training_failed" if row["training_task"]["status"] == "failed" else "training_incomplete")
    if "continuation" in plan and row["training_task"]["status"] != "completed":
        status = "training_failed" if row["training_task"]["status"] == "failed" else "training_incomplete"
        return dict(row, status=status)
    try:
        fit = read_result(training_path)
        args = training_args(plan, root, seed)
        verify_fit(plan, root, seed, fit)
        sampler_seed = args.sampler_seed
        row.update(training_counts=fit["counts"], training_timing=fit["timing"], training_config=fit["config"])
        results = []
        for pair, evaluation in enumerate(row["evaluations"]):
            args = evaluation_args(plan, root, seed, pair)
            if not Path(evaluation["result"]).is_file():
                continue
            result = read_result(Path(evaluation["result"]))
            header, config = result["checkpoint"], result["config"]
            digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
            if (header["sha256"], header["training_seed"], header["training_sampler_seed"], header["step"],
                    header["arch"], header["width"]) != (
                    digest, seed, sampler_seed, plan["training"]["steps"], plan["model"], plan["width"]):
                raise ValueError(f"evaluation seed {args.seed} checkpoint provenance differs")
            expected = vars(args).copy()
            expected.update(output=str(args.output), checkpoint=str(args.checkpoint), block_sizes=sorted(args.block_sizes))
            expected.pop("dry_run")
            if args.retain_every == 1:
                expected.pop("retain_every")
            if config != expected or result["u_phys_over_t"] != PHASES[plan["phase"]]:
                raise ValueError(f"evaluation seed {args.seed} config differs from the manifest")
            evaluation.update(checkpoint_sha256=digest, config=config, runtime=result["runtime"],
                              sampling=result["sampling"],
                              observables={
                                  name: dict(mean=stats["mean"], interval=stats["interval"], ess=stats["ess"],
                                             second_half_minus_first=mean(stats["second_half_chain_means"])
                                             - mean(stats["first_half_chain_means"]))
                                  for name, stats in result["observables"].items()
                              })
            results.append(result)
        if len(results) != 2:
            failed = any(evaluation["task"]["status"] == "failed" for evaluation in row["evaluations"])
            return dict(row, status="evaluation_failed" if failed else "evaluation_incomplete")
        reference = plan["reference"]
        target = compare(results, {reference["key"]: reference.get("scoring", reference["data"])})
        return dict(row, status=target["status"], target=target)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        return dict(row, status="invalid_artifact", reason=str(error))


def report(plan, root):
    rows = [summarize_seed(plan, root, index, seed) for index, seed in enumerate(plan["seeds"])]
    counts = {status: sum(row["status"] == status for row in rows) for status in sorted({row["status"] for row in rows})}
    diagnostic = len(rows) == 1
    if diagnostic:
        outcome = "diagnostic_" + rows[0]["status"]
    elif counts.get("pass", 0) >= 2:
        outcome = "pass"
    elif counts.get("miss", 0) >= 2:
        outcome = "miss"
    else:
        outcome = "unresolved"
    fields = ("model", "length", "phase", "requested_parameters", "width", "parameters", "forward_flops",
              "qualification", "planned_training")
    summary = dict(manifest=str(root / "manifest.json"), **{field: plan[field] for field in fields},
                   reference={key: value for key, value in plan["reference"].items() if key != "data"},
                   conditional_status=outcome, seed_status_counts=counts, seeds=rows)
    if "continuation" in plan:
        summary.update(continuation=plan["continuation"], exclude_from_cold_start_capacity=True)
    if plan["training"].get("allow_unqualified"):
        summary.update(qualification_override=True, exclude_from_cold_start_capacity=True)
    if plan["training"]["optimizer"] == "spring":
        summary["training_protocol"] = plan["training"]
    print_json(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    plan = commands.add_parser("plan", help="validate metadata and create a new output root")
    plan.add_argument("--archive", type=Path, required=True)
    plan.add_argument("--output", type=Path, required=True, help="new Lustre output root")
    plan.add_argument("--length", type=int, choices=vmc_train.LENGTHS, required=True)
    plan.add_argument("--phase", choices=PHASES, required=True)
    plan.add_argument("--model", choices=MODELS, required=True)
    plan.add_argument("--band", type=int, help="target parameter count; optional for GutzwillerJastrow")
    plan.add_argument("--diagnostic", action="store_true", help="use one seed without a cohort decision")
    plan.add_argument("--allow-unqualified", action="store_true", help="allow targeted diagnostics for the two new arms")
    plan.add_argument("--diagnostic-seed", type=int, metavar="SEED", help="training seed for --diagnostic (default: 707)")
    for option in ("reference", "screen-l8", "screen-l10", "python", "init-checkpoint"):
        plan.add_argument(f"--{option}", type=Path)
    plan.add_argument("--continue-from", type=Path, help="original completed three-seed adaptive root (Slurm only)")
    plan.add_argument("--continuation-sampler-seed-base", type=int, help="fresh sampler seed base before adding seed ID")
    plan.add_argument("--continuation-eval-seed-base", type=int, help="fresh paired frozen evaluation seed base")
    plan.add_argument("--optimizer", choices=("adam", "sr", "spring"), required=True)
    plan.add_argument("--spring-momentum", type=float)
    plan.add_argument("--spring-step-cap", type=float)
    plan.add_argument("--lr", type=float, required=True)
    plan.add_argument("--lr-final", type=float, help="optional final step size for direct SR")
    plan.add_argument("--lr-decay-after", type=int, help="last update at the initial direct-SR step size")
    plan.add_argument("--steps", type=int, required=True)
    for option in ("sr-lambda", "sr-lambda-final", "nonlocal-transfer-fraction"):
        plan.add_argument(f"--{option}", type=float)
    plan.add_argument("--sr-lambda-decay-after", type=int)
    plan.add_argument("--coupling-ramp", nargs="+", help="intermediate U:updates before the target coupling")
    plan.add_argument("--ramp-burn-in", type=int)
    for option, default in (
        ("walkers", 256), ("sample-steps", 8), ("burn-in", 32), ("initial-burn-in", 0), ("checkpoint-every", 256),
        ("sr-jacobian-chunk", 32), ("sr-workspace-mib", 4096), ("eval-chains", 128),
        ("eval-steps", 4096), ("eval-burn-in", 2048), ("retain-every", 8),
    ):
        plan.add_argument(f"--{option}", type=int, default=default)
    plan.add_argument("--block-sizes", type=int, nargs="+", default=[32, 64, 128])
    plan.add_argument("--eval-device", choices=("cpu", "cuda"))
    plan.add_argument("--eval-nonlocal-fraction", type=float)
    runtime_options(plan)
    for stage in ("train", "eval", "fit-eval", "report"):
        subparser = commands.add_parser(stage)
        subparser.add_argument("root", type=Path)
        if stage != "report":
            subparser.add_argument("--index", type=int)
        if stage == "eval":
            subparser.add_argument("--retry", action="store_true")
    refine = commands.add_parser("refine", help="plan new frozen evaluations of existing checkpoints")
    refine.add_argument("source", type=Path)
    refine.add_argument("output", type=Path)
    refine.add_argument("--steps", type=int, required=True)
    refine.add_argument("--burn-in", type=int, required=True)
    refine.add_argument("--seed-base", type=int, default=350_000)
    refine.add_argument("--eval-device", choices=("cpu", "cuda"))
    refine.add_argument("--eval-nonlocal-fraction", type=float)
    args = parser.parse_args()
    try:
        if args.stage == "plan":
            plan_run(args)
            return
        allocation = require_compute_node()
        if args.stage == "refine":
            refine_evaluations(args)
            return
        root = args.root.resolve()
        manifest = read_result(root / "manifest.json")
        if manifest["schema_version"] != 1 or root != Path(manifest["root"]):
            raise ValueError("unexpected manifest version or output root")
        if args.stage == "report":
            report(manifest, root)
        else:
            if manifest["training"]["threads"] > allocation:
                raise ValueError("manifest thread count exceeds this allocation")
            if "fit_root" in manifest and args.stage != "eval":
                raise ValueError("a refinement manifest supports only eval and report")
            task = args.index if args.index is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
            if args.stage == "fit-eval":
                run_fit_eval(manifest, root, task)
            else:
                run_task(args.stage, manifest, root, task, retry=getattr(args, "retry", False))
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
