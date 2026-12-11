#!/usr/bin/env python3
"""Summarize measured 1D VMC capacity points and conditional brackets on Slurm."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True

from dmrg_report import deep_mott_scoring_reference
from ed_fidelity import print_json, require_compute_node
from ed_protocol import CONFIRM_SEEDS, PHASES, SCREEN_MODELS, model_cost
from vmc_targets import compare, read_result


DECISIONS = ("pass", "miss", "unresolved")
FAILURES = ("training_failed", "evaluation_failed", "invalid_artifact")
PROTOCOL_FIELDS = ("optimizer", "steps", "lr", "sr_lambda", "sr_lambda_final", "sr_lambda_decay_after", "walkers",
                   "sample_steps", "burn_in", "initial_burn_in", "nonlocal_transfer_fraction", "init_checkpoint",
                   "init_checkpoint_sha256", "coupling_ramp", "ramp_burn_in", "device",
                   "spring_momentum", "spring_step_cap")
STYLES = {
    "pass": ("o", "#0072B2"), "miss": ("x", "#D55E00"), "unresolved": ("^", "#7A5195"),
    "diagnostic": ("D", "#73777A"), "incomplete": ("s", "#31343B"),
}


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def optional_result(path):
    if path:
        try:
            value = read_result(Path(path))
            return value if isinstance(value, dict) else {}
        except (OSError, json.JSONDecodeError):
            pass
    return {}


def evaluation_protocols(row, manifest, training_result):
    """Recover recorded settings first, including from older result sidecars."""
    records = []
    items = row.get("evaluations", [{"seed": int(seed)} for seed in row.get("diagnostics", {})])
    for item in items:
        result_path = item.get("result")
        result = optional_result(result_path) if item.get("observables") and not item.get("config") else {}
        checkpoint = result.get("checkpoint") or {}
        if (result and (result.get("config", {}).get("seed") != item["seed"]
                        or (item.get("checkpoint_sha256") and item["checkpoint_sha256"] != checkpoint.get("sha256")))):
            result, checkpoint = {}, {}
        config = item.get("config") or result.get("config")
        protocol_source = "recorded_evaluation" if config else None
        if not config and manifest.get("evaluation"):
            config = dict(manifest["evaluation"])
            for key in ("length", "phase", "distances"):
                if key in manifest:
                    config[key] = manifest[key]
            protocol_source = "adaptive_manifest"
        checkpoint_path = (config or {}).get("checkpoint")
        steps = (row.get("training_config") or manifest.get("training", {})).get("steps")
        if not checkpoint_path and training_result and type(steps) is int:
            checkpoint_path = str(Path(training_result).with_name(f"vmc-{steps:06d}.pt"))
        records.append(dict(seed=item["seed"], result=result_path, task=item.get("task"),
                            checkpoint=checkpoint_path,
                            checkpoint_sha256=item.get("checkpoint_sha256") or checkpoint.get("sha256")
                            or row.get("checkpoint_sha256"), protocol=config, protocol_source=protocol_source))
    return records


def seed_evidence(row, model, phase, length, width, path, manifest):
    target = row.get("target", {})
    status = row.get("status", target.get("status", "incomplete"))
    config = row.get("training_config")
    expected = dict(arch=model, width=width, length=length, phase=phase, seed=row["seed"])
    if config is not None and any(config.get(key) != value for key, value in expected.items()):
        raise ValueError(f"seed {row['seed']} has a mismatched training config")
    evaluations = target.get("independent_evaluations", {})
    stats_by_eval = row.get("diagnostics", {str(item["seed"]): item.get("observables", {})
                                            for item in row.get("evaluations", [])})
    reference_unresolved = status == "reference_unresolved" and sum(bool(stats) for stats in stats_by_eval.values()) == 2
    training_result = row.get("training_result")
    if training_result is None and config and config.get("output"):
        training_result = str(Path(config["output"]) / "result.json")
    evidence = dict(seed=row["seed"], status=status, training_config=config, source_report=str(path),
                    training_result=training_result, evaluations=evaluation_protocols(row, manifest, training_result),
                    reason=row.get("reason") or row.get("missing_artifact") or row.get("training_task", {}).get("reason"),
                    reference_key=target.get("key"), reference_cap=target.get("reference_cap"),
                    reference_sha256=manifest.get("reference", {}).get("sha256"),
                    training_task=row.get("training_task"))
    if (not config or target.get("status") != status
            or not (reference_unresolved or (status in DECISIONS and len(evaluations) == 2))
            or row.get("training_task", {}).get("status", "completed") != "completed"
            or any(item.get("task", {}).get("status", "completed") != "completed"
                   for item in row.get("evaluations", []))):
        return dict(evidence, complete=False, diagnostics={}, flags=[])

    diagnostics, flags, reference_targets = {}, [], {}
    scoring = manifest.get("reference", {}).get("scoring")
    distances = scoring["g1_margins"] if scoring else (length // 4, length // 2)
    required = {"energy_per_site", *(f"g1_r{r}" for r in distances)}
    for evaluation_seed, scores in evaluations.items():
        diagnostics[evaluation_seed] = {}
        for name in sorted(required | scores.keys()):
            score = scores.get(name, {})
            stats = stats_by_eval.get(evaluation_seed, {}).get(name, {})
            ess = stats.get("ess", score.get("ess"))
            shift = stats.get("second_half_minus_first")
            tolerance = score.get("conservative_tolerance")
            if finite(score.get("reference")) and finite(score.get("reference_margin")):
                reference = [score["reference"], score["reference_margin"]]
                if reference_targets.setdefault(name, reference) != reference:
                    raise ValueError(f"{path}: seed {row['seed']} has inconsistent paired reference values")
            diagnostics[evaluation_seed][name] = {
                "target_status": score.get("status"), "ess": ess if finite(ess) else None,
                "split_half_shift": shift if finite(shift) else None,
                "tolerance": tolerance if finite(tolerance) else None,
                "blocking_sem": [block["sem"] for block in stats.get("blocking", []) if finite(block.get("sem"))],
            }
            label = f"{evaluation_seed}/{name}"
            if not finite(ess) or ess <= 0 or not finite(shift) or not finite(tolerance) or tolerance <= 0:
                flags.append(f"{label}: missing or undefined ESS, split-half shift, or tolerance")
            elif abs(shift) > tolerance:
                flags.append(f"{label}: split-half shift exceeds the observable tolerance")
    return dict(evidence, complete=True, diagnostics=diagnostics, flags=flags, reference_targets=reference_targets)


def point(path, kind, model, phase, length, width, parameters, source):
    if (model not in SCREEN_MODELS or phase not in PHASES
            or any(type(value) is not int or value <= 0 for value in (length, width, parameters))):
        raise ValueError(f"{path}: invalid model, phase, length, width or parameter count")
    manifest_path = source.get("manifest")
    manifest = optional_result(manifest_path)
    if source.get("reference"):
        manifest = dict(manifest, reference=source["reference"])
    seeds = [seed_evidence(row, model, phase, length, width, path, manifest) for row in source["seeds"]]
    if len({seed["seed"] for seed in seeds}) != len(seeds):
        raise ValueError(f"{path}: duplicate training seed")
    scoring = manifest.get("reference", {}).get("scoring")
    criterion = {"g1_distances": sorted(map(int, scoring["g1_margins"]))} if scoring else {}
    return dict(report=str(path), kind=kind, model=model, phase=phase, length=length, width=width,
                requested_parameters=source.get("requested_parameters"), parameters=parameters, seeds=seeds,
                reported_status=source["conditional_status"], reported_seed_status_counts=source.get("seed_status_counts"),
                manifest=manifest_path, reference=source.get("reference"),
                planned_training=source.get("training_protocol") or manifest.get("training"), **criterion)


def reconcile_seed(versions):
    configs = [seed["training_config"] for seed in versions if seed["training_config"]]
    if configs and any(config != configs[0] for config in configs):
        raise ValueError(f"seed {versions[-1]['seed']} has conflicting reused training configs")
    digests = {item["checkpoint_sha256"] for seed in versions for item in seed["evaluations"]
               if item["checkpoint_sha256"]}
    if len(digests) > 1:
        raise ValueError(f"seed {versions[-1]['seed']} has conflicting reused checkpoint digests")
    for index in range(len(versions) - 1, -1, -1):
        seed = versions[index]
        if seed["complete"]:
            # Retain the last complete pair, but a subsequent recorded failure
            # must remain visible and must not be masked by its earlier vote.
            failure = next((item for item in reversed(versions[index + 1:]) if item["status"] in FAILURES), None)
            if failure:
                return dict(seed, superseding_failure={"report": failure["source_report"], "status": failure["status"]},
                            flags=[*seed["flags"], "a later report records a failed or invalid fit/evaluation"])
            return seed
    return next((seed for seed in reversed(versions) if seed["status"] in FAILURES), versions[-1])


def reconcile_cohorts(points):
    cohorts = {}
    for index, entry in enumerate(points):
        paths = [(seed["seed"], seed["training_result"]) for seed in entry["seeds"]]
        key = (tuple(sorted(paths)), tuple(entry.get("g1_distances", ()))) if paths and all(
            path for _, path in paths) else index
        cohorts.setdefault(key, []).append(entry)
    return [reconcile_cohort(versions) for versions in cohorts.values()]


def reconcile_cohort(versions):
    first = versions[0]
    dimensions = ("model", "phase", "length", "width", "parameters")
    if any(any(version[key] != first[key] for key in dimensions) for version in versions[1:]):
        raise ValueError(f"{first['report']}: reused training paths have conflicting model metadata")
    by_seed = defaultdict(list)
    for version in versions:
        for seed in version["seeds"]:
            by_seed[seed["seed"]].append(seed)
    seeds = [reconcile_seed(rows) for rows in by_seed.values()]
    seed_counts = Counter(seed["status"] for seed in seeds)
    diagnostic = any(str(version["reported_status"]).startswith("diagnostic_") for version in versions) or len(seeds) == 1
    cohort = len(seeds) == 3 and {seed["seed"] for seed in seeds} == set(CONFIRM_SEEDS)
    complete = cohort and all(seed["complete"] for seed in seeds)
    expected_key = f"L{first['length']}-U{PHASES[first['phase']]:g}-n6"
    evaluated = [seed for seed in seeds if seed["complete"]]
    reference_hashes = {seed["reference_sha256"] for seed in evaluated if seed["reference_sha256"]}
    targets = [seed["reference_targets"] for seed in evaluated if seed["reference_targets"]]
    consistent_targets = all(target == targets[0] for target in targets[1:])
    matched_reference = (bool(evaluated) and all(seed["reference_key"] == expected_key for seed in evaluated)
                         and len({seed["reference_cap"] for seed in evaluated}) == 1
                         and all(seed["reference_cap"] is not None for seed in evaluated)
                         and consistent_targets and (len(targets) == len(evaluated) or len(reference_hashes) <= 1))
    votes = Counter(seed["status"] for seed in evaluated if not seed["flags"])
    if diagnostic:
        outcome = "diagnostic"
    elif cohort and matched_reference and votes["pass"] >= 2:
        outcome = "pass"
    elif cohort and matched_reference and votes["miss"] >= 2:
        outcome = "miss"
    elif not complete:
        outcome = "incomplete"
    else:
        outcome = "unresolved"
    config = next((seed["training_config"] for seed in seeds if seed["training_config"]),
                  next((version["planned_training"] for version in reversed(versions)
                        if version["planned_training"]), {}))
    protocol = {key: config[key] for key in PROTOCOL_FIELDS if config.get(key) is not None}
    criterion = {"g1_distances": first["g1_distances"]} if "g1_distances" in first else {}
    return dict(**{key: first[key] for key in (*dimensions, "report", "kind", "requested_parameters")}, **criterion,
                report_versions=versions, reported_status=versions[-1]["reported_status"], status=outcome, conditional=True,
                complete_cohort=complete, matched_reference=matched_reference, seed_status_counts=dict(seed_counts),
                reference_cap=evaluated[0]["reference_cap"] if matched_reference else None,
                reference_sha256=sorted(reference_hashes), reference_targets=targets[0] if targets else {},
                unflagged_votes={name: votes[name] for name in ("pass", "miss")}, training_protocol=protocol, seeds=seeds)


def read_points(reports, campaign, input_issues):
    for path in reports:
        try:
            data = read_result(path)
        except (OSError, json.JSONDecodeError) as error:
            input_issues.append({"report": str(path), "reason": str(error)})
            continue
        if data.get("continuation", {}).get("kind") == "same_phase_weight_only":
            input_issues.append(dict(report=str(path), reason="use --continuation-report for two-stage results"))
            continue
        if data.get("exclude_from_cold_start_capacity") is True:
            input_issues.append(dict(report=str(path), reason="report is explicitly excluded from cold-start capacity"))
            continue
        yield point(path, "adaptive", data["model"], data["phase"], data["length"], data["width"],
                    data["parameters"], data)
    if campaign:
        for model, entry in read_result(campaign)["models"].items():
            for phase, group in entry.get("phases", {}).items():
                configs = {(row["training_config"]["length"], row["training_config"]["width"],
                            row["planned_cost"]["parameter_count"])
                           for row in group["seeds"] if "training_config" in row}
                if len(configs) > 1:
                    raise ValueError(f"{campaign}: inconsistent sizes for {model}/{phase}")
                if configs:
                    length, width, parameters = configs.pop()
                else:
                    length, width = 16, entry["width"]  # This historical campaign was run at L=16.
                    parameters = model_cost(model, length, 6, width)[0]
                yield point(campaign, "campaign", model, phase, length, width, parameters, group)


def summarize(points):
    groups = defaultdict(list)
    for entry in points:
        groups[entry["model"], entry["phase"], entry["length"], tuple(entry.get("g1_distances", ()))].append(entry)
    rows = []
    for (model, phase, length, distances), entries in sorted(groups.items()):
        entries.sort(key=lambda entry: (entry["parameters"], entry["report"]))
        passing = [entry for entry in entries if entry["status"] == "pass"]
        missing = [entry for entry in entries if entry["status"] == "miss"]
        misses = [entry["parameters"] for entry in missing]
        upper = min((entry["parameters"] for entry in passing), default=None)
        upper_points = [entry for entry in passing if entry["parameters"] == upper]
        pairs = [(miss, passed) for miss in missing for passed in upper_points
                 if miss["parameters"] < upper and compatible_endpoints(miss, passed)]
        lower = max((miss["parameters"] for miss, _ in pairs), default=None)
        miss_endpoint = lower if upper is not None else max(misses, default=None)
        lower_points = [entry for entry in missing if entry["parameters"] == miss_endpoint]
        if lower is not None:
            upper_points = [entry for entry in upper_points if any(compatible_endpoints(miss, entry) for miss in lower_points)]
            lower_points = [entry for entry in lower_points if any(compatible_endpoints(entry, passed) for passed in upper_points)]
        criterion = {"g1_distances": list(distances)} if distances else {}
        rows.append(dict(
            model=model, phase=phase, length=length, smallest_tested_pass=upper, largest_tested_miss_below_pass=lower,
            largest_tested_miss=max(misses, default=None),
            misses_at_or_above_pass=sorted({value for value in misses if upper is not None and value >= upper}),
            bracket_status="bracketed" if lower is not None else "pass_only" if upper is not None else
            "miss_only" if misses else "unresolved",
            endpoints={"pass": [endpoint(entry) for entry in upper_points],
                       "miss": [endpoint(entry) for entry in lower_points]},
            points=entries, **criterion,
        ))
    return rows


def compatible_endpoints(left, right):
    if left["training_protocol"] != right["training_protocol"] or left["reference_cap"] != right["reference_cap"]:
        return False
    if left["reference_targets"] and right["reference_targets"]:
        return left["reference_targets"] == right["reference_targets"]
    return (not left["reference_sha256"] or not right["reference_sha256"]
            or bool(set(left["reference_sha256"]) & set(right["reference_sha256"])))


def endpoint(entry):
    return dict(parameters=entry["parameters"], report=entry["report"], reference_cap=entry["reference_cap"],
                reference_targets=entry["reference_targets"], training_protocol=entry["training_protocol"],
                votes=[dict(seed=seed["seed"], source_report=seed["source_report"], evaluations=seed["evaluations"])
                       for seed in entry["seeds"] if seed["complete"] and not seed["flags"]
                       and seed["status"] == entry["status"]])


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pinned(record, expected_path=None):
    path = Path(record["path"])
    if (not path.is_absolute() or (expected_path is not None and path != expected_path)
            or sha256(path) != record["sha256"]):
        raise ValueError(f"artifact path or SHA-256 differs: {path}")
    return path


def stage_protocol(config):
    return {key: config[key] for key in PROTOCOL_FIELDS
            if key not in ("init_checkpoint", "init_checkpoint_sha256") and config.get(key) is not None}


def continuation_fit(plan, fit_dir, seed, job, sampler, initialization=None):
    fit = read_result(fit_dir / "result.json")
    config = fit["config"]
    coupling = PHASES[plan["phase"]]
    expected = {key: value for key, value in plan["training"].items() if value is not None}
    expected.update(arch=plan["model"], width=plan["width"], length=plan["length"], phase=plan["phase"],
                    seed=seed, sampler_seed=sampler, nmax=6, particles=plan["length"], pbc=True, boundary="periodic",
                    u_phys_over_t=coupling, legacy_u_code=coupling / 2, mu=0.0, t=1.0, output=str(fit_dir))
    initial = (initialization["path"], initialization["sha256"]) if initialization else (None, None)
    steps = expected["steps"]
    filename = f"vmc-{steps:06d}.pt"
    terminal = (fit["checkpoints"] or [{}])[-1]
    if (any(config.get(key) != value for key, value in expected.items())
            or (config.get("init_checkpoint"), config.get("init_checkpoint_sha256")) != initial
            or config.get("coupling_ramp") or str(fit["runtime"]["job_id"]) != str(job)
            or fit["planned"] != plan["planned_training"] or fit["qualification"] != plan["qualification"]
            or fit["planned"]["parameter_count"] != plan["parameters"]
            or (terminal.get("step"), terminal.get("path")) != (steps, filename)):
        raise ValueError(f"training config, task, or terminal checkpoint differs: {fit_dir}")
    return fit, fit_dir / filename


def continuation_point(path):
    data = read_result(path)
    manifest_path = Path(data["manifest"])
    plan = read_result(manifest_path)
    lineage = data["continuation"]
    source_path = pinned(lineage["source_manifest"])
    source = read_result(source_path)
    root, prefix_root = Path(plan["root"]), source_path.parent
    fit_root = Path(plan.get("fit_root", root))
    dimensions = ("model", "phase", "length", "width", "parameters")
    model, phase, length, width, parameters = (data[key] for key in dimensions)
    seeds = source["seeds"]
    if (data.get("exclude_from_cold_start_capacity") is not True or lineage != plan["continuation"]
            or lineage["kind"] != "same_phase_weight_only"
            or lineage["optimizer_and_walkers"] != "fresh for each continuation seed"
            or manifest_path != root / "manifest.json" or Path(source["root"]) != prefix_root
            or source.get("schema_version") != 1 or plan.get("schema_version") != 1
            or "fit_root" in source or "continuation" in source
            or any(source[key] != data[key] or plan[key] != data[key] for key in dimensions)
            or len(seeds) != len(CONFIRM_SEEDS) or set(seeds) != set(CONFIRM_SEEDS)
            or plan["seeds"] != seeds or [row["seed"] for row in data["seeds"]] != seeds
            or any(stage["training"].get(key) for stage in (source, plan)
                   for key in ("init_checkpoint", "coupling_ramp"))
            or parameters != model_cost(model, length, 6, width)[0]):
        raise ValueError("not a matched cold-prefix, same-phase three-seed continuation")
    if fit_root != root:
        original = read_result(fit_root / "manifest.json")
        if (Path(original["root"]) != fit_root or "fit_root" in original
                or any(original[key] != plan[key] for key in (*dimensions, "continuation", "training", "seeds"))):
            raise ValueError("refinement points to a different continuation fit")
    prefix, suffix = source["training"]["steps"], plan["training"]["steps"]
    if (type(prefix) is not int or type(suffix) is not int or min(prefix, suffix) <= 0
            or (lineage["prefix_steps"], lineage["additional_steps"], lineage["total_updates"])
            != (prefix, suffix, prefix + suffix)):
        raise ValueError("continuation update budget differs from its manifests")
    reference = data["reference"]
    reference_key = f"L{length}-U{PHASES[phase]:g}-n6"
    reference_data = read_result(pinned(reference))
    if (reference_key != reference["key"] or reference_data[reference_key] != plan["reference"]["data"]
            or any(plan["reference"][key] != reference[key] for key in ("key", "path", "sha256"))):
        raise ValueError("continuation reference differs from its manifest")
    scoring = reference.get("scoring")
    if scoring != plan["reference"].get("scoring"):
        raise ValueError("continuation scoring reference differs from its manifest")
    if scoring is not None:
        if (phase != "mott" or scoring != deep_mott_scoring_reference(reference_data[reference_key])
                or sorted(map(int, scoring["g1_margins"])) != plan["distances"]):
            raise ValueError("continuation short-range scoring reference differs from the pinned DMRG card")
        reference_data = {reference_key: scoring}

    sources = lineage["source_by_seed"]
    failures = lineage.get("failed_source_by_seed", {})
    if (len(sources) < 2 or sources.keys() & failures.keys()
            or sources.keys() | failures.keys() != set(map(str, seeds))
            or any(len({entry["checkpoint"][field] for entry in sources.values()}) != len(sources)
                   for field in ("path", "sha256"))):
        raise ValueError("inconsistent per-seed source checkpoints or failed-prefix records")
    # Older cold manifests omit the evaluation seed base, which defaulted to 250000.
    prefix_streams = set(seeds) | {10_000 + seed for seed in seeds} | {
        source.get("evaluation_seed_base", 250_000) + pair * 10_000 + seed
        for seed in seeds for pair in range(2)
    }
    new_streams = [entry["continuation_sampler_seed"] for entry in sources.values()]
    evaluation_seeds = [plan["evaluation_seed_base"] + pair * 10_000 + seed
                        for seed in seeds if str(seed) in sources for pair in range(2)]
    original_eval_seeds = lineage["original_continuation_eval_seeds"]
    all_new = new_streams + evaluation_seeds + (original_eval_seeds if fit_root != root else [])
    if (prefix_streams != set(lineage["source_stream_seeds"])
            or (fit_root == root and evaluation_seeds != original_eval_seeds)
            or len(set(all_new)) != len(all_new) or prefix_streams.intersection(all_new)
            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in all_new)):
        raise ValueError("nonindependent or inconsistent continuation sampler/evaluation seeds")

    for index, row in enumerate(data["seeds"]):
        seed = row["seed"]
        key = str(seed)
        failed = key in failures
        evidence = failures[key] if failed else sources[key]
        prefix_fit = prefix_root / f"seed-{seed}" / "fit"
        suffix_fit = fit_root / f"seed-{seed}" / "fit"
        task = read_result(pinned(evidence["training_task"], prefix_root / f"train-{index}.json"))
        if (row["continuation_source"] != evidence
                or (task["stage"], task["index"], task["seed"], str(task["job_id"]), task["status"])
                != ("train", index, seed, evidence["source_job_id"], "failed" if failed else "completed")):
            raise ValueError(f"prefix task identity differs for seed {seed}")
        if failed:
            terminal = prefix_fit / "result.json"
            if (row["status"] != "training_failed" or row.get("failure_stage") != "prefix" or row["evaluations"]
                    or row.get("prefix_training_task") != task or evidence["expected_training_result"] != str(terminal)
                    or terminal.exists() or terminal.is_symlink()):
                raise ValueError(f"invalid failed-prefix evidence for seed {seed}")
            continue
        pinned(evidence["training_result"], prefix_fit / "result.json")
        if evidence["source_sampler_seed"] != 10_000 + seed:
            raise ValueError(f"prefix sampler seed differs for {seed}")
        _, terminal = continuation_fit(source, prefix_fit, seed, task["job_id"], evidence["source_sampler_seed"])
        pinned(evidence["checkpoint"], terminal)
        if row["training_result"] != str(suffix_fit / "result.json"):
            raise ValueError(f"suffix fit path differs for seed {seed}")
        if row["status"] not in (*DECISIONS, "reference_unresolved"):
            continue
        train_task = read_result(fit_root / f"train-{index}.json")
        if (train_task != row["training_task"]
                or (train_task["stage"], train_task["index"], train_task["seed"], train_task["status"])
                != ("train", index, seed, "completed")):
            raise ValueError(f"suffix task differs for seed {seed}")
        sampler = evidence["continuation_sampler_seed"]
        fit, terminal = continuation_fit(plan, suffix_fit, seed, train_task["job_id"], sampler, evidence["checkpoint"])
        if row["training_config"] != fit["config"] or len(row["evaluations"]) != 2:
            raise ValueError(f"suffix fit or evaluation pair differs for seed {seed}")
        terminal_hash = sha256(terminal)
        eval_results = []
        for pair, item in enumerate(row["evaluations"]):
            eval_seed = plan["evaluation_seed_base"] + pair * 10_000 + seed
            out = root / f"seed-{seed}" / f"eval-{eval_seed}"
            task_index = 2 * index + pair
            eval_task = read_result(root / f"eval-{task_index}.json")
            if (item["seed"] != eval_seed or item["result"] != str(out / "result.json") or item["task"] != eval_task
                    or (eval_task["stage"], eval_task["index"], eval_task["seed"], eval_task["pair"], eval_task["status"])
                    != ("eval", task_index, seed, pair, "completed")):
                raise ValueError(f"frozen task identity differs for seed {seed}")
            result = read_result(out / "result.json")
            header, config = result["checkpoint"], result["config"]
            expected = dict(plan["evaluation"], seed=eval_seed, phase=phase, length=length, nmax=6,
                            checkpoint=str(terminal), output=str(out), distances=plan["distances"],
                            number_blocks=plan["distances"])
            expected["block_sizes"] = sorted(expected["block_sizes"])
            if expected.get("retain_every") == 1:
                expected.pop("retain_every")
            if (config != expected or config != item["config"] or item["checkpoint_sha256"] != terminal_hash
                    or result["u_phys_over_t"] != PHASES[phase]
                    or str(result["runtime"]["job_id"]) != str(eval_task["job_id"])
                    or (header["sha256"], header["training_seed"], header["training_sampler_seed"],
                        header["step"], header["arch"], header["width"]) != (terminal_hash, seed, sampler, suffix, model, width)):
                raise ValueError(f"frozen result provenance differs for evaluation seed {eval_seed}")
            item["observables"] = {name: dict(ess=stats["ess"], second_half_minus_first=
                                              mean(stats["second_half_chain_means"]) - mean(stats["first_half_chain_means"]))
                                   for name, stats in result["observables"].items()}
            eval_results.append(result)
        target = compare(eval_results, reference_data)
        if row["target"] != target or row["status"] != target["status"]:
            raise ValueError(f"frozen gate result differs for seed {seed}")

    result = point(path, "same_phase_two_stage", model, phase, length, width, parameters, data)
    for seed in result["seeds"]:
        key = str(seed["seed"])
        seed["prefix_source"] = sources.get(key) or failures[key]
        if key in failures:
            seed["failure_stage"] = "prefix"
    execution = {name: dict(settings={key: stage["training"].get(key) for key in
                                     ("threads", "chunk_size", "sr_jacobian_chunk", "sr_workspace_mib")},
                            planned_solver=(stage["planned_training"].get("sr") or {}).get("solver"))
                 for name, stage in (("prefix", source), ("suffix", plan))}
    return dict(result, lineage=lineage, execution=execution,
                continuation_manifest=dict(path=str(manifest_path), sha256=sha256(manifest_path)),
                continuation_fit_root=str(fit_root), two_stage_protocol={"prefix": stage_protocol(source["training"]),
                                                                          "suffix": stage_protocol(plan["training"])},
                updates=dict(prefix=prefix, suffix=suffix, total=prefix + suffix))


def continuation_panel_recipe(protocol, length):
    """Match panels across lengths without changing raw endpoint protocols."""
    stages = ("prefix", "suffix")
    if all(type(protocol[stage].get("burn_in")) is int and protocol[stage]["burn_in"] == 2 * length
           for stage in stages):
        common = {stage: {key: value for key, value in protocol[stage].items() if key != "burn_in"}
                  for stage in stages}
        return dict(protocol=common, burn_in_schedule=dict(formula="2*L", proposals_per_site=2,
                                                            stages=list(stages),
                                                            unit="local proposals per walker per update"))
    return dict(protocol=protocol)


def summarize_continuations(reports, issues):
    by_fit, budgets = defaultdict(list), defaultdict(list)
    for path in reports:
        try:
            entry = continuation_point(path)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
            issues.append(dict(report=str(path), reason=str(error)))
            continue
        by_fit[entry["continuation_fit_root"], tuple(entry.get("g1_distances", ()))].append(entry)
    for versions in by_fit.values():
        first = versions[0]
        if any(version["lineage"] != first["lineage"] or version["two_stage_protocol"] != first["two_stage_protocol"]
               for version in versions[1:]):
            raise ValueError(f"{first['report']}: reused continuation fits disagree on provenance or recipe")
        eval_owners = defaultdict(set)
        for version in versions:
            for seed in version["seeds"]:
                for evaluation in seed["evaluations"]:
                    eval_owners[evaluation["seed"]].add(seed["seed"])
        if any(len(owners) != 1 for owners in eval_owners.values()):
            raise ValueError(f"{first['report']}: reused evaluation stream across training seeds")
        cohort = reconcile_cohort(versions)
        cohort.update(training_protocol=first["two_stage_protocol"], updates=first["updates"])
        panel = continuation_panel_recipe(first["two_stage_protocol"], first["length"])
        key = json.dumps(panel, sort_keys=True)
        budgets[key].append(cohort)
    return [dict(json.loads(key), updates=entries[0]["updates"], groups=summarize(entries))
            for key, entries in budgets.items()]


def plot(groups, output, title):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    models = sorted({row["model"] for row in groups})
    phases = sorted({(row["phase"], tuple(row.get("g1_distances", ()))) for row in groups},
                    key=lambda item: (list(PHASES).index(item[0]), item[1]))
    lengths = sorted({row["length"] for row in groups})
    spacing = min((right - left for left, right in zip(lengths, lengths[1:])), default=1)
    fig, axes = plt.subplots(len(models), len(phases), squeeze=False, sharex=True, sharey=True,
                            figsize=(max(5, 3.4 * len(phases)), 2.5 * len(models) + 1), layout="constrained")
    panels = {(model, phase): axes[i, j] for i, model in enumerate(models) for j, phase in enumerate(phases)}
    for (model, (phase, distances)), ax in panels.items():
        label = f" · G1({','.join(map(str, distances))})" if distances else ""
        ax.set_title(f"{model} · {phase.upper()}{label}", fontsize=10)
        ax.set_yscale("log")
        ax.set_xticks(lengths)
        ax.set_xlim(lengths[0] - 0.45 * spacing, lengths[-1] + 0.45 * spacing)
        ax.grid(axis="y", alpha=0.23)
    for group in groups:
        ax = panels[group["model"], (group["phase"], tuple(group.get("g1_distances", ())))]
        x = group["length"]
        lower, upper = group["largest_tested_miss_below_pass"], group["smallest_tested_pass"]
        if lower is not None:
            ax.vlines(x, lower, upper, color="#3C4044", lw=1, alpha=0.6)
        overlap = defaultdict(list)
        for entry in group["points"]:
            overlap[entry["parameters"]].append(entry)
        for parameters, entries in overlap.items():
            for i, entry in enumerate(entries):
                offset = 0 if len(entries) == 1 else 0.24 * spacing * (i / (len(entries) - 1) - 0.5)
                marker, color = STYLES[entry["status"]]
                ax.scatter(x + offset, parameters, marker=marker, color=color, s=29, zorder=3)
    handles = [Line2D([], [], marker=marker, color=color, linestyle="none", label=status.capitalize())
               for status, (marker, color) in STYLES.items()]
    handles.append(Line2D([], [], color="#3C4044", lw=1, label="Tested bracket"))
    fig.suptitle(title)
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    fig.supxlabel("Ring length L")
    fig.supylabel("Trainable parameters")
    output.savefig(fig)
    plt.close(fig)


def cold_start_groups(points):
    cold_start = [entry for entry in points if not entry["training_protocol"].get("init_checkpoint")]
    budgets = sorted({entry["training_protocol"]["steps"] for entry in cold_start
                      if entry["status"] in DECISIONS and "steps" in entry["training_protocol"]})
    return {steps: summarize([entry for entry in cold_start if entry["training_protocol"].get("steps") == steps])
            for steps in budgets}


def brackets_by_budget(groups_by_budget):
    return {steps: [{key: value for key, value in group.items() if key != "points"} for group in groups]
            for steps, groups in groups_by_budget.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="*", type=Path, help="explicit verified adaptive_vmc JSON reports")
    parser.add_argument("--continuation-report", action="append", default=[], type=Path,
                        help="verified same-phase continuation report; repeat in refinement order")
    parser.add_argument("--campaign", type=Path, help="optional convolution campaign anchor JSON")
    parser.add_argument("--output", type=Path, required=True, help="new absolute Lustre output directory")
    args = parser.parse_args()
    try:
        try:
            require_compute_node()
        except ValueError as error:
            raise ValueError("run the capacity summary on a Slurm compute node") from error
        output = args.output.resolve()
        if not args.output.is_absolute() or Path("/lustre") not in output.parents:
            raise ValueError("--output must be an absolute directory on Lustre")
        reports = [path.resolve() for path in args.reports]
        campaign = args.campaign.resolve() if args.campaign else None
        input_issues = []
        points = reconcile_cohorts(read_points(reports, campaign, input_issues))
        continuation_reports = [path.resolve() for path in args.continuation_report]
        continuation = summarize_continuations(continuation_reports, input_issues)
        if not (points or continuation):
            raise ValueError("no valid report points; " + "; ".join(issue["reason"] for issue in input_issues))
        standard_points = [entry for entry in points if entry["training_protocol"].get("optimizer") != "spring"]
        spring_points = [entry for entry in points if entry["training_protocol"].get("optimizer") == "spring"]
        groups, groups_by_budget = summarize(standard_points), cold_start_groups(standard_points)
        spring_groups, spring_by_budget = summarize(spring_points), cold_start_groups(spring_points)
        output.mkdir(parents=True, exist_ok=False)
        with TemporaryDirectory(dir=output) as cache:
            os.environ["MPLCONFIGDIR"] = cache
            import matplotlib
            matplotlib.use("Agg")
            from matplotlib.backends.backend_pdf import PdfPages

            with PdfPages(output / "capacity.pdf") as pdf:
                if groups:
                    plot(groups, pdf, "Conditional VMC capacity outcomes · all budgets")
                for steps, fixed_groups in groups_by_budget.items():
                    plot(fixed_groups, pdf, f"Cold-start VMC capacity outcomes · {steps} updates")
                if spring_groups:
                    plot(spring_groups, pdf, "Conditional SPRING capacity outcomes · all budgets")
                    for steps, fixed_groups in spring_by_budget.items():
                        plot(fixed_groups, pdf, f"Cold-start SPRING capacity outcomes · {steps} updates")
                for recipe in continuation:
                    budget, protocol = recipe["updates"], recipe["protocol"]
                    prefix, suffix = protocol["prefix"], protocol["suffix"]
                    if recipe.get("burn_in_schedule"):
                        burn_label = "burn-in 2L proposals per update per walker in both stages"
                    else:
                        burn_label = f"burn-in {prefix['burn_in']} + {suffix['burn_in']} proposals per update per walker"
                    plot(recipe["groups"], pdf, "Same-phase two-stage VMC capacity · "
                         f"{budget['prefix']} {prefix['optimizer'].upper()} prefix + "
                         f"{budget['suffix']} {suffix['optimizer'].upper()} suffix updates\n"
                         f"LR {prefix['lr']:g} + {suffix['lr']:g} · walkers {prefix['walkers']} + {suffix['walkers']} · "
                         f"{burn_label}")
        with (output / "summary.json").open("x") as stream:
            summary = {
                "schema_version": 1, "inputs": [str(path) for path in reports],
                "campaign": str(campaign) if campaign else None,
                "input_issues": input_issues,
                "decision_rule": "A pass or miss needs two unflagged matching votes among three attempted seeds. "
                                 "Each vote needs two frozen evaluations. Undefined diagnostics or split-half "
                                 "shifts larger than the observable tolerance flag that seed. Each seed uses its "
                                 "last complete pair in input order. Later recorded failures block older votes.",
                "interpretation": "All endpoints are conditional on stationary sampling and the tested training and "
                                  "evaluation settings. Each plotted bracket pairs runs with matching training "
                                  "settings except capacity. The plot contains no scaling fit.",
                "groups": groups,
                "brackets_by_cold_start_updates": brackets_by_budget(groups_by_budget),
            }
            if spring_groups:
                summary["spring"] = {"groups": spring_groups,
                                     "brackets_by_cold_start_updates": brackets_by_budget(spring_by_budget)}
            if continuation_reports:
                summary["same_phase_two_stage"] = dict(
                    inputs=[str(path) for path in continuation_reports], recipes=continuation,
                    interpretation="Matched optimizer and sampler recipes with stage-specific update budgets. "
                                   "Width-dependent solver selection and execution resource settings may differ. "
                                   "The weights transfer between stages with a fresh optimizer and walkers.")
            json.dump(summary, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print_json({"summary": str(output / "summary.json"), "plot": str(output / "capacity.pdf"),
                    "input_issues": input_issues})
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
