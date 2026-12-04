#!/usr/bin/env python3
"""Enumerate half-ring G1 contributions touching D<=1 for the frozen L32 Mott NQS."""

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tomllib
from time import perf_counter

sys.dont_write_bytecode = True

from mott_unit_pair_contribution import evidence, identity, read, verify

CASES = ("l32-d4", "l32-d5")
L, NMAX = 32, 6
SECTORS = ("0<->1", "1<->1", "1<->2")


def sector_coefficients(model, chunk):
    """Sum each sector in units of P(unit). Inference is bounded by chunk."""
    import torch
    from vmc_eval_fit import _log_amplitudes

    sites = torch.arange(L)
    holes = sites.repeat_interleave(L)
    doubles = sites.repeat(L)
    distinct = holes != doubles
    holes, doubles = holes[distinct], doubles[distinct]
    states = torch.ones((1 + len(holes), L), dtype=torch.long)
    pair_rows = torch.arange(1, len(states))
    states[pair_rows, holes] = 0
    states[pair_rows, doubles] = 2
    opposite = (sites + L // 2) % L
    term_lists = {name: [] for name in SECTORS}
    edge_counts = dict.fromkeys(SECTORS, 0)
    pair_edges = dict.fromkeys(("0_to_1", "1_to_0"), 0)

    with torch.inference_mode():
        log_source = _log_amplitudes(model, states, NMAX, chunk).double()
        if not torch.isfinite(log_source).all().item():
            raise ValueError("nonfinite source log amplitude")
        log_ratios = log_source - log_source[0]
        mass_factor = float((2 * log_ratios).exp().sum())
        for start in range(0, len(states), chunk):
            source = states[start:start + chunk]
            row, donor = ((source > 0) & (source[:, opposite] < NMAX)).nonzero(as_tuple=True)
            receiver = opposite[donor]
            connected = source[row].clone()
            edges = torch.arange(len(row))
            coefficient = (connected[edges, donor] * (connected[edges, receiver] + 1)).double().sqrt() / L
            connected[edges, donor] -= 1
            connected[edges, receiver] += 1
            d_source = (row + start != 0).long()
            d_dest = (connected - 1).clamp_min(0).sum(dim=1)
            if not ((d_dest <= 2).all() and (d_dest[d_source == 0] == 1).all()):
                raise ValueError("unexpected hop sector")
            log_dest = _log_amplitudes(model, connected, NMAX, chunk).double()
            terms = coefficient * (log_ratios[row + start] + (log_dest - log_source[0])).exp()
            # Within D<=1 the reverse hop also appears in the enumeration.
            # For D=2 only the low-sector source appears, so count the reverse here.
            masks = ((d_source == 0) | (d_dest == 0),
                     (d_source == 1) & (d_dest == 1), d_dest == 2)
            if not torch.isfinite(log_dest).all().item() or not torch.isfinite(terms).all().item():
                raise ValueError("nonfinite connected log amplitude or contribution")
            if sum(int(mask.sum()) for mask in masks) != len(row):
                raise ValueError("unclassified or overlapping hop sectors")
            pair_edges["0_to_1"] += int((d_source == 0).sum())
            pair_edges["1_to_0"] += int((d_dest == 0).sum())
            for name, mask, multiplicity in zip(SECTORS, masks, (1, 1, 2), strict=True):
                edge_counts[name] += int(mask.sum())
                term_lists[name].append(float(terms[mask].sum()) * multiplicity)
    non_opposite = L * (L - 2)
    expected_counts = dict(zip(SECTORS, (2 * L, 2 * non_opposite, L * (L - 2) + non_opposite * (L - 3))))
    if (edge_counts != expected_counts or pair_edges != {"0_to_1": L, "1_to_0": L}
            or not math.isfinite(mass_factor) or mass_factor < 1):
        raise ValueError("unexpected transition counts or sector mass factor")
    return ({name: math.fsum(values) for name, values in term_lists.items()}, mass_factor,
            dict(states={"D0": 1, "D1": len(states) - 1}, enumerated_directed_edges=edge_counts,
                 unit_pair_edges=pair_edges, destination_d2_reverse_multiplier=2))


def scale(factor, p_unit):
    interval = p_unit["interval"]
    return dict(per_p_unit=factor, mean=factor * p_unit["mean"],
                sem=factor * p_unit["sem"] if interval else None,
                interval_97_5=[factor * bound for bound in interval] if interval else None)


def audit(args):
    started = perf_counter()
    archive = args.archive.resolve()
    path = archive / "capacity-20261202" / f"mott-unit-pair-{args.case}-20261204.json"
    unit = read(path)
    repo, frozen, mps, log_ratio, pins = evidence(archive, args.case, Path(__file__).resolve().parents[2])
    sys.path.insert(0, str(repo / "ScalingStudy/1D"))
    from ed_fidelity import require_compute_node

    if not 0 < args.threads <= require_compute_node() or args.chunk < 1:
        raise ValueError("use allocated threads and a positive inference chunk")
    config, header = frozen[0]["config"], frozen[0]["checkpoint"]
    model_source = identity(repo / "ScalingStudy/1D/ed_fit.py")
    if (unit["case"] != args.case or (unit["length"], unit["separation"]) != (L, L // 2)
            or unit["checkpoint"] != dict(path=config["checkpoint"], **header)
            or unit["evidence"] != pins or unit["model_source"] != model_source
            or unit["mps"]["export"] != mps["export"] or unit["archived_log_ratio"] != log_ratio
            or unit["sampling"]["frozen_config"] != config):
        raise ValueError("unit-pair report does not match the selected frozen evidence")
    p_unit = unit["p_unit"]
    if not 0 < p_unit["mean"] <= 1 or p_unit["interval"] is None:
        raise ValueError("unit probability is invalid or unresolved")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(args.threads)

    from vmc_eval_fit import configure_runtime, load_frozen_model

    model, loaded = load_frozen_model(config, configure_runtime(dict(device="cpu", threads=args.threads, seed=0)))
    dilation = int(args.case[-1])
    if (header != loaded or model.group_conv_d4.dilation != (dilation,)
            or model.group_conv_d4.padding != (dilation,) or sum(p.numel() for p in model.parameters()) != 14723):
        raise ValueError("loaded model or dilation differs")
    coefficients, mass_factor, counts = sector_coefficients(model, args.chunk)
    sectors = {name: scale(factor, p_unit) for name, factor in coefficients.items()}
    total = scale(math.fsum(coefficients.values()), p_unit)
    expected_pair = unit["pair_g1"]["mean"]
    calculated_pair = sectors["0<->1"]["mean"]
    if not math.isclose(calculated_pair, expected_pair, rel_tol=5e-5, abs_tol=1e-11):
        raise ValueError(f"isolated-pair check failed: {calculated_pair} != {expected_pair}")
    mass = scale(mass_factor, p_unit)
    mass.update(implied_max_p_unit=1 / mass_factor, point_physical=0 <= mass["mean"] <= 1,
                interval_within_physical_range=0 <= mass["interval_97_5"][0] <= mass["interval_97_5"][1] <= 1)
    full_rows = []
    dmrg = unit["mps"]["full_g1"]
    if tomllib.loads(verify(mps["export"]).read_text())["g1"][L // 2 - 1] != dmrg:
        raise ValueError("DMRG total differs from the unit-pair report")
    saved = {item["seed"]: item["full_g1"] for item in unit["archived_full_and_remaining_g1"]}
    for row in frozen:
        seed = row["config"]["seed"]
        stats = row["observables"]["g1_r16"]
        archived = saved[seed]
        if archived["mean"] != stats["mean"] or archived["sem"] != stats["sem"]:
            raise ValueError("archived full G1 differs from the unit-pair report")
        full_interval, low_interval = archived["interval_97_5"], total["interval_97_5"]
        remainder = dict(mean=archived["mean"] - total["mean"],
                         sem_independent=math.hypot(archived["sem"], total["sem"]),
                         interval_95_conservative=[full_interval[0] - low_interval[1],
                                                   full_interval[1] - low_interval[0]] if full_interval else None)
        full_rows.append(dict(seed=seed, full_g1=archived, full_minus_dmrg=archived["mean"] - dmrg,
                              remaining_g1_after_low_defect=remainder))
    return dict(schema_version=1, diagnostic="mott_low_defect_g1_sum", exclude_from_cold_start_capacity=True,
                case=args.case, length=L, separation=L // 2, nmax=NMAX, u_phys_over_t=8, checkpoint=unit["checkpoint"],
                model_source=model_source, evidence=pins, unit_pair_report=identity(path), code=identity(__file__),
                counts=counts, p_unit=dict(mean=p_unit["mean"], sem=p_unit["sem"], interval_97_5=p_unit["interval"]),
                p_d_le_1=mass, sectors=sectors, total_touching_d_le_1=total,
                isolated_pair_check=dict(archived=expected_pair, calculated=calculated_pair,
                                         signed_difference=calculated_pair - expected_pair, rel_tol=5e-5),
                archived_full_and_remaining_g1=full_rows, dmrg=dict(full_g1=dmrg, export=mps["export"]),
                interpretation="The finite enumeration is exact for the scoped transitions up to inference precision; "
                               "absolute values share the measured P(unit) and its uncertainty. The remaining NQS term "
                               "contains transitions with both ends D>=2. Intervals condition on stationary sampling "
                               "and subtract separate 97.5% intervals per independent frozen estimate. The DMRG total "
                               "comes from a finite-bond MPS and gives no DMRG sector decomposition or truncation bound.",
                runtime=dict(threads=args.threads, inference_chunk=args.chunk, job_id=os.environ["SLURM_JOB_ID"],
                             elapsed_seconds=perf_counter() - started))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=CASES)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--chunk", type=int, default=128)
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
