#!/usr/bin/env python3
"""Compare fixed-sector doublon–hole log-amplitude ratios of frozen NQS and DMRG MPS."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
import tomllib

sys.dont_write_bytecode = True

from ed_fidelity import require_compute_node

# Select one existing frozen evaluation per architecture/capacity for checkpoint identity.
FROZEN_RUNS = {
    16: (("dihedral-l16-mott-p15k-1024-cold-cohort", 101, "DihedralConv1D", 14723),
         ("dihedral-l16-mott-p60k-cont-4096", 707, "DihedralConv1D", 60551),
         ("fc-l16-mott-p240k-cold-anneal-v100", 707, "FCNet", 240237)),
    24: (("dihedral-l24-mott-p15k-cold-1024", 707, "DihedralConv1D", 14723),),
    32: (("dihedral-l32-mott-p15k-1024-cold", 707, "DihedralConv1D", 14723),),
}
AMPLITUDE_FLOOR = 1e-12
MAX_ORBIT_LOG_SPREAD = 0.05


def identity(path):
    with path.open("rb") as stream:
        return dict(path=str(path.resolve()), sha256=hashlib.file_digest(stream, "sha256").hexdigest())


def amplitude_status(real, imag):
    if not math.isfinite(real) or not math.isfinite(imag):
        return "nonfinite"
    if imag != 0:
        return "nonreal"
    if real < 0:
        return "negative"
    if real == 0:
        return "zero"
    if real <= AMPLITUDE_FLOOR:
        return "small_positive"
    return "resolved_positive"


def signed_record(real, imag):
    return dict(real=real if math.isfinite(real) else None, imag=imag if math.isfinite(imag) else None)


def reference_profile(path, length):
    data = tomllib.loads(path.read_text())
    if (data["length"], data["nmax"], data["u_phys_over_t"], data["boundary"], data["source"]) != (
            length, 6, 8.0, "periodic", "regenerated_cap256_mps"):
        raise ValueError(f"MPS probe has incorrect system metadata: {path}")
    reference = identity(Path(data["reference_path"]))
    if reference["sha256"] != data["reference_sha256"]:
        raise ValueError(f"archived reference changed: {reference['path']}")
    real, imag = data["anchor_real"], data["anchor_imag"]
    # An all-negative real MPS is equivalent up to one global sign.
    gauge = -1 if real < 0 else 1
    anchor_status = amplitude_status(gauge * real, gauge * imag)
    raw_rows = data.pop("pairs")
    if [row["r"] for row in raw_rows] != list(range(1, length // 2 + 1)):
        raise ValueError("MPS probe must contain every requested separation")
    rows = []
    for row in raw_rows:
        r = row["r"]
        orbit = list(zip(row["real"], row["imag"], strict=True))
        if len(orbit) != length * (1 if 2 * r == length else 2):
            raise ValueError(f"incorrect symmetry-orbit size for r={r}")
        oriented = [(gauge * re, gauge * im) for re, im in orbit]
        statuses = [amplitude_status(re, im) for re, im in oriented]
        positive_logs = [math.log(re) for (re, _), state in zip(oriented, statuses) if state == "resolved_positive"]
        spread = max(positive_logs) - min(positive_logs) if positive_logs else None
        if anchor_status != "resolved_positive":
            status = "unresolved_unit_filled_anchor"
        elif statuses[0] != "resolved_positive":
            status = statuses[0]
        elif len(positive_logs) != len(orbit):
            status = "invalid_symmetry_copy"
        elif spread > MAX_ORBIT_LOG_SPREAD:
            status = "symmetry_spread_exceeds_limit"
        else:
            status = "resolved_positive"
        rows.append(dict(r=r, status=status, canonical_status=statuses[0], canonical_raw=signed_record(*orbit[0]),
                         orbit_status_counts=dict(Counter(statuses)), positive_orbit_log_spread=spread,
                         log_ratio=math.log(oriented[0][0]) - math.log(gauge * real)
                         if status == "resolved_positive" else None))
    del data["anchor_real"], data["anchor_imag"]
    return dict(export=identity(path), metadata=data, anchor=dict(raw=signed_record(real, imag),
                global_sign=gauge if anchor_status == "resolved_positive" else None, status=anchor_status),
                rows=rows)


def frozen_profile(archive, length, run, seed, arch, parameters, mps_rows):
    import torch

    from vmc_eval_fit import _log_amplitudes, load_frozen_model

    evidence = archive / "capacity-20261202" / run / f"seed-{seed}" / f"eval-{250000 + seed}" / "result.json"
    frozen = json.loads(evidence.read_text())
    config = frozen["config"]
    if (config["length"], config["phase"], config["nmax"], frozen["u_phys_over_t"]) != (length, "mott", 6, 8.0):
        raise ValueError(f"wrong frozen system: {evidence}")
    model, header = load_frozen_model(config, torch.device("cpu"))
    if (header != frozen["checkpoint"] or header["arch"] != arch or header["training_seed"] != seed
            or sum(parameter.numel() for parameter in model.parameters()) != parameters):
        raise ValueError(f"checkpoint identity differs from frozen evaluation: {evidence}")

    states = torch.ones((length // 2 + 1, length), dtype=torch.long)
    indices = torch.arange(1, length // 2 + 1)
    states[indices, 0] = 0
    states[indices, indices] = 2
    with torch.inference_mode():
        values = _log_amplitudes(model, states, 6).double()
        ratios = (values[1:] - values[0]).tolist()
    rows = []
    for r, (ratio, ref) in enumerate(zip(ratios, mps_rows, strict=True), start=1):
        nqs = ratio if math.isfinite(ratio) else None
        mps = ref["log_ratio"]
        rows.append(dict(r=r, nqs_status="finite" if nqs is not None else "nonfinite", nqs_log_ratio=nqs,
                         mps_status=ref["status"], mps_log_ratio=mps,
                         nqs_minus_mps=nqs - mps if nqs is not None and mps is not None else None))
    return dict(run=run, parameters=parameters, checkpoint=config["checkpoint"], checkpoint_header=header,
                frozen_result=identity(evidence), rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path, help="cap-256 probe TOML produced by mott_pair_mps.jl")
    parser.add_argument("--length", required=True, type=int, choices=FROZEN_RUNS)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    allocated = require_compute_node()
    if not args.output.is_absolute() or Path("/lustre") not in args.output.resolve().parents:
        parser.error("use an absolute report path on Lustre")

    import torch

    torch.set_num_threads(min(allocated, 2))
    reference = reference_profile(args.reference, args.length)
    profiles = [frozen_profile(args.archive, args.length, *item, reference["rows"])
                for item in FROZEN_RUNS[args.length]]
    result = dict(schema_version=1, diagnostic="mott_doublon_hole_profile", exclude_from_cold_start_capacity=True,
                  definition="log psi(hole at 0, doublon at r) minus log psi(unit filled), natural log",
                  amplitude_floor=AMPLITUDE_FLOOR, max_orbit_log_spread=MAX_ORBIT_LOG_SPREAD,
                  code=identity(Path(__file__)), mps=reference, nqs=profiles)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for profile in profiles:
        count = sum(row["nqs_minus_mps"] is not None for row in profile["rows"])
        print(f"L={args.length} {profile['run']}: {count}/{len(profile['rows'])} paired ratios; {args.output}")


if __name__ == "__main__":
    main()
