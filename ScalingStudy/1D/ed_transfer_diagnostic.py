#!/usr/bin/env python3
"""Create two same-coupling L10-to-L16 Mott diagnostics on a Slurm compute node."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True

from ed_fidelity import print_json, require_compute_node, source_provenance
from ed_protocol import GATE, PHASES
from ed_vmc_bridge import load_initial_checkpoint
from vmc_train import qualification


ARCH, PHASE = "DihedralConv1D", "mott"
SOURCE_LENGTH, TARGET_LENGTH, WIDTH, NMAX, SEED = 10, 16, 12, 6, 303
ARCHIVE_SCREEN = Path("convolution-20261202/ed-l10-screen/DihedralConv1D-split")
SOURCE_SHA256 = "e81a2c2ae99c3c58fe26e71c074072e00bce9f3dd6279bc4311a299cddf92ae2"
VARIANTS = {"unchanged-head": 1.0, "scaled-readout": TARGET_LENGTH / SOURCE_LENGTH}


def read_source(screen, torch):
    trial = screen / "confirmation" / ARCH / f"seed-{SEED}" / PHASE
    checkpoint_path = (trial / "best.pt").resolve()
    if hashlib.sha256(checkpoint_path.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("source checkpoint SHA-256 differs from the qualified archived artifact")
    settings = dict(arch=ARCH, phase=PHASE, length=SOURCE_LENGTH, width=WIDTH, nmax=NMAX)
    checkpoint, source = load_initial_checkpoint(str(checkpoint_path), settings, torch)
    if source["sha256"] != SOURCE_SHA256 or source["model_config"]["seed"] != SEED:
        raise ValueError("source checkpoint changed during validation or has the wrong supervised seed")
    result_path = trial / "result.json"
    raw_result = result_path.read_bytes()
    result = json.loads(raw_result)
    if result["config"] != checkpoint["config"] or result["best"] != checkpoint["best"]:
        raise ValueError("source checkpoint metadata differs from its archived supervised result")
    report = screen / "report.json"
    qualified = qualification(report, SOURCE_LENGTH, ARCH)
    phase_report = json.loads(report.read_text())["l10_screen"][ARCH]["phases"][PHASE]
    if source["supervised_infidelity"] != phase_report["seed_infidelities"][str(SEED)] or source["supervised_infidelity"] > GATE:
        raise ValueError("source checkpoint does not match a passing Mott seed in the qualification report")
    source.update(result_path=str(result_path), result_sha256=hashlib.sha256(raw_result).hexdigest(),
                  qualification=qualified, u_phys_over_t=PHASES[PHASE])
    return checkpoint["state_dict"], source


def run(archive, output):
    from ed_fit import build_model
    import torch

    weights, source = read_source(archive / ARCHIVE_SCREEN, torch)
    source_model = build_model(ARCH, SOURCE_LENGTH, NMAX, WIDTH)
    source_model.load_state_dict(weights, strict=True)
    target = build_model(ARCH, TARGET_LENGTH, NMAX, WIDTH)
    target.load_state_dict(weights, strict=True)
    if any(value.dtype != weights[name].dtype or not torch.isfinite(weights[name]).all().item()
           for name, value in target.state_dict().items()):
        raise ValueError("source weights must be finite and match the target dtype")
    coupling = PHASES[PHASE]
    config = dict(arch=ARCH, length=TARGET_LENGTH, width=WIDTH, nmax=NMAX, particles=TARGET_LENGTH,
                  phase=PHASE, pbc=True, boundary="periodic", t=1.0, mu=0.0,
                  u_phys_over_t=coupling, legacy_u_code=coupling / 2, seed=SEED)
    provenance = source_provenance()
    provenance["source_sha256"]["ScalingStudy/1D/ed_transfer_diagnostic.py"] = (
        hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    )
    output.mkdir(parents=True, exist_ok=False)
    artifacts = {}
    for variant, factor in VARIANTS.items():
        state = dict(weights)
        if factor != 1.0:
            state["readout.weight"] = state["readout.weight"] * factor
        if not torch.isfinite(state["readout.weight"]).all().item():
            raise ValueError("readout scaling produced non-finite weights")
        diagnostic = dict(kind="ed_transfer", variant=variant, exclude_from_cold_start_capacity=True,
                          source=source, readout_weight_multiplier=factor, readout_bias_multiplier=1.0)
        path = output / f"{variant}.pt"
        partial = path.with_suffix(".tmp")
        torch.save(dict(schema_version=1, arm="ed_transfer_diagnostic", step=0, config=config,
                        state_dict=state, diagnostic=diagnostic), partial)
        partial.replace(path)
        artifacts[variant] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                  diagnostic=diagnostic)
    manifest = dict(schema_version=1, config=config, job_id=os.environ["SLURM_JOB_ID"],
                    torch=str(torch.__version__), provenance=provenance, checkpoints=artifacts)
    with (output / "manifest.json").open("x") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print_json({"manifest": str(output / "manifest.json"), "checkpoints": artifacts})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="1D pilot archive containing the convolution campaign")
    parser.add_argument("--output", type=Path, required=True, help="new absolute Lustre output directory")
    args = parser.parse_args()
    try:
        try:
            require_compute_node()
        except ValueError as error:
            raise ValueError("run this diagnostic on a Slurm compute node") from error
        output = args.output.resolve()
        if not args.output.is_absolute() or Path("/lustre") not in output.parents or output.exists():
            raise ValueError("--output must be a new absolute Lustre directory")
        run(args.archive.resolve(), output)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
