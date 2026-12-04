#!/usr/bin/env python3
"""Exact-fidelity-only L12 Mott comparison at a shared initial wavefunction."""

import argparse
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

sys.dont_write_bytecode = True

from dmrg_report import CORRELATION_FLOOR, ENERGY_TOLERANCE
from ed_fidelity import require_compute_node, source_provenance
from ed_protocol import GATE
from l12_mott_opt_diagnostic import AUDIT, INIT_SEED, VARIANT, apply_gradient, tensors_sha256
from l12_mott_transfer_audit import (
    ARCH, ARCHIVE_SCREEN, L, NMAX, VARIANTS, WIDTH, exact_g1, gradient, identity, load_reference, read_source,
)

PARAMETERS = {12: 2029, 34: 14723}
METRIC_ATOL = 2e-6


def embed(narrow, wide, width):
    """Embed left channels in each of the same/opposite orientation blocks."""
    import torch

    with torch.no_grad():
        wide.lift.weight[:WIDTH].copy_(narrow.lift.weight)
        wide.lift.bias[:WIDTH].copy_(narrow.lift.bias)
        for name in ("group_conv", "group_conv_d4"):
            source, dest = getattr(narrow, name), getattr(wide, name)
            dest.weight[:WIDTH].zero_()
            dest.weight[:WIDTH, :WIDTH].copy_(source.weight[:, :WIDTH])
            dest.weight[:WIDTH, width:width + WIDTH].copy_(source.weight[:, WIDTH:])
            dest.bias[:WIDTH].copy_(source.bias)
        wide.readout.weight.zero_()
        wide.readout.weight[:, :WIDTH].copy_(narrow.readout.weight)
        wide.readout.bias.copy_(narrow.readout.bias)


def scores(sector, logs, logref, reference):
    from ed_fit import fidelity_terms

    log_fidelity, _, psi = fidelity_terms(logs, logref)
    psi = psi.cpu().numpy()
    energy = float(psi @ (sector.hamiltonian @ psi))
    energy_error = (energy - reference["energy"]) / L
    infidelity = -math.expm1(min(0.0, log_fidelity.item()))
    g1 = exact_g1(sector, psi)
    g1_error = {r: g1[r] - reference["g1"][r] for r in g1}
    normalized = dict(infidelity=infidelity / GATE, energy_per_site=abs(energy_error) / ENERGY_TOLERANCE)
    normalized.update({f"g1_r{r}": abs(g1_error[r]) / (0.05 * abs(reference["g1"][r]) + CORRELATION_FLOOR)
                       for r in g1})
    return dict(infidelity=infidelity, energy_per_site=energy / L, energy_per_site_error=energy_error,
                g1=g1, g1_error=g1_error, joint_score=max(normalized.values()), normalized_errors=normalized)


def save_checkpoint(output, key, model, width, step, infidelity, diagnostic):
    import torch

    path = output / f"{key}.pt"
    partial = path.with_suffix(".tmp")
    config = dict(arch=ARCH, length=L, width=width, nmax=NMAX, particles=L, pbc=True, boundary="periodic",
                  phase="mott", u_phys_over_t=8.0, legacy_u_code=4.0, t=1.0, mu=0.0, seed=INIT_SEED)
    torch.save(dict(schema_version=1, arm="l12_exact_fidelity_width_diagnostic", config=config, step=step,
                    state_dict={name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
                    infidelity=infidelity, diagnostic=diagnostic), partial)
    partial.replace(path)
    return dict(step=step, infidelity=infidelity, checkpoint=identity(path))


def full_profile(sector, logs, logref, reference):
    from ed_fit import fidelity_terms

    _, _, psi = fidelity_terms(logs, logref)
    values = sector.observables(psi.cpu().numpy())
    return dict(g1=values["g1"], g1_error=[x - y for x, y in zip(values["g1"], reference, strict=True)],
                energy_per_site=values["energy_per_site"])


def metric_match(left, right):
    return all(math.isclose(left[key], right[key], rel_tol=0, abs_tol=METRIC_ATOL)
               for key in ("infidelity", "energy_per_site")) and all(
        math.isclose(value, right["g1"][r], rel_tol=0, abs_tol=METRIC_ATOL) for r, value in left["g1"].items()
    )


def run(args):
    import numpy as np
    from ed_fit import build_model, configure_runtime, fidelity_terms, log_amplitudes
    import torch

    started = perf_counter()
    archive = args.archive.resolve()
    audit_path = archive / AUDIT
    audit = json.loads(audit_path.read_text())
    if audit["job_id"] != "6726833" or audit["gradient_variant"] != VARIANT:
        raise ValueError("expected verified L12 transfer audit 6726833")
    reference_path = args.reference or Path(audit["reference"]["report"]["path"])
    sector, ground, reference = load_reference(reference_path.resolve())
    if (reference["report"] != audit["reference"]["report"] or reference["wavefunction"] != audit["reference"]["wavefunction"]
            or reference["job_id"] != "6726822" or not np.all(ground > 0)):
        raise ValueError("expected the certified L12 ED reference from job 6726822")
    reference_meta = json.loads(Path(reference["report"]["path"]).read_text())
    ground_profile = reference_meta["observables"]["g1"]
    reference["g1"] = {str(r): ground_profile[r - 1] for r in (3, 6)}
    device = configure_runtime(dict(device=args.device, threads=args.threads, seed=INIT_SEED))
    weights, source = read_source(archive / ARCHIVE_SCREEN, torch)
    if source["sha256"] != audit["source"]["sha256"]:
        raise ValueError("transfer source checkpoint differs")
    state = dict(weights)
    state["readout.weight"] = weights["readout.weight"] * VARIANTS[VARIANT]
    narrow = build_model(ARCH, L, NMAX, WIDTH).to(device).eval()
    narrow.load_state_dict(state, strict=True)
    model = narrow
    if args.width != WIDTH:
        model = build_model(ARCH, L, NMAX, args.width).to(device).eval()
        embed(narrow, model, args.width)
    if sum(p.numel() for p in model.parameters()) != PARAMETERS[args.width]:
        raise ValueError("unexpected model size")
    chunks = torch.from_numpy(sector.basis).to(device=device, dtype=torch.long).split(args.chunk)
    logref = torch.from_numpy(np.log(ground)).to(device)
    narrow_logits = log_amplitudes(narrow, chunks, NMAX + 1)
    logs = narrow_logits if model is narrow else log_amplitudes(model, chunks, NMAX + 1)
    if not torch.isfinite(logs).all().item() or not torch.allclose(logs, narrow_logits, rtol=2e-6, atol=2e-5):
        raise ValueError("embedded logits disagree on the full fixed sector")
    initial = scores(sector, logs, logref, reference)
    narrow_score = initial if model is narrow else scores(sector, narrow_logits, logref, reference)
    if not metric_match(initial, narrow_score) or not metric_match(narrow_score, audit["transfer_scores"][VARIANT]):
        raise ValueError("initial exact metrics disagree with the narrow transfer")
    init_check = dict(full_sector_logit_max_abs_difference=(logs - narrow_logits).abs().max().item(),
                      narrow_score=narrow_score, initial_tensors_sha256=tensors_sha256(model),
                      narrow_initial_tensors_sha256=tensors_sha256(narrow))
    del narrow_logits, narrow
    diagnostic = dict(kind="unqualified_l12_exact_fidelity_width", exclude_from_cold_start_capacity=True,
                      transfer_audit=identity(audit_path), source=source, reference=reference["report"],
                      initial_tensors_sha256=init_check["initial_tensors_sha256"], lr=args.lr)
    output = args.output.resolve()
    output.mkdir()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, foreach=False)
    history, trajectory = [], []
    best_fidelity, best_joint = None, None
    expanded_readout_gradient = None
    print(json.dumps(dict(step=0, **initial), allow_nan=False), flush=True)
    for step in range(args.steps + 1):
        log_fidelity, derivative, _ = fidelity_terms(logs, logref)
        log_f = log_fidelity.item()
        if not math.isfinite(log_f) or log_f > 1e-10:
            raise ValueError(f"invalid log fidelity at update {step}")
        infidelity = -math.expm1(min(0.0, log_f))
        trajectory.append(dict(step=step, infidelity=infidelity, elapsed_seconds=perf_counter() - started))
        if best_fidelity is None or infidelity < best_fidelity["infidelity"]:
            best_fidelity = save_checkpoint(output, "best-fidelity", model, args.width, step, infidelity, diagnostic)
        if step % args.score_every == 0 or step == args.steps:
            row = dict(step=step, **(initial if step == 0 else scores(sector, logs, logref, reference)))
            history.append(row)
            if best_joint is None or row["joint_score"] < best_joint["score"]["joint_score"]:
                best_joint = save_checkpoint(output, "best-joint", model, args.width, step, infidelity, diagnostic)
                best_joint["score"] = row
            if step:
                print(json.dumps(row, allow_nan=False), flush=True)
        elif step % 8 == 0:
            print(json.dumps(trajectory[-1], allow_nan=False), flush=True)
        if step == args.steps:
            break
        force = gradient(model, chunks, derivative, NMAX + 1)
        apply_gradient(model, optimizer, force)
        if step == 0 and args.width > WIDTH:
            expanded_readout_gradient = model.readout.weight.grad[0, WIDTH:].norm().item()
        logs = log_amplitudes(model, chunks, NMAX + 1)

    final_profile = full_profile(sector, logs, logref, ground_profile)
    checkpoint = torch.load(best_fidelity["checkpoint"]["path"], weights_only=True, map_location="cpu")
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    best_logs = log_amplitudes(model, chunks, NMAX + 1)
    best_fidelity["score"] = scores(sector, best_logs, logref, reference)
    best_fidelity["profile"] = full_profile(sector, best_logs, logref, ground_profile)
    result = dict(schema_version=1, **diagnostic, length=L, width=args.width, parameters=PARAMETERS[args.width],
                  device=str(device), chunk=args.chunk, threads=args.threads, steps=args.steps, score_every=args.score_every,
                  objective="exact full-sector 1-fidelity, float64 reductions and chunked VJPs",
                  joint_score_definition="Max of infidelity/1e-3, abs(E/site error)/1e-3, and abs(G1 error)/(5% of |ED G1| + 5e-4) at r=3,6. "
                                         "Diagnostic checkpoint selection using unchanged tolerances, evaluated at score checkpoints only.",
                  initial_wavefunction_check=init_check, first_expanded_readout_gradient_norm=expanded_readout_gradient,
                  exact_scores=history, infidelity_trajectory=trajectory, final_profile=final_profile,
                  best_fidelity=best_fidelity, best_joint=best_joint, certified_reference=reference,
                  source_provenance=source_provenance(), code=identity(__file__),
                  torch=str(torch.__version__), job_id=os.environ["SLURM_JOB_ID"], elapsed_seconds=perf_counter() - started)
    with (output / "diagnostic-report.json").open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"report={output / 'diagnostic-report.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, choices=PARAMETERS, required=True)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--steps", type=int, default=192)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--chunk", type=int, default=2048)
    parser.add_argument("--score-every", type=int, default=32)
    args = parser.parse_args()
    allocated = require_compute_node()
    output = args.output.resolve()
    if (not 0 < args.threads <= allocated or min(args.chunk, args.steps, args.score_every) < 1
            or not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("use allocated threads and positive finite training settings")
    if not args.output.is_absolute() or Path("/lustre") not in output.parents or output.exists() or not output.parent.is_dir():
        parser.error("choose a new absolute output directory under an existing Lustre directory")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(args.threads)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    run(args)


if __name__ == "__main__":
    main()
