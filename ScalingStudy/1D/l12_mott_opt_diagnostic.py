#!/usr/bin/env python3
"""Compare three matched Adam objectives from the audited L12 Mott transfer."""

import argparse
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
from time import perf_counter

sys.dont_write_bytecode = True

from ed_fidelity import require_compute_node, source_provenance
from l12_mott_transfer_audit import (
    ARCH, ARCHIVE_SCREEN, L, NMAX, PARAMETERS, PROPOSAL_FRACTION, RETAINED, VARIANTS, WIDTH,
    exact_g1, exact_score, gradient, identity, load_reference, read_source,
)

BRANCHES = ("exact-fidelity", "exact-energy", "sampled-energy")
AUDIT = "capacity-20261202/l12-mott-transfer-audit-20261204.json"
VARIANT, LR = "scaled-readout", 3e-4
SAMPLES, INITIAL_BURN, UPDATE_BURN, SAMPLER_SEED = 4096, 1024, 128, 912707
INIT_SEED = 303


def tensors_sha256(model):
    # Hash tensor contents and layout, independent of torch.save's container metadata.
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        value = tensor.detach().cpu().contiguous().numpy()
        digest.update(json.dumps([name, str(value.dtype), value.shape]).encode() + b"\0")
        digest.update(value.tobytes())
    return digest.hexdigest()


def apply_gradient(model, optimizer, vector):
    optimizer.zero_grad(set_to_none=True)
    params = tuple(model.parameters())
    for parameter, part in zip(params, vector.split([p.numel() for p in params]), strict=True):
        parameter.grad = part.reshape_as(parameter).to(parameter)
    optimizer.step()


def run(args):
    import numpy as np
    from ed_fit import build_model, configure_runtime, fidelity_terms, log_amplitudes
    import torch

    from vmc_proposals import mixed_proposal
    from vmc_utils_gpu import Obtain_Sampling_batch_gpu, generate_initial_state, native_vmc_update

    started = perf_counter()
    archive = args.archive.resolve()
    audit_path = archive / AUDIT
    audit = json.loads(audit_path.read_text())
    if audit["job_id"] != "6726833" or audit["gradient_variant"] != VARIANT:
        raise ValueError("expected verified L12 transfer audit 6726833")
    pinned = audit["reference"]
    ref_path = Path(pinned["report"]["path"])
    if identity(ref_path) != pinned["report"] or identity(pinned["wavefunction"]["path"]) != pinned["wavefunction"]:
        raise ValueError("verified L12 reference changed")
    sector, ground, reference = load_reference(ref_path)
    if reference["job_id"] != "6726822" or not np.all(ground > 0):
        raise ValueError("expected the independently verified positive L12 reference")
    configure_runtime(dict(device="cpu", threads=args.threads, seed=INIT_SEED))
    weights, source = read_source(archive / ARCHIVE_SCREEN, torch)
    factor = VARIANTS[VARIANT]
    if source["sha256"] != audit["source"]["sha256"] or factor != audit["transfer_scores"][VARIANT]["readout_weight_multiplier"]:
        raise ValueError("transferred source or readout scaling differs from the verified audit")
    state = dict(weights)
    state["readout.weight"] = weights["readout.weight"] * factor
    model = build_model(ARCH, L, NMAX, WIDTH).eval()
    model.load_state_dict(state, strict=True)
    if sum(p.numel() for p in model.parameters()) != PARAMETERS:
        raise ValueError("unexpected model parameter count")
    initial_digest = tensors_sha256(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, foreach=False)
    chunks = torch.from_numpy(sector.basis).long().split(args.chunk)
    logref = torch.from_numpy(np.log(ground))
    reference["g1"] = exact_g1(sector, ground)

    def measure(step):
        score, _, _ = exact_score(model, chunks, sector, ground, reference)
        record = dict(step=step, elapsed_seconds=perf_counter() - started, **score)
        print(json.dumps(record, allow_nan=False), flush=True)
        return record

    initial = measure(0)
    archived = audit["transfer_scores"][VARIANT]
    if (not math.isclose(initial["energy_per_site"], archived["energy_per_site"], rel_tol=0, abs_tol=2e-6)
            or not math.isclose(initial["infidelity"], archived["infidelity"], rel_tol=0, abs_tol=2e-6)
            or any(not math.isclose(value, archived["g1"][r], rel_tol=0, abs_tol=2e-6)
                   for r, value in initial["g1"].items())):
        raise ValueError("initial scores differ from the archived transferred weights")

    if args.branch == "sampled-energy":
        options = dict(L=L, Nmax=NMAX, t=1.0, U=4.0, mu=0.0, pbc=True,
                       evaluation_batch_size=args.chunk, Sampler=partial(mixed_proposal, fraction=PROPOSAL_FRACTION))
        random.seed(SAMPLER_SEED)
        torch.manual_seed(SAMPLER_SEED)
        count = SAMPLES // RETAINED
        walkers = [generate_initial_state(L, L, NMAX) for _ in range(count)]
        _, _, walkers, _ = Obtain_Sampling_batch_gpu(model, **options, initial_states=walkers,
                                                     n_steps=INITIAL_BURN, burnin=True)
    scores, durations = [initial], []
    for step in range(1, args.steps + 1):
        update_started = perf_counter()
        if args.branch == "sampled-energy":
            _, _, walkers, _ = Obtain_Sampling_batch_gpu(model, **options, initial_states=walkers,
                                                         n_steps=UPDATE_BURN, burnin=True)
            logs, energies, walkers, states = Obtain_Sampling_batch_gpu(model, **options, initial_states=walkers,
                                                                        n_steps=RETAINED)
            if (len(energies) != SAMPLES or not torch.isfinite(energies).all().item()
                    or not torch.isfinite(logs).all().item()):
                raise ValueError("invalid sampled-energy batch")
            loss = native_vmc_update(model, states, energies, L, NMAX, optimizer, logpsis=logs)
            if not math.isfinite(loss):
                raise ValueError("nonfinite sampled-energy surrogate")
        else:
            logs = log_amplitudes(model, chunks, NMAX + 1)
            if args.branch == "exact-fidelity":
                _, derivative, _ = fidelity_terms(logs, logref)
            else:
                psi = (logs - torch.logsumexp(2 * logs, dim=0) / 2).exp().numpy()
                applied = sector.hamiltonian @ psi
                derivative = torch.from_numpy(2 * psi * (applied - float(psi @ applied) * psi))
            apply_gradient(model, optimizer, gradient(model, chunks, derivative, NMAX + 1))
        durations.append(perf_counter() - update_started)
        if step in (32, args.steps) or step % 64 == 0:
            scores.append(measure(step))
        elif step % 8 == 0:
            print(f"{args.branch}: {step}/{args.steps} updates, last={durations[-1]:.2f}s", flush=True)
    return dict(schema_version=1, diagnostic="unqualified_l12_mott_matched_adam", exclude_from_cold_start_capacity=True,
                branch=args.branch, length=L, nmax=NMAX, phase="mott", u_phys_over_t=8.0, parameters=PARAMETERS,
                source=source, verified_transfer_audit=identity(audit_path), reference=reference,
                initialization=dict(variant=VARIANT, readout_weight_multiplier=factor, readout_bias_multiplier=1.0,
                                    initial_tensors_sha256=initial_digest, terminal_tensors_sha256=tensors_sha256(model)),
                optimizer=dict(name="Adam", lr=LR, betas=[0.9, 0.999], eps=1e-8, steps=args.steps,
                               fidelity_objective="1 - fidelity", energy_objective="total energy",
                               sampled_energy_convention="2*mean((E_loc-mean(E_loc))*grad(logpsi))"),
                sampler=dict(seed=SAMPLER_SEED, nonlocal_transfer_fraction=PROPOSAL_FRACTION,
                             samples_per_update=SAMPLES, retained_per_walker=RETAINED,
                             walkers=SAMPLES // RETAINED, initial_burn_in=INITIAL_BURN, per_update_burn_in=UPDATE_BURN)
                if args.branch == "sampled-energy" else None,
                exact_scores=scores, update_seconds=durations, elapsed_seconds=perf_counter() - started,
                provenance=source_provenance(),
                code=[identity(Path(__file__).with_name(name)) for name in
                      (Path(__file__).name, "l12_mott_transfer_audit.py", "mott_gradient_diagnostic.py", "vmc_proposals.py")],
                slurm_job_id=os.environ["SLURM_JOB_ID"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", required=True, choices=BRANCHES)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--chunk", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=64)
    args = parser.parse_args()
    if not 0 < args.threads <= require_compute_node() or min(args.chunk, args.steps) < 1:
        parser.error("use allocated CPUs and positive chunk and update counts")
    output = args.output.resolve()
    if not args.output.is_absolute() or Path("/lustre") not in output.parents or output.exists() or not output.parent.is_dir():
        parser.error("choose a new absolute report file in an existing Lustre directory")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(args.threads)
    result = run(args)
    with output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"report={output}", flush=True)


if __name__ == "__main__":
    main()
