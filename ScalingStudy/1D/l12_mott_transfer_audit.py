#!/usr/bin/env python3
"""Unqualified L12 Mott transfer and fixed-weight energy-force diagnostic."""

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
from ed_protocol import PHASES, sector_dimension
from ed_transfer_diagnostic import ARCH, ARCHIVE_SCREEN, NMAX, PHASE, SOURCE_LENGTH, WIDTH, read_source
from mott_gradient_diagnostic import gradient

L, PARAMETERS = 12, 2029
SIZES, RETAINED = (4096, 8192), 8
DISTANCES = (3, 6)
PROPOSAL_FRACTION = 0.25
VARIANTS = {"unchanged-head": 1.0, "scaled-readout": L / SOURCE_LENGTH}


def identity(path):
    path = Path(path).resolve()
    with path.open("rb") as stream:
        return dict(path=str(path), sha256=hashlib.file_digest(stream, "sha256").hexdigest())


def load_reference(path):
    import numpy as np
    from ed_fit import FixedSector

    report_path = path / "reference.json" if path.is_dir() else path
    report = json.loads(report_path.read_text())
    state_path = report_path.with_name("ground-state.npz")
    state_id = identity(state_path)
    coupling = PHASES[PHASE]
    dimension = sector_dimension(L, NMAX)
    if ((report["length"], report["particle_count"], report["nmax"], report["u_phys_over_t"],
         report["boundary"], report["sector_size"]) != (L, L, NMAX, coupling, "periodic", dimension)
            or report["wavefunction"] != state_id):
        raise ValueError("reference settings or NPZ hash differ")
    with np.load(state_path, allow_pickle=False) as data:
        basis, ground = data["basis"], data["wavefunction"]
    if (basis.shape != (dimension, L) or basis.dtype.kind not in "iu"
            or ground.shape != (dimension,) or ground.dtype.kind != "f" or not np.isfinite(ground).all()):
        raise ValueError("invalid saved basis or ground-state vector")
    ground = ground.astype(np.float64, copy=False)
    norm = float(np.linalg.norm(ground))
    if not math.isclose(norm, 1.0, abs_tol=1e-11, rel_tol=0):
        raise ValueError("saved reference does not have unit norm")
    print(f"building sparse Hamiltonian for {dimension} configurations", flush=True)
    sector = FixedSector(L, NMAX, coupling)
    if not np.array_equal(basis, sector.basis) or report["nnz"] != sector.hamiltonian.nnz:
        raise ValueError("saved basis ordering or sparse Hamiltonian size differs")
    ground = ground / norm
    applied = sector.hamiltonian @ ground
    energy = float(ground @ applied)
    residual = float(np.linalg.norm(applied - energy * ground))
    if (not 0 <= float(report["residual_norm"]) <= 1e-9 or not residual <= 1e-9
            or not math.isclose(energy, report["observables"]["energy"], rel_tol=0, abs_tol=1e-8)):
        raise ValueError("saved reference fails sparse eigenpair validation")
    negative = ground[ground < 0]
    zero_count = int(np.count_nonzero(ground == 0))
    return sector, ground, dict(report=identity(report_path), wavefunction=state_id, job_id=report.get("job_id"),
                                residual_norm=residual, archived_residual_norm=report["residual_norm"],
                                energy=energy, energy_per_site=energy / L, norm=norm,
                                negative_components=len(negative), negative_probability_mass=float(negative @ negative),
                                zero_components=zero_count, archived_positivity=report.get("positivity"))


def exact_g1(sector, psi):
    import numpy as np

    result = {}
    for r in DISTANCES:
        values = []
        for site in range(L):
            rows, cols, strength = sector.hop(site, (site + r) % L)
            values.append(float(np.sum(strength * psi[rows] * psi[cols])))
        result[str(r)] = math.fsum(values) / L
    return result


def exact_score(model, chunks, sector, ground, reference):
    import numpy as np
    import torch
    from ed_fit import log_amplitudes

    logs = log_amplitudes(model, chunks, NMAX + 1)
    if not torch.isfinite(logs).all().item():
        raise ValueError("nonfinite log amplitudes in the fixed sector")
    psi = (logs - torch.logsumexp(2 * logs, dim=0) / 2).exp().numpy()
    if not np.all(psi > 0) or not math.isclose(float(psi @ psi), 1, rel_tol=0, abs_tol=1e-11):
        raise ValueError("invalid normalized NQS amplitudes")
    applied = sector.hamiltonian @ psi
    energy = float(psi @ applied)
    fidelity = min(1.0, float(ground @ psi)**2)
    g1 = exact_g1(sector, psi)
    score = dict(energy=energy, energy_per_site=energy / L, energy_per_site_error=(energy - reference["energy"]) / L,
                 fidelity=fidelity, infidelity=1 - fidelity, g1=g1,
                 g1_error={r: g1[r] - reference["g1"][r] for r in g1},
                 local_energy_variance=float(np.linalg.norm(applied - energy * psi)**2))
    return score, psi, applied


def mixed_indices(model, sector, seed, burn_in, chunk):
    import numpy as np
    import torch
    from vmc_proposals import mixed_proposal
    from vmc_utils_gpu import Obtain_Sampling_batch_gpu, generate_initial_state

    walkers = SIZES[-1] // RETAINED
    random.seed(seed)
    torch.manual_seed(seed)
    starts = [generate_initial_state(L, L, NMAX) for _ in range(walkers)]
    options = dict(L=L, Nmax=NMAX, t=1.0, U=PHASES[PHASE] / 2, mu=0.0, pbc=True,
                   evaluation_batch_size=chunk, Sampler=partial(mixed_proposal, fraction=PROPOSAL_FRACTION))
    model.requires_grad_(False)
    try:
        if burn_in:
            _, _, starts, _ = Obtain_Sampling_batch_gpu(model, **options, initial_states=starts,
                                                         n_steps=burn_in, burnin=True)
        _, energies, _, states = Obtain_Sampling_batch_gpu(model, **options, initial_states=starts, n_steps=RETAINED)
    finally:
        model.requires_grad_(True)
    if states.shape != (SIZES[-1], L) or not ((states.sum(1) == L).all() & (states >= 0).all()
                                              & (states <= NMAX).all()).item():
        raise ValueError("production sampler left the requested sector")
    keys = states.numpy() @ sector.place
    indices = np.searchsorted(sector.keys, keys)
    if np.any(indices >= len(sector.keys)) or not np.array_equal(sector.keys[indices], keys):
        raise ValueError("could not map mixed-MCMC draws into the saved basis")
    return indices.reshape(RETAINED, walkers), energies.double().numpy()


def metrics(sample, exact, exact_norm, energies, exact_energy):
    norm = sample.norm().item()
    error = (sample - exact).norm().item()
    energy = float(energies.mean())
    return dict(cosine=sample.dot(exact).item() / (norm * exact_norm) if norm and exact_norm else None,
                force_norm=norm, absolute_force_error=error,
                relative_force_error=error / exact_norm if exact_norm else None,
                sampled_energy_per_site=energy / L, energy_per_site_error=(energy - exact_energy) / L,
                local_energy_std=float(energies.std(ddof=1)))


def run(args):
    import numpy as np
    from ed_fit import build_model, configure_runtime
    import torch

    started = perf_counter()
    sector, ground, reference = load_reference(args.reference.resolve())
    configure_runtime(dict(device="cpu", threads=args.threads, seed=303))
    weights, source = read_source(args.archive.resolve() / ARCHIVE_SCREEN, torch)
    chunks = torch.from_numpy(sector.basis).long().split(args.chunk)
    reference["g1"] = exact_g1(sector, ground)
    scores = {}
    energy = math.inf
    for variant, factor in VARIANTS.items():
        print(f"exact transfer score: {variant}", flush=True)
        model = build_model(ARCH, L, NMAX, WIDTH).eval()
        state = dict(weights)
        state["readout.weight"] = weights["readout.weight"] * factor
        model.load_state_dict(state, strict=True)
        if sum(p.numel() for p in model.parameters()) != PARAMETERS:
            raise ValueError("L12 model differs from the 2,029-parameter transfer")
        score, psi, applied = exact_score(model, chunks, sector, ground, reference)
        scores[variant] = dict(readout_weight_multiplier=factor, **score)
        if score["energy"] < energy:
            best, chosen, energy, chosen_psi, chosen_applied = variant, model, score["energy"], psi, applied
    psi, applied = chosen_psi, chosen_applied
    probability = psi**2
    local = applied / psi
    if not np.isfinite(local).all():
        raise ValueError("nonfinite sparse local energy")
    print(f"full-sector gradient VJPs: {best}", flush=True)
    exact = gradient(chosen, chunks, torch.from_numpy(2 * psi * (applied - energy * psi)), NMAX + 1)
    exact_norm = exact.norm().item()
    arms = [("iid", None), ("mixed-mcmc", args.burn_in)]
    if args.long_burn_in is not None:
        arms.append(("mixed-mcmc-long", args.long_burn_in))
    rows = []
    for arm_index, (arm, burn_in) in enumerate(arms):
        for stream in range(3):
            seed = 912000 + arm_index * 1000 + stream
            arm_started = perf_counter()
            if burn_in is None:
                indices = np.random.default_rng(seed).choice(len(psi), size=SIZES[-1], p=probability / probability.sum())
                sampler_gap = None
            else:
                indices, native = mixed_indices(chosen, sector, seed, burn_in, args.chunk)
                sparse = local[indices.reshape(-1)]
                np.testing.assert_allclose(native, sparse, rtol=3e-4, atol=3e-4)
                sampler_gap = float(np.max(np.abs(native - sparse)))
            batches = []
            for count in SIZES:
                selected = indices[:count] if burn_in is None else indices[:, :count // RETAINED].reshape(-1)
                energies = local[selected]
                centered = torch.from_numpy(2 * (energies - energies.mean()) / count)
                states = torch.from_numpy(sector.basis[selected]).long()
                force = gradient(chosen, states.split(args.chunk), centered, NMAX + 1)
                batches.append(dict(samples=count, walkers=None if burn_in is None else count // RETAINED,
                                    **metrics(force, exact, exact_norm, energies, energy)))
            rows.append(dict(arm=arm, stream=stream, seed=seed, burn_in=burn_in, batches=batches,
                             sampler_vs_sparse_max_abs_energy_error=sampler_gap, elapsed_seconds=perf_counter() - arm_started))
    return dict(schema_version=1, diagnostic="unqualified_l12_mott_transfer_energy_force",
                qualification="L10 supervised source only", exclude_from_cold_start_capacity=True,
                length=L, nmax=NMAX, phase=PHASE, u_phys_over_t=PHASES[PHASE], parameters=PARAMETERS,
                source=source, reference=reference, transfer_scores=scores, gradient_variant=best,
                exact=dict(energy=energy, energy_per_site=energy / L, force_norm=exact_norm),
                sampling=dict(nonlocal_transfer_fraction=PROPOSAL_FRACTION, retained_per_walker=RETAINED,
                              starts="production generate_initial_state with independent seeds",
                              sizes="nested IID draw prefixes or nested per-chain batches within each stream",
                              convention="2*mean((E_loc-mean(E_loc))*grad(logpsi)), both arms scored with sparse E_loc",
                              scope="Fixed transferred weights. Cosine and norm compare energy gradients before any SR solve."),
                arms=rows, provenance=source_provenance(),
                code=[identity(Path(__file__).with_name(name)) for name in
                      (Path(__file__).name, "ed_transfer_diagnostic.py", "mott_gradient_diagnostic.py", "vmc_proposals.py")],
                job_id=os.environ["SLURM_JOB_ID"], elapsed_seconds=perf_counter() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path, help="existing reference directory or reference.json")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--chunk", type=int, default=1024)
    parser.add_argument("--burn-in", type=int, default=128)
    parser.add_argument("--long-burn-in", type=int)
    args = parser.parse_args()
    allocated = require_compute_node()
    if (not 0 < args.threads <= allocated or args.chunk < 1 or args.burn_in < 0
            or (args.long_burn_in is not None and args.long_burn_in <= args.burn_in)):
        parser.error("use valid allocated threads, chunk size, and burn-in settings")
    output = args.output.resolve()
    if not args.output.is_absolute() or Path("/lustre") not in output.parents or output.exists() or not output.parent.is_dir():
        parser.error("choose a new absolute JSON path under an existing Lustre directory")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(args.threads)
    result = run(args)
    with output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"report={output}", flush=True)


if __name__ == "__main__":
    main()
