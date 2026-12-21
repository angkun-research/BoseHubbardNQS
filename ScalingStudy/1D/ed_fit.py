"""Sparse fixed-sector references and full-sector exact-fidelity optimization."""

import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import scipy
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
import torch
from torch import nn
from torch.nn import functional as F

from ed_protocol import (
    TWO_BODY,
    ATTENTION, CHECKPOINT_FRACTIONS, GATE, GJ_DIHEDRAL, GUTZWILLER_JASTROW, PHASES, TIGHT_TARGET,
    TRANSLATION_CONV, gj_pair_count, validate_gj_width,
)


REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "CriticalBehavior" / "src"))
sys.path.insert(0, str(REPO / "pythonTest"))
import ed as reference_ed
import NeuralNetworkClass as legacy_models


class FixedSector:
    def __init__(self, length, nmax, coupling):
        self.length = length
        self.nmax = nmax
        self.basis = np.asarray(list(reference_ed.occupations(length, length, nmax)), dtype=np.int16)
        self.place = (nmax + 1) ** np.arange(length - 1, -1, -1, dtype=np.int64)
        self.keys = self.basis @ self.place
        moves = [self.hop(site, (site + 1) % length) for site in range(length)]
        rows, cols, strength = map(np.concatenate, zip(*moves))
        size = len(self.basis)
        forward = coo_matrix((-strength, (rows, cols)), shape=(size, size)).tocsr()
        self.hamiltonian = forward + forward.T
        self.hamiltonian.setdiag(coupling * np.sum(self.basis * (self.basis - 1), axis=1) / 2)

    def hop(self, dest, source):
        cols = np.flatnonzero((self.basis[:, dest] < self.nmax) & (self.basis[:, source] > 0))
        rows = np.searchsorted(self.keys, self.keys[cols] + self.place[dest] - self.place[source])
        strength = np.sqrt((self.basis[cols, dest] + 1) * self.basis[cols, source], dtype=np.float64)
        return rows, cols, strength

    def ground_state(self):
        energies, vectors = eigsh(self.hamiltonian, k=1, which="SA", v0=np.ones(len(self.basis)), tol=1e-12)
        psi = vectors[:, 0]
        if psi[np.argmax(np.abs(psi))] < 0:
            psi = -psi
        if np.any(psi <= 0):
            raise RuntimeError("sparse ED did not resolve a strictly positive ground-state vector")
        psi /= np.linalg.norm(psi)
        energy = float(energies[0])
        residual = float(np.linalg.norm(self.hamiltonian @ psi - energy * psi))
        if residual > 1e-9:
            raise RuntimeError(f"sparse ED residual exceeds 1e-9 t ({residual:.3g})")
        return psi, residual

    def observables(self, psi):
        probability = psi**2
        g1 = []
        block_variance = []
        for distance in range(1, self.length // 2 + 1):
            terms = []
            for site in range(self.length):
                rows, cols, strength = self.hop(site, (site + distance) % self.length)
                terms.append(np.sum(strength * psi[rows] * psi[cols]))
            g1.append(float(np.mean(terms)))
        for site in range(self.length):
            counts = np.cumsum(np.roll(self.basis, -site, axis=1)[:, :self.length // 2], axis=1)
            centered = counts - probability @ counts
            block_variance.append(probability @ centered**2)
        energy = float(psi @ (self.hamiltonian @ psi))
        return {"energy": energy, "energy_per_site": energy / self.length, "g1": g1,
                "block_variance": np.mean(block_variance, axis=0).tolist()}


class InvariantConv1D(nn.Module):
    """Circular stride-one convolutions and a translation-invariant readout."""

    dilations = (1, 1)

    def __init__(self, channels, width):
        super().__init__()
        layers = []
        for dilation in self.dilations:
            layers.extend((nn.Conv1d(channels, width, 3, dilation=dilation, padding=dilation,
                                     padding_mode="circular"), nn.SiLU()))
            channels = width
        self.features = nn.Sequential(*layers)
        self.readout = nn.Linear(width, 1)

    def forward(self, configurations):
        return self.readout(self.features(configurations.transpose(1, 2)).mean(dim=-1)).squeeze(-1)


class TranslationConv1D(InvariantConv1D):
    """Size-independent circular CNN with the dihedral trunk's receptive field."""

    dilations = (1, 2, 4)


class DihedralConv1D(nn.Module):
    """Three circular layers on a ring with shared weights across orientations."""

    def __init__(self, channels, width):
        super().__init__()
        self.lift = nn.Conv1d(channels, width, 3, padding=1, padding_mode="circular")
        self.group_conv = nn.Conv1d(2 * width, width, 3, dilation=2, padding=2, padding_mode="circular")
        self.group_conv_d4 = nn.Conv1d(2 * width, width, 3, dilation=4, padding=4, padding_mode="circular")
        self.readout = nn.Linear(width, 1)

    @staticmethod
    def mix_orientations(layer, direct, reflected):
        # Align the opposite orientation with each output's local frame.
        # The first and second channel blocks learn same- and opposite-orientation kernels.
        direct_input = torch.cat((direct, reflected.flip(-1)), dim=1)
        reflected_input = torch.cat((reflected, direct.flip(-1)), dim=1)
        oriented = torch.cat((direct_input, reflected_input), dim=0)
        return F.silu(layer(oriented)).chunk(2, dim=0)

    def site_features(self, configurations):
        """Return (batch, orientation, channel, site) in common site coordinates.

        A rotation rolls the site axis. Reflection i -> L-1-i flips the site
        axis and swaps the two orientations.
        """
        sites = configurations.transpose(1, 2)
        direct, reflected = F.silu(self.lift(torch.cat((sites, sites.flip(-1)), dim=0))).chunk(2, dim=0)
        direct, reflected = self.mix_orientations(self.group_conv, direct, reflected)
        direct, reflected = self.mix_orientations(self.group_conv_d4, direct, reflected)
        return torch.stack((direct, reflected.flip(-1)), dim=1)

    def forward(self, configurations):
        return self.readout(self.site_features(configurations).mean(dim=(1, 3))).squeeze(-1)


class _GutzwillerJastrowTerms:
    def init_jastrow(self, length, channels, template):
        pairs = gj_pair_count(length)
        self.onsite_coefficient = nn.Parameter(template.new_zeros(()))
        self.pair_coefficients = nn.Parameter(template.new_zeros((pairs,)))
        self.isolated_coefficient = nn.Parameter(template.new_zeros(()))
        self.register_buffer("centered_occupations",
                             torch.arange(channels, dtype=template.dtype, device=template.device) - 1,
                             persistent=False)
        self.register_buffer("condensate_by_occupation",
                             template.new_tensor([-0.5 * math.lgamma(n + 1) for n in range(channels)]),
                             persistent=False)
        sites = torch.arange(length, device=template.device)
        distances = torch.arange(1, pairs + 1, device=template.device)[:, None]
        self.register_buffer("pair_sites", (sites + distances) % length, persistent=False)

    def jastrow_log_amplitude(self, configurations):
        # The occupation histogram makes the condensate independent of site ordering.
        condensate = configurations.sum(dim=-2) @ self.condensate_by_occupation
        density = configurations @ self.centered_occupations
        onsite = -0.5 * density.square().sum(dim=-1)
        # Only r < L/2 is fitted. At N=L, the missing pair sum is fixed by the other sums.
        pairs = -(density.unsqueeze(-2) * density[..., self.pair_sites]).sum(dim=-1)
        excess, holes = density > 0, density == -1
        isolated_excess = excess & ~(holes.roll(1, -1) | holes.roll(-1, -1))
        isolated_holes = holes & ~(excess.roll(1, -1) | excess.roll(-1, -1))
        isolated = -(isolated_excess | isolated_holes).sum(dim=-1)
        return (condensate + self.onsite_coefficient * onsite + pairs @ self.pair_coefficients
                + self.isolated_coefficient * isolated)


class GutzwillerJastrow(_GutzwillerJastrowTerms, nn.Module):
    """Fixed-number condensate times the classical factor from GJDihedralConv1D."""

    def __init__(self, length, channels):
        super().__init__()
        self.init_jastrow(length, channels, torch.empty(()))

    def forward(self, configurations):
        return self.jastrow_log_amplitude(configurations)


class GJDihedralConv1D(_GutzwillerJastrowTerms, DihedralConv1D):
    """Fixed-number condensate times a trainable Jastrow and dihedral CNN residual."""

    def __init__(self, length, channels, width):
        super().__init__(channels, width)
        self.init_jastrow(length, channels, self.readout.weight)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, configurations):
        return self.jastrow_log_amplitude(configurations) + super().forward(configurations)


class GeneralizedTwoBodyJastrow(nn.Module):
    """Symmetric occupation tables. Each unordered site pair contributes once."""

    def __init__(self, length, channels):
        super().__init__()
        self.onsite = nn.Parameter(torch.tensor([-0.5 * math.lgamma(n + 1) for n in range(channels)]))
        entries = channels * (channels + 1) // 2
        self.tables = nn.Parameter(torch.zeros(length // 2, entries))
        left, right = torch.triu_indices(length, length, offset=1)
        distance = torch.minimum(right - left, length - (right - left))
        for name, value in (("left", left), ("right", right), ("offset", (distance - 1) * entries)):
            self.register_buffer(name, value, persistent=False)

    def forward(self, configurations):
        occupations = configurations.argmax(dim=-1)
        a, b = occupations[..., self.left], occupations[..., self.right]
        high = torch.maximum(a, b)
        index = self.offset + high * (high + 1) // 2 + torch.minimum(a, b)
        return self.onsite[occupations].sum(-1) + self.tables.flatten()[index].sum(-1)


def build_model(arch, length, nmax, width):
    if arch == TWO_BODY:
        validate_gj_width(arch, width)
        return GeneralizedTwoBodyJastrow(length, nmax + 1)
    if arch == "InvariantConv1D":
        return InvariantConv1D(nmax + 1, width)
    if arch == TRANSLATION_CONV:
        return TranslationConv1D(nmax + 1, width)
    if arch == "DihedralConv1D":
        return DihedralConv1D(nmax + 1, width)
    if arch == GJ_DIHEDRAL:
        return GJDihedralConv1D(length, nmax + 1, width)
    if arch == GUTZWILLER_JASTROW:
        validate_gj_width(arch, width)
        return GutzwillerJastrow(length, nmax + 1)
    constructor = getattr(legacy_models, arch)
    model = constructor(length, nmax + 1, width) if arch != "JastrowNet" else constructor(length, nmax + 1)
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0.0
        if isinstance(module, nn.MultiheadAttention):
            module.dropout = 0.0
    return model


def one_hot(occupations, channels):
    return F.one_hot(occupations, num_classes=channels).float()


def log_amplitudes(model, chunks, channels):
    with torch.no_grad():
        return torch.cat([model(one_hot(chunk, channels)).double() for chunk in chunks])


def fidelity_terms(logpsi, logref):
    """Evaluate log F and the exact derivative of 1-F with respect to all logits."""
    shifted = logpsi - logpsi.max()
    log_norm_sq = torch.logsumexp(2 * shifted, dim=0)
    log_overlap = torch.logsumexp(shifted + logref, dim=0)
    log_fidelity = 2 * log_overlap - log_norm_sq
    probability = (2 * shifted - log_norm_sq).exp()
    overlap_weight = (shifted + logref - log_overlap).exp()
    gradient = 2 * log_fidelity.exp() * (probability - overlap_weight)
    return log_fidelity, gradient, (shifted - 0.5 * log_norm_sq).exp()


def check_fidelity(logpsi, logref):
    log_fidelity, gradient, psi = fidelity_terms(logpsi, logref)
    shifted_log_fidelity, _, _ = fidelity_terms(logpsi + 500, logref)
    torch.testing.assert_close(log_fidelity, shifted_log_fidelity, atol=1e-12, rtol=0)
    torch.testing.assert_close(psi.square().sum().item(), 1.0, atol=1e-12, rtol=0)
    exact, _, _ = fidelity_terms(logref, logref)
    torch.testing.assert_close(exact.item(), 0.0, atol=1e-12, rtol=0)

    direct_logs = logpsi.clone().requires_grad_()
    root_probability = torch.softmax(2 * direct_logs, dim=0).sqrt()
    direct_fidelity = (root_probability @ logref.exp()).square()
    direct_gradient, = torch.autograd.grad(1 - direct_fidelity, direct_logs)
    torch.testing.assert_close(log_fidelity.exp(), direct_fidelity, atol=1e-12, rtol=0)
    torch.testing.assert_close(gradient, direct_gradient, atol=1e-12, rtol=0)


def check_chunk_gradients(model, chunks, channels, logref):
    direct_logs = torch.cat([model(one_hot(chunk, channels)).double() for chunk in chunks])
    direct_fidelity = (torch.softmax(2 * direct_logs, dim=0).sqrt() @ logref.exp()).square()
    params = [param for param in model.parameters() if param.requires_grad]
    direct_gradients = torch.autograd.grad(1 - direct_fidelity, params)
    for param, direct in zip(params, direct_gradients):
        torch.testing.assert_close(param.grad, direct, atol=2e-7, rtol=1e-4)


def translation_error(model, basis, channels):
    return ring_symmetry_error(model, basis, channels, reflected=False)


def ring_symmetry_error(model, basis, channels, *, reflected):
    indices = torch.linspace(0, len(basis) - 1, min(32, len(basis)), device=basis.device).long()
    sample = basis[indices]
    with torch.no_grad():
        reference = model(one_hot(sample, channels))
        transformed = sample.flip(1) if reflected else sample
        return max(
            (model(one_hot(transformed.roll(shift, dims=1), channels)) - reference).abs().max().item()
            for shift in range(0 if reflected else 1, sample.shape[1])
        )


def configure_runtime(config):
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    # Use the same attention path in the no-grad and gradient passes.
    torch.backends.mha.set_fastpath_enabled(False)
    if config["device"] == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable on this Slurm node")
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return torch.device(config["device"])


def fit(config, estimate):
    started = time.perf_counter()
    device = configure_runtime(config)
    length, nmax = config["length"], config["nmax"]
    arch, width = config["arch"], config["width"]
    channels = nmax + 1
    coupling = PHASES[config["phase"]]
    model = build_model(arch, length, nmax, width).to(device).eval()
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if parameters != estimate["parameters"]:
        raise RuntimeError(f"counted {parameters} trainable parameters, expected {estimate['parameters']}")

    sector = FixedSector(length, nmax, coupling)
    if len(sector.basis) != estimate["dimension"]:
        raise RuntimeError("enumerated sector does not match the independent counting formula")
    ground, residual = sector.ground_state()
    reference = dict(sector.observables(ground), dimension=len(ground), residual=residual)
    if length == 6:
        legacy = next(reference_ed.sector(length, length, nmax, [coupling]))
        for key in ("energy", "g1", "block_variance"):
            np.testing.assert_allclose(reference[key], legacy[key], atol=1e-9, rtol=0)
        reference["legacy_observables_checked"] = True
    reference_seconds = time.perf_counter() - started

    basis = torch.from_numpy(sector.basis).to(device=device, dtype=torch.long)
    chunks = basis.split(config["chunk_size"])
    logref = torch.from_numpy(np.log(ground)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], foreach=False)
    step_flops = estimate["estimated_flops_per_step"]
    steps_allowed = min(config["max_steps"], config["max_flops"] // step_flops)
    checkpoints = {0, *[int(np.ceil(fraction * steps_allowed)) for fraction in CHECKPOINT_FRACTIONS]}
    history, best_state, best_logits = [], None, None
    best, tight_step, gate_step = None, None, None
    stop = "flop_budget" if steps_allowed < config["max_steps"] else "step_budget"
    initial_translation = translation_error(model, basis, channels)
    fit_started = time.perf_counter()
    sanity_seconds = 0.0
    reflection_invariant = arch in ("DihedralConv1D", GJ_DIHEDRAL, GUTZWILLER_JASTROW, TWO_BODY)
    if reflection_invariant or arch == TRANSLATION_CONV:
        initial_reflection = ring_symmetry_error(model, basis, channels, reflected=True)
    for step in range(steps_allowed + 1):
        logits = log_amplitudes(model, chunks, channels)
        log_fidelity, gradient, _ = fidelity_terms(logits, logref)
        if step in checkpoints:
            if step == 0 and length == 6:
                check_fidelity(logits, logref)
            raw = -torch.expm1(log_fidelity).item()
            if not np.isfinite(raw) or raw < -1e-12:
                raise RuntimeError(f"invalid infidelity at step {step} ({raw})")
            score = {"step": step, "infidelity": max(0.0, raw), "training_flops_estimate": step * step_flops}
            history.append(score)
            print(f"step={step} infidelity={score['infidelity']:.8g}", flush=True)
            if best is None or score["infidelity"] < best["infidelity"]:
                best = score
                best_logits = logits
                best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            if score["infidelity"] <= GATE and gate_step is None:
                gate_step = step
            if score["infidelity"] <= TIGHT_TARGET:
                tight_step = step
                stop = "tight_target"
                break
        if step == steps_allowed:
            break
        optimizer.zero_grad(set_to_none=True)
        for states, derivative in zip(chunks, gradient.split(config["chunk_size"])):
            output = model(one_hot(states, channels))
            output.backward(derivative.to(output.dtype))
        if step == 0 and length == 6:
            check_started = time.perf_counter()
            check_chunk_gradients(model, chunks, channels, logref)
            sanity_seconds = time.perf_counter() - check_started
            reference["chunk_gradient_checked"] = True
        optimizer.step()

    training_seconds = time.perf_counter() - fit_started
    model.load_state_dict(best_state)
    best_translation = translation_error(model, basis, channels)
    if (reflection_invariant or arch in ("InvariantConv1D", TRANSLATION_CONV)) and max(
        initial_translation, best_translation
    ) > 1e-5:
        raise RuntimeError("the invariant model has an unexpected cyclic translation error")
    _, _, psi = fidelity_terms(best_logits, logref)
    unused = channels**2 if arch == "JastrowNet" else 0
    if arch == "JastrowNet":
        occupations_pair_present = np.add.outer(np.arange(channels), np.arange(channels)) <= length
        unused += (length // 2) * np.count_nonzero(~occupations_pair_present)
    result = {
        "u_phys_over_t": coupling, "legacy_u_code": coupling / 2, "reference": reference,
        "best_observables": sector.observables(psi.cpu().numpy()),
        "checkpoints": history, "best": best, "final": history[-1],
        "first_default_crossing_step": gate_step, "first_tight_crossing_step": tight_step,
        "termination": stop,
        "translation_max_abs_logdiff": {"initial": initial_translation, "best": best_translation},
        "parameters": {"allocated_trainable": parameters, "structurally_used": parameters - int(unused),
                       "unused": int(unused), "global_log_amplitude_shift_is_gauge": True},
        "timing": {"setup_and_reference_seconds": reference_seconds,
                   "fit_seconds_including_sanity": training_seconds, "gradient_sanity_seconds": sanity_seconds},
        "runtime": {"torch": str(torch.__version__), "numpy": np.__version__, "scipy": scipy.__version__,
                    "cuda": torch.version.cuda, "device": str(device), "job_id": os.environ["SLURM_JOB_ID"],
                    "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
        "cost": dict(estimate, extra_terminal_score_flops_estimate=estimate["estimated_flops_per_score"]),
    }
    if reflection_invariant or arch == TRANSLATION_CONV:
        best_reflection = ring_symmetry_error(model, basis, channels, reflected=True)
        if reflection_invariant and max(initial_reflection, best_reflection) > 1e-5:
            raise RuntimeError("the reflection-invariant model has an unexpected reflection error")
        result["reflection_max_abs_logdiff"] = {"initial": initial_reflection, "best": best_reflection}
    return result, best_state
