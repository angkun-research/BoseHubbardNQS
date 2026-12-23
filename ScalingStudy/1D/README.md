# 1D Bose–Hubbard capacity scaling

We compare the MPS bond dimension and neural-network parameter count needed
to match ground-state energy and one-body correlations on periodic rings.
The calculations use zero temperature, unit filling, and inclusive onsite
cutoff `Nmax=6`. The superfluid, BKT, and deep-Mott cases use $U/t=2$, $3.275$,
and $8$, respectively. Here $U$ multiplies $n_i(n_i-1)/2$. The legacy 1D VMC
code takes $U/2$.

[Critical behavior](../../docs/site/critical-behavior.md) · [Next experiments](#next-experiments)

## Accuracy criteria

The exact-diagonalization (ED) screen requires median squared infidelity
$1-F\le10^{-3}$ over three seeds in each phase at $L=8$ and $10$. Sampled VMC
uses energy per site and one-body correlations against a verified DMRG
reference. The tolerances are $10^{-3}t$ for energy per site and
$0.05|G_{1,\mathrm{ref}}(r)|+5\times10^{-4}$ for $G_1(r)$.

| Phase | Required distances in the current VMC test |
| --- | --- |
| Superfluid and BKT | $r=L/4,L/2$ |
| Deep Mott | $r=1,2,3$ |

A checkpoint qualifies when both independent frozen evaluations have
simultaneous 95% intervals inside the tolerances after accounting for
reference uncertainty. The original Mott half-ring
measurement is retained as a decay diagnostic.
[Target implementation](vmc_targets.py)

## Hybrid capacity scaling

Updated December 22, 2026. Each cell gives the **smallest observed passing
parameter count (CNN width)** for Gutzwiller–Jastrow × DihedralConv1D
(GJ × CNN). These are upper bounds under the tested training budgets.

| Sites | Superfluid ($U/t=2$) | BKT ($U/t=3.275$) | Deep Mott ($U/t=8$) |
| ---: | ---: | ---: | ---: |
| 16 | 47 (1) | 47 (1) | 193 (3) |
| 24 | 51 (1) | 51 (1) | 306 (4) |
| 32 | 55 (1) | 116 (2) | 443 (5) |
| 48 | 63 (1) | 124 (2) | 451 (5) |
| 64 | 71 (1) | 132 (2) | 459 (5) |

**Superfluid and BKT.** The listed passes used 1,024 stochastic
reconfiguration (SR) updates from a fresh start.

**Deep Mott.** Every listed pass used 2,048 total updates. After 1,024
updates, training continued from saved weights for 1,024 more with
fresh chains, learning rate 0.01 and ridge 0.001. These results count toward the
continuation budget only and are excluded from cold-start capacity.

At $L=48$, ten additional width-5 runs under the same 2,048-update protocol
lowered the observed upper bound from 608 parameters (width 6) to
**451 (width 5)**. With two independent
evaluations per final checkpoint, six new seeds passed (1201, 1203, 1206,
1207, 1208, 1210) and four remained unresolved (1202, 1204, 1205, 1209).
Including the earlier unresolved run (seed 707), 6 of 11 seeds passed
and 5 remained unresolved, with no misses or numerical failures.

Width 5 had at least one passing seed at each of $L=32,48,64$. We tested
more seeds at $L=48$, so these results do not establish that the minimum
width has plateaued. Width 4 at $L=48$ and widths 3 and 4 at
$L=64$ remain unresolved. At $L=16$, widths 1 and 2 did not qualify for
larger trials.

For the [hybrid model](ed_fit.py) at this occupation cutoff, the
[parameter count](ed_protocol.py) separates into two terms.

$$
P(L,w)=\underbrace{L/2+1}_{\mathrm{GJ}}+
\underbrace{12w^2+25w+1}_{\mathrm{CNN}}.
$$

At fixed width, the parameter count grows only through the Jastrow coefficients.

## Verified NQS results

Each entry gives the largest passing ring and the smallest parameter count
observed to pass there through December 22, 2026, excluding the matched controls below.
The passing counts are upper bounds under the tested training budgets.

| Model | Superfluid | BKT | Deep Mott |
| --- | --- | --- | --- |
| FCNet | $L=32$, 239,625 | $L=16$, 4,005 | No verified pass |
| Plain Conv1D | $L=64$, 239,609 | $L=48$, 236,881 | No verified pass |
| Translation-only Conv1D | $L=32$, 1,002 | $L=32$, 30,292 | $L=64$, 14,430 |
| DihedralConv1D | $L=48$, 60,551 | $L=32$, 30,038 | $L=64$, 14,723 |
| Generalized two-body Jastrow | $L=48$, 679 | No verified pass | No verified pass |
| Gutzwiller–Jastrow × DihedralConv1D | $L=64$, 71 | $L=64$, 132 | $L=64$, 459 |

The width-12 hybrid passed at all tested sizes in all three phases. Its
deep-Mott passes at all five sizes used 2,048 total SR updates with a
weight-only continuation. DihedralConv1D
missed $G_1(32)$ at $L=64$ in both gapless phases.

## Translation and reflection controls

At 999,167 parameters, TranslationConv1D missed $G_1(L/2)$ at BKT
$L=48,64$ and superfluid $L=64$. Superfluid $L=48$ remained unresolved
after longer evaluations.

The matched $L=48$ controls changed the last convolution's
dilation from 4 to 7, expanding local coverage from 15 to 21 sites.

| Phase | Model | Parameters | 15 sites | 21 sites |
| --- | --- | ---: | --- | --- |
| Superfluid | TranslationConv1D | 60,075 | Unresolved | Pass |
| Superfluid | DihedralConv1D | 60,551 | Pass | Pass |
| BKT | TranslationConv1D | 60,075 | Miss | Pass |
| BKT | DihedralConv1D | 60,551 | Miss | Pass |

Both BKT models missed $G_1(24)$ at dilation 4 and passed at dilation 7.
These diagnostics suggest sensitivity to local coverage.
They do not establish a general advantage for either symmetry group.

## Standalone Gutzwiller–Jastrow

The fixed-number condensate includes onsite Gutzwiller, distance-resolved
Jastrow, and isolated-defect terms. In exact-energy fits it passed in the
superfluid at $L=8$ and narrowly missed the energy tolerance at $L=10$.
In BKT and deep Mott, the energy missed even at $L=4$.

In VMC, standalone GJ missed the energy target at all five sizes in both
BKT and deep Mott. In the superfluid, both correlations passed at every
size, but energy missed at $L=24,32,48,64$ and remained unresolved at
$L=16$. Under the tested budgets, **GJ × CNN at width 1 passed all five
superfluid cases**, including the energy target. At BKT, width 1 passed
at $L=16,24$ and was unresolved at $L=32,48,64$, where width 2 passed.
In deep Mott, width 1 did not qualify at $L=16$ for larger trials.

**Even at width 1, the CNN adds more parameters than standalone GJ has
at every size tested.** Width 1 means one feature channel per orientation
in each of three convolutional layers. With `Nmax=6`, the layers have
22, 7 and 7 parameters, and the linear readout adds 2, for **38 allocated
parameters** independent of $L$. This includes the readout bias, which
only shifts all log amplitudes by a constant. GJ has $L/2+1$ coefficients, so adding
the CNN raises the count from 9 to 47 at $L=16$ and from 33 to 71 at $L=64$.

## Generalized two-body Jastrow

**GJ × CNN passed all 15 phase–size comparisons. Generalized two-body
Jastrow passed four**, all in the superfluid. It missed the BKT criteria at
every size despite having more allocated parameters than the passing hybrid.
This makes it insufficient as a replacement across the three phases under
the tested training protocol.

The [two-body model](ed_fit.py) learns seven onsite values and a symmetric
table of 28 unordered occupation pairs per nonzero ring distance. Each
unordered site pair contributes once. The full-range model allocates
$7+28\lfloor L/2\rfloor$ parameters before accounting for gauge freedoms.
The onsite values start at $-\tfrac12\log(n!)$ and the pair tables start
at zero. There is no width to tune.

| Sites | Parameters | Superfluid | BKT | Deep Mott |
| ---: | ---: | --- | --- | --- |
| 16 | 231 | Pass | Miss | Miss |
| 24 | 343 | Pass | Miss | Miss |
| 32 | 455 | Pass | Miss | Unresolved |
| 48 | 679 | Pass | Miss | Numerical failure |
| 64 | 903 | Miss | Miss | Numerical failure |

The comparison used the same references, observable tolerances and SR
update budgets as the hybrid. The archived Mott controls used width 12.
The narrower passing hybrids are reported in the capacity table above.
At $L=8$ and $10$, the diagnostic ED fits cleared the $10^{-3}$ infidelity
threshold only in the superfluid. They did not establish formal ED
qualification. The VMC comparison proceeded as a diagnostic.

Eight cases missed the VMC criteria. The $L=32$ Mott evaluations were
inconclusive. At $L=48,64$, all three Mott continuation attempts per size
failed numerically at update 2, leaving no 2,048-update score. These
failures cannot establish a limit on the model's expressive power.

## MPS baseline

The DMRG truncation cutoff is $10^{-12}$ and the maximum allowed bond
dimension is $1{,}024$. Smaller caps test how much capacity is sufficient.
The brackets give a tested failing lower bond cap and a passing upper cap
for each size. The gapless columns retain the earlier sweep-stability
results. The Mott column uses $r=1,2,3$ from the December rescore.

| Sites | Superfluid | BKT | Deep Mott |
| ---: | ---: | ---: | ---: |
| 16 | (20, 24] | (20, 24] | (8, 12] |
| 24 | (24, 28] | (28, 32] | (12, 16] |
| 32 | (28, 32] | (28, 32] | (16, 20] |
| 48 | (32, 40] | (32, 40] | (18, 20] |
| 64 | (32, 40] | (40, 44] | (16, 20] |

At $L=32,64$, Mott cap 20 passed the fixed-cap stability check when
repeated with 84 sweeps. Relative to 42 sweeps, the absolute energy shifts
per site were $1.04\times10^{-9}t$ and $6.58\times10^{-10}t$, respectively.
The largest shifts in the required correlations were $1.27\times10^{-7}$
and $2.31\times10^{-8}$. Neither run met the solver's internal sweep
convergence criterion. The upper caps here reflect observable stability.

The gapless brackets allow
overlapping scaling trends through $L=48$, and the differing $L=64$ brackets
leave the asymptotic exponents unresolved.

## Next experiments

**Deferred — cross-phase weight comparison.** Fix the CNN width and ring
size, match the training protocol and use passing checkpoints in all three
phases. The exploratory width-12 comparison at $L=32$ used a Mott checkpoint
that missed the energy target. Agree on how to normalize and compare the
GJ and CNN weights before running the study. CNN features can also represent
short-range GJ effects, so raw weight totals alone cannot isolate each
component’s physical contribution.

## Implementation

[Models](ed_fit.py) · [Parameter counts](ed_protocol.py) ·
[Training](vmc_train.py) · [Frozen evaluation](vmc_evaluate.py) ·
[Scoring](vmc_targets.py) · [DMRG](../../CriticalBehavior/src/dmrg.jl)

Use [adaptive_vmc.py](adaptive_vmc.py) on a Slurm compute node. Start with
`python adaptive_vmc.py plan --help` for the required inputs. For a fit
at index $i$, run `train` at that index, then `eval` at indices $2i$ and
$2i+1$, then `report` against the same output directory. DMRG sweep rows
list $L$, physical $U/t$, onsite cutoff and bond cap, in that order.
Job launchers, manifests and detailed run notes stay local.
