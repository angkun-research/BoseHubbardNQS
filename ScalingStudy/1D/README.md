# 1D Bose–Hubbard capacity scaling

We compare the MPS bond dimension and neural-network parameter count needed
to match ground-state energy and one-body correlations on periodic rings.
The calculations use zero temperature, unit filling, and inclusive onsite
cutoff `Nmax=6`. The superfluid, BKT, and deep-Mott cases use $U/t=2$, $3.275$,
and $8$, respectively. Here $U$ multiplies $n_i(n_i-1)/2$. The 1D trainers accept
the physical ratio directly via `--U-over-t`.

[Critical behavior](../../docs/site/critical-behavior.md) · [CNN ablations](#cnn-ablations)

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

**We retain the three-layer GJ × CNN as the reference architecture.**
At least one checkpoint passed at every tested size using width 1 for
superfluid and BKT and width 3 for deep Mott. The [model](../../pythonTest/NeuralNetworkClass.py)
combines a Gutzwiller–Jastrow factor with three size-3 circular convolutions
at dilations 1, 2 and 4. Its CNN covers 15 sites and shares weights across
reflections.

Each cell gives the **smallest observed passing parameter count (CNN width)**
through December 25, 2026. These are upper bounds under the tested budgets.
The search effort varied across sizes. A pass establishes feasibility at
that size, without establishing a minimum width or asymptotic scaling.

| Sites | Superfluid ($U/t=2$) | BKT ($U/t=3.275$) | Deep Mott ($U/t=8$) |
| ---: | ---: | ---: | ---: |
| 16 | 47 (1) | 47 (1) | 193 (3) |
| 24 | 51 (1) | 51 (1) | 197 (3) |
| 32 | 55 (1) | 55 (1) | 201 (3) |
| 48 | 63 (1) | 63 (1) | 209 (3) |
| 64 | 71 (1) | 71 (1) | 217 (3) |

The [allocated parameter count](ed_protocol.py) at `Nmax=6` is

$$
P(L,w)=\underbrace{L/2+1}_{\mathrm{GJ}}+
\underbrace{12w^2+25w+1}_{\mathrm{CNN}}.
$$

Only the Jastrow count grows with $L$ at fixed width. The passing
configurations above use $L/2+39$ parameters in the two gapless phases
and $L/2+185$ in deep Mott.

**Training budgets.** Superfluid and BKT used 1,024 stochastic
reconfiguration (SR) updates from a fresh start. Deep Mott used 1,024
updates followed by 1,024 more from saved weights with fresh chains,
learning rate 0.01 and ridge 0.001. Mott passes count toward the
continuation budget only.

### Follow-up seed trials

Each row reports ten additional seeds at the original evaluation length.
An unresolved interval overlaps an acceptance boundary. The table keeps
the longer BKT evaluation separate to avoid counting any seed twice.

| Phase | Sites | Width | Seeds | Pass | Miss | Unresolved |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| BKT | 32 | 1 | 2301–2310 | 6 | 2 | 2 |
| BKT | 48 | 1 | 2311–2320 | 4 | 2 | 4 |
| BKT | 64 | 1 | 2321–2330 | 0 | 4 | 6 |
| Deep Mott | 24 | 3 | 2501–2510 | 3 | 7 | 0 |
| Deep Mott | 32 | 3 | 2411–2420 | 1 | 8 | 1 |
| Deep Mott | 48 | 3 | 2421–2430 | 1 | 5 | 4 |
| Deep Mott | 64 | 3 | 2431–2440 | 3 | 2 | 5 |
| Deep Mott | 32 | 4 | 2401–2410 | 0 | 7 | 3 |
| Deep Mott | 48 | 4 | 2331–2340 | 2 | 1 | 7 |
| Deep Mott | 64 | 4 | 2341–2350 | 7 | 0 | 3 |
| Deep Mott | 48 | 5 | 1201–1210 | 6 | 0 | 4 |

**BKT at 64 sites.** We reevaluated the six unresolved width-1 checkpoints
with two fresh sampling streams and 16,384 measurement steps per chain
instead of 8,192. Seed 2324 passed and five remained unresolved. This
longer evaluation accounts for the 71-parameter entry above.

## Verified NQS results

Each entry gives the largest passing ring and the smallest parameter count
observed to pass there through December 25, 2026, excluding the matched controls below.
The passing counts are upper bounds under the tested training budgets.

| Model | Superfluid | BKT | Deep Mott |
| --- | --- | --- | --- |
| FCNet | $L=32$, 239,625 | $L=16$, 4,005 | No verified pass |
| Plain Conv1D | $L=64$, 239,609 | $L=48$, 236,881 | No verified pass |
| Translation-only Conv1D | $L=32$, 1,002 | $L=32$, 30,292 | $L=64$, 14,430 |
| DihedralConv1D | $L=48$, 60,551 | $L=32$, 30,038 | $L=64$, 14,723 |
| Generalized two-body Jastrow | $L=48$, 679 | No verified pass | No verified pass |
| Gutzwiller–Jastrow × DihedralConv1D | $L=64$, 71 | $L=64$, 71 | $L=64$, 217 |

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
superfluid cases**, including the energy target.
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

## CNN ablations

We jointly trained GJ and the CNN while varying depth, width and dilation.
All variants retain translation and reflection symmetry. These diagnostic
VMC runs used the same phase-specific training budgets and observable
criteria as above. The variants did not undergo separate ED qualification,
so their results are excluded from the main capacity table.

### One convolutional layer

Each of the $w$ filters acts on a site and its two neighbors before
SiLU activation and averaging over positions and orientations. The CNN
adds $23w+1$ parameters, giving $L/2+23w+2$ in total. At width 1, all
50 superfluid trials passed. At BKT, the pass count fell with ring size.

| Sites | Total parameters | Superfluid passes | BKT passes | BKT misses | BKT unresolved |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 33 | 10 | 9 | 0 | 1 |
| 24 | 37 | 10 | 7 | 0 | 3 |
| 32 | 41 | 10 | 4 | 1 | 5 |
| 48 | 49 | 10 | 2 | 4 | 4 |
| 64 | 57 | 10 | 0 | 4 | 6 |

Each phase and size used seeds 2301–2310. At BKT, 22 of 50 passed,
9 missed and 19 remained unresolved. All definitive misses involved
energy. The six unresolved one-layer runs at 64 sites are distinct
from the three-layer checkpoints reevaluated above.

**Deep Mott at 32 sites.** We tested widths 3, 6, 12 and 24 (87, 156,
294 and 570 total parameters) with the same ten seeds per width. All
40 trials missed the energy target in both evaluations. Without a
passing width, we stopped the one-layer Mott search at 32 sites.
The three-layer model passed with 201 parameters. Increasing width
alone did not recover that accuracy under this protocol. This comparison
cannot separate the effects of depth, spatial range and optimization.

### Matched BKT pilot at 32 sites

Entries show total parameters and passes out of two seeds (2301 and 2302).
The one-layer width-1 trials are already included in the table above.

| Dilations | Sites covered | Width 1 | Width 2 |
| --- | ---: | ---: | ---: |
| 1 | 3 | 41 (1/2) | 64 (2/2) |
| 1, 2 | 7 | 48 (2/2) | 90 (2/2) |
| 1, 1, 1 | 7 | 55 (1/2) | 116 (2/2) |
| 1, 2, 4 (reference) | 15 | 55 (0/2) | 116 (2/2) |

At width 1, the one-layer and undilated three-layer variants each had
one unresolved trial. The reference had one miss and one unresolved
trial in this pair, but passed for six of the full ten seeds. Two seeds
alone provide little evidence for ranking the architectures.

## Implementation

[Models](ed_fit.py) · [Parameter counts](ed_protocol.py) ·
[Training](vmc_train.py) · [Frozen evaluation](vmc_evaluate.py) ·
[Scoring](vmc_targets.py) · [DMRG](../../CriticalBehavior/1D/dmrg.jl)

Use [adaptive_vmc.py](adaptive_vmc.py) on a Slurm compute node. Start with
`python adaptive_vmc.py plan --help` for the required inputs. For a fit
at index $i$, run `train` at that index, then `eval` at indices $2i$ and
$2i+1$, then `report` against the same output directory. DMRG sweep rows
list $L$, physical $U/t$, onsite cutoff and bond cap, in that order.
Job launchers, manifests and detailed run notes stay local.

For strict ED retests, use the source revision recorded with the original
run. The move to `CriticalBehavior/1D` changed the import in `ed_fit.py`
and therefore its source hash. Replay requires matching numerical source hashes.
