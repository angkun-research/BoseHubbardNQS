# Runnable examples

Run these Julia scripts from the repository root after setting up the
[Python environment](getting-started.md#python-environment) and installing the
[Julia dependencies](getting-started.md#julia-environment). The `./julia-local`
launcher selects the checkout's `.venv/bin/python` for PythonCall. All three
scripts run on CPU.

## Batched Metropolis sampling

```bash
./julia-local example/batched_sampling.jl
```

Start here to see how a Julia sampler evaluates many walkers in one call to
`nn_values`. The script loads the bundled untrained eight-site FCNet with
`Nmax=4`. Each of the 32 walkers starts with one boson per site, and every valid
hop preserves the total of eight bosons. [Sampler source](https://github.com/angkun-research/BoseHubbardNQS/blob/main/example/batched_sampling.jl)

- Each column in the proposal matrix is one walker configuration.
  `copyto!` fills the same proposal matrix with the current occupations at the
  start of each step. Blocked hops keep their current configuration and are
  skipped at acceptance.
- One `nn_values` call evaluates all 32 columns. With `chunk_size=16`, PyTorch
  runs two forward passes of 16 columns and Julia receives one log amplitude
  per column in the original order. [Batch layout](batching.md#layout-and-return-values)
- The sampler keeps the current log amplitude for each walker. For a symmetric
  hop proposal, Metropolis accepts with probability
  $\min(1, \exp(2(f_{\mathrm{new}} - f_{\mathrm{current}})))$. The wavefunction
  normalization cancels in this ratio.

After 100 steps, the script prints the fraction of attempted hops accepted,
counting blocked hops as rejected attempts. It checks that each walker still
has eight bosons and prints the final occupations of the first four walkers
as an `8 × 4` matrix. To use a different eight-site 1D checkpoint with
`Nmax=4`, pass its path as the first argument.

## Batched sampling with a CLOCK cache

```bash
./julia-local example/cached_batched_sampling.jl
./julia-local example/cached_batched_sampling.jl 0
```

This script shares a Julia cache across walkers. It uses the same bundled
model, 32 walkers, 100 steps, and `chunk_size=16` as the batched sampler. An
exact occupation tuple identifies each stored log amplitude. Each step looks
up valid proposals, groups identical misses, and sends the distinct misses to
PyTorch in one call. All walkers that proposed the same configuration receive
its result. A step with zero misses stays in Julia.
[Cached sampler source](https://github.com/angkun-research/BoseHubbardNQS/blob/main/example/cached_batched_sampling.jl)

The first command allows up to 1,024 cache entries. The second sets
`max_entries=0`, which disables reuse across steps. It still skips blocked
hops and evaluates each distinct proposal once per step. The first argument
is the capacity. The optional second argument is the path to another
eight-site 1D checkpoint with `Nmax=4`. Changing the weights requires starting
with a fresh cache and recomputing the walkers' current log amplitudes.

### How CLOCK makes room

The dictionary maps configurations to slots in a ring. The cache fills as
new configurations are evaluated. Once it is full, the eviction pointer scans
the ring, clearing the reuse bit at each marked slot it passes. It replaces
the first unmarked entry and advances to the next slot.

In this three-slot trace, walkers propose `[A, D, D]` after the cache first
fills. Julia uses cached A and evaluates D once, then marks A before inserting
D. An asterisk marks a slot whose reuse bit is set.

| Event | Slots after event | Next slot to inspect | Effect |
| --- | --- | --- | --- |
| Fill the cache | `[A, B, C]` | 1 | New entries start unmarked. |
| Mark the hit on A | `[A*, B, C]` | 1 | Give A a second chance. |
| Insert D | `[A, D, C]` | 3 | Clear A's mark, skip it, and replace B. |
| Insert E | `[A, D, E]` | 1 | Replace C and wrap around. |
| Insert F | `[F, D, E]` | 2 | Replace A after its second chance. |

The script reports initialization separately from sampling. For comparing the
two runs, look at the configurations evaluated during sampling, the
Julia-to-Python calls, and the PyTorch forward passes. The cache also reports
its occupancy and eviction count. Batch shape can affect floating-point
rounding in the log amplitudes used by the acceptance test.
[Numerical agreement](batching.md#performance-and-numerical-agreement)

## End-to-end 2D integration

```bash
./julia-local example/integration_2d.jl
```

Use this script to follow a small workflow from training to measurement.
`train_ed_2d` fits a model for one epoch using an exact-diagonalization reference
on a `3 × 1` lattice with open boundaries, two bosons, and `Nmax=2`. Julia loads
the checkpoint with `load_nn_2d`, evaluates a single configuration and a batch
of two, and calls `evaluate_2d` for a short measurement. Training and measurement
run in child Python processes. Inference runs inside the Julia process through
PythonCall. [Integration script](https://github.com/angkun-research/BoseHubbardNQS/blob/main/example/integration_2d.jl)

The script prints checkpoint metadata, a scalar log amplitude, two batched log
amplitudes, and measurement output paths. Use a writable checkout so the script
can create its temporary directory under `pythonTest/2D/`. The checkpoint and
measurement files are cleaned up when the example finishes.
[Julia workflow API](api/julia.md)
