# BoseHubbardNQS

[![Documentation](https://img.shields.io/badge/documentation-online-blue)](https://angkun-research.github.io/BoseHubbardNQS/)

BoseHubbardNQS uses Julia to call Python and PyTorch to evaluate neural quantum
states for one- and two-dimensional Bose–Hubbard models on CPU or CUDA.

**[Documentation](https://angkun-research.github.io/BoseHubbardNQS/)**
— guides, API reference, examples, and benchmark results.

`nn_value` and `nn_values` evaluate single configurations and batches of
walkers through PythonCall in the Julia process. Julia can also launch 2D
training and measurement workflows in separate processes using the same
Python executable. The Python engine provides ED references, supervised
fitting, fixed-number sampling, energy gradients, stochastic reconfiguration
and observables.

- [Getting started](docs/site/getting-started.md)
- [1D model and examples](docs/site/model-1d.md)
- [2D model and examples](docs/site/model-2d.md)
- [Python workflows](docs/site/python.md) and [API](docs/site/api/python.md)
- [Julia interface](docs/site/julia.md) and [API](docs/site/api/julia.md)
- [Batching and CUDA](docs/site/batching.md)
- [Physics and conventions](docs/site/physics.md)
- [Benchmarks and limitations](docs/site/benchmarks.md)
- [1D and 2D critical behavior results](docs/site/critical-behavior.md) · [Solvers and reproduction](CriticalBehavior/README.md)
- [1D MPS and NQS capacity scaling](ScalingStudy/1D/README.md)
- [Documentation website build and GitHub Pages](docs/site/development.md)

## Start small

The setup requires `julia` and `python3` on your `PATH` and Python's `venv`
module. Run these commands from the repository root.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./julia-local -e 'using Pkg; Pkg.instantiate()'
```

The `./julia-local` launcher runs `julia --project=.` and tells PythonCall to use
the checkout's `.venv/bin/python`.

Create a four-site checkpoint with the Python training script to try scalar
and batched inference from Julia.

```bash
.venv/bin/python pythonTest/TrainVMCstates.py \
  --arch FCNet --L 4 --Ntot 4 --Nmax 4 --epochs 20 \
  --device cpu --ed-reference --output data/example-1d.pt
```

The short run creates a four-site demonstration checkpoint with `Nmax=4`.
CUDA requires a compatible PyTorch build and driver.

From the repository root, open an interactive Julia session to evaluate the
checkpoint.

```bash
./julia-local
```

```julia
using BoseHubbardNQS

model = load_nn("data/example-1d.pt")
logpsi = nn_value(model, [1, 1, 1, 1])

# Each column is one configuration.
configs = hcat([1, 1, 1, 1], [0, 2, 1, 1])
logpsi_batch = nn_values(model, configs)
```

`load_nn` defaults to CPU. Pass `device="auto"` to select CUDA when available
to PyTorch and CPU otherwise. An explicit unavailable CUDA request raises an
error. Both calls return **unnormalized real log amplitudes** as `Float64`
values. The batch matrix has shape `(sites, walkers)` and results preserve
column order.

### 1D training defaults

For every architecture, `TrainEDstates.py` and `TrainVMCstates.py` default to
a periodic four-site chain with `Ntot=L`. Set the physical ratio directly with
**`--U-over-t 3.275`**. This unit-filling BKT reference is the default.
Both trainers convert the ratio to the coefficient of $n(n-1)$ automatically.

Older commands using `--U` still specify $U_{\rm model}/2$. Use only one
interaction flag. At `--t 0`, the ratio is undefined, so specify `--U`.
Both values are recorded in new checkpoints under `extra.settings`.

### Gutzwiller–Jastrow × CNN

The [1D scaling study](ScalingStudy/1D/README.md) uses the same three-layer CNN
with dilations 1, 2 and 4. The example below uses width 6 for demonstration.
The study reports passing checkpoints at smaller widths.

`GJDihedralConv1D` requires even $L \ge 4$ and defaults to CNN width 6.
It enforces ring symmetry even with `--no-pbc`, which can bias open-chain results.
Use dense ED only for small sectors. The 16-site VMC run is a demonstration.
If you already have `data/gj_cnn_BKT_L16.pt`, run `./julia-local example/GJCNN.jl`
directly. Checkpoints are excluded from Git.

```bash
.venv/bin/python pythonTest/test_gj_cnn.py
.venv/bin/python pythonTest/TrainEDstates.py \
  --arch GJDihedralConv1D --hidden_dim 6 --L 8 --Ntot 8 --Nmax 4 --U-over-t 3.275 \
  --epochs 1000 --device cpu --output data/gj_cnn_BKT_ED_L8.pt
.venv/bin/python pythonTest/TrainVMCstates.py \
  --arch GJDihedralConv1D --hidden_dim 6 --L 16 --Ntot 16 --Nmax 6 --U-over-t 3.275 \
  --epochs 256 --lr 0.025 --tau 0.1 --n_walkers 128 --n_steps 4 \
  --burnin_steps 8 --device cpu --output data/gj_cnn_BKT_L16.pt
./julia-local example/GJCNN.jl
```

Choose a distinct `--output` for each run you want to keep. Reusing a path
overwrites it. Both trainers save the model dimensions and training settings.
Julia reads the dimensions from each checkpoint.

```julia
using BoseHubbardNQS
ed = load_nn("data/gj_cnn_BKT_ED_L8.pt")
vmc = load_nn("data/gj_cnn_BKT_L16.pt")
nn_value(ed, ones(Int, 8))
nn_value(vmc, ones(Int, 16))
```

## Two-dimensional models

Run a small 2D workflow from Julia using the same launcher.

```bash
./julia-local example/integration_2d.jl
```

The example calls `train_ed_2d` to fit a model, loads the resulting checkpoint
with `load_nn_2d`, and runs measurements with `evaluate_2d`.

You can also train a 2D checkpoint with the Python CLI and load it from Julia.

```bash
.venv/bin/python -B pythonTest/2D/train_ed.py \
  --arch GroupEquivariantConv2DNet --Lx 2 --Ly 3 --width 8 \
  --epochs 20 --device cpu --dtype float64 \
  --output outputs/docs-example/ed-2x3.pt
```

The Python CLI resolves `--output` relative to `pythonTest/2D/` and requires a
fresh output path for each run. Julia loads relative checkpoint paths from the
current working directory. From a `./julia-local` session opened at the
repository root, load the checkpoint.

```julia
using BoseHubbardNQS

model2d = load_nn_2d("pythonTest/2D/outputs/docs-example/ed-2x3.pt")
sigma = [1, 1, 1, 1, 1, 1]
logpsi2d = nn_value(model2d, sigma)
values2d = nn_values(model2d, hcat(sigma, [0, 2, 1, 1, 1, 1]))
```

`NQS2D` retains the saved geometry, dtype, architecture and physical metadata.
The `train_ed_2d`, `train_vmc_2d` and `evaluate_2d` wrappers return Julia
dictionaries with reports and output paths. To load a checkpoint from a
training result, call `load_nn_2d(result["paths"]["checkpoint"])`.
[Julia workflow options and paths](docs/site/api/julia.md)

The 2D families are FCNet, JastrowNet, Conv2DNet, RBMNet, TransformerNet,
Conv2DTransformerNet and GroupEquivariantConv2DNet. The GCNN uses D4-tied local
filters: squares have D4 symmetry and rectangles have D2 lattice symmetry.
Both axes must be periodic for GCNN. The 1D ED and VMC trainers support
FCNet, JastrowNet, Conv1DNet, RBMNet and GJDihedralConv1D.

## Important conventions

- The legacy 1D `--U` option uses `U*n*(n-1)`; 2D uses `U*n*(n-1)/2`. Match interactions with
  `U_1D = U_2D/2`. Device selection and loading do not convert this convention.
- The occupation cutoff is inclusive. Sampling preserves `Ntot`; raw inference
  has no number projection. Normalize over a specified sector, not per batch.
- 2D physical order is `i=y*Lx+x`; flatten Julia `(Lx,Ly)` images with `vec`.
- Short periodic axes have different historical 1D/2D bond conventions; use
  open chains or periodic lengths at least three for parity checks.
- Checkpoints contain inference weights and metadata, not complete optimizer,
  walker and RNG state for exact training resume.

## Validation and retained evidence

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -B -m unittest discover -s pythonTest/2D/tests
.venv/bin/python -B -m unittest discover -s tests
./julia-local test/runtests.jl
```

GitHub CI runs the Julia end-to-end bridge checks in `test/` and the Python
bridge checks in `tests/` on CPU with generated small checkpoints. Set
`BHNQS_TEST_CUDA=1` for optional GPU bridge checks on a CUDA-capable machine.
The website build has its own lightweight Python environment.

The [1D benchmark report](docs/VMC_BENCHMARKS.md) and
[completed GCNN study](pythonTest/2D/docs/GCNN_STUDY.md) distinguish exact
fidelity from sampled energies. The 3x4 GCNN fit misses the recorded working
criterion; 4x4/5x5 exact fidelity and ground-state convergence remain unverified.

**Raw data policy.** Keep raw samples, simulation chains, checkpoints and
run snapshots in an ignored `data/` directory or external storage. Prefer
compact summaries and the code needed to reproduce them. Before staging
any raw data, document its source, size, redistribution rights and why a
summary or regeneration script is insufficient. Get explicit maintainer
approval for the specific files before adding them to Git.

The original ITensor/Julia reference examples remain under `example/`; their
hardcoded historical checkpoint dimensions may differ from current training
examples. Use the metadata-based loaders for new work.
