# 1D Bose–Hubbard transition

We study the zero-temperature superfluid–Mott transition at unit filling on
1D chains and rings. [Study overview](../README.md)

We set $t=1$ and write the onsite
interaction as $U n_i(n_i-1)/2$. The original 1D Python examples use $U/2$.

## 1D BKT transition

Our reanalysis of published block-number variances gives **$U_c/t=3.27602$**.
We use the data of
[Thamm et al.](https://doi.org/10.1103/4xdz-5vq7) on periodic rings of 96 and
128 sites with $n_{\max}=6$. Their estimate is $3.275(2)$. Our fit extracts
the Luttinger parameter from each ring and interpolates the BKT flow invariant
to $\zeta=1$. Changing the ring pair and fit windows gives 3.27399–3.27617.
This range measures sensitivity to the analysis choices.

| Quantity | Estimate | BKT prediction | Source |
| --- | ---: | ---: | --- |
| Limiting Luttinger parameter | 1.9972 | 2 | Published rings with at least 48 sites |
| One-body exponent $\eta$ | 0.250–0.252 | 1/4 | Independent 16–64 site rings with the leading log correction |
| Dynamical exponent $z$ | 1.0011 | 1 | Independent open-chain charge gaps through 256 sites |
| Essential exponent $\sigma$ | 0.52 | 1/2 | Continuation of the published Mott-side flows |

On eight sites our DMRG and exact diagonalization (ED) energies agree within
$1.1\times10^{-10}t$. Independent crossings on rings of 24–64 sites span 3.260–3.275.
Sensitivity of the Luttinger parameter to bond dimension at 64 sites limits
the precision of these estimates. Some 48- and 64-site runs reached the 28-sweep limit before satisfying the energy convergence test.

## Reproduce the analysis

Run both blocks as one Bash script from this directory with Python 3.11+, NumPy, SciPy and Matplotlib.
Use a compute allocation for solver runs. Keep the same scratch directory
throughout. The first step reproduces the published-data fit independently
of the Julia calculations.

```bash
set -e
work_dir=$(mktemp -d)
curl -fsSL https://codeload.github.com/DelMaestroGroup/papers-code-BKTFlowBoseHubbard/zip/009358b5c115ff2ec7bc6e89245ae7ddd2db7e78 -o "$work_dir/published-source.zip"
printf '%s  %s\n' a77532354d152c544565a513ec1e8ddd49ab8840d1a0f95cd4c1ce89c1a16e6f \
  "$work_dir/published-source.zip" | sha256sum -c -
python3 reproduce.py "$work_dir/published-source.zip" "$work_dir/reproduction"
```

For the independent exponent fits, use Julia 1.11 and the pinned environment.
The defaults are `BHNQS_DMRG_SEED=123` and `BHNQS_DMRG_MAX_SWEEPS=28`.
The loop covers the critical rings and the open-chain charge gaps. Each
solver invocation can run separately with its own output file.

```bash
julia --project=.. -e 'using Pkg; Pkg.instantiate()'
for L in 8 12 16 24 32 48 64; do
  chi=256
  if (( L == 8 )); then chi=128; elif (( L >= 32 )); then chi=384; fi
  julia --project=.. --threads=1 dmrg.jl "$L" 3.275 6 periodic "$chi" correlations "$work_dir/ring-$L.toml"
done
for L in 32 64 128 256; do
  chi=192
  if (( L == 256 )); then chi=288; fi
  julia --project=.. --threads=1 dmrg.jl "$L" 3.275 6 open "$chi" gap "$work_dir/chain-$L.toml"
done
python3 ed.py 8 6 "$work_dir/ed-L8-n6.json" 3.275
python3 analyze.py "$work_dir" "$work_dir/independent" --published-archive "$work_dir/published-source.zip"
```

To recover the independent crossing range, repeat the periodic calculations
at $U/t=3.24$ and $3.31$ for $L=24,32,48,64$ with the same bond caps.
Use distinct filenames for each coupling and rerun `analyze.py`.
