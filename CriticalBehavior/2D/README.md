# Square-lattice Bose–Hubbard transition

At unit filling on periodic squares, the zero-temperature transition belongs
to the 3D XY universality class. We use hopping $t=1$, interaction
$U n_i(n_i-1)/2$ and occupations from zero through four.
[1D study](../1D/README.md) · [Study overview](../README.md)

## Finite-size results

The scaled charge gaps for the 5×5 and 6×6 tori cross at **$U^*/t=16.833$**
with $z=1$. This is 0.54% above the [QMC benchmark](https://doi.org/10.1103/PhysRevLett.110.170403).
Increasing the 6×6 bond cap from 512 to 1024 shifted the crossing from
16.899 to 16.833. This sensitivity limits the precision of the estimate.

| Quantity | Finite-size DMRG | Reference |
| --- | ---: | ---: |
| Scaled-gap crossing | 16.833 | 16.7424(1) |
| Correlation-length exponent from crossing slopes | 0.721 | 0.671718(23) |
| Dynamical exponent from the gap ratio | 1.052 | 1 |
| Anomalous dimension from midpoint correlations | −0.078 to 0.028 | 0.03816(2) |

The gap ratio uses the published critical coupling. The 4×4 and 6×6
midpoint estimates depend strongly on direction, leaving the anomalous
dimension unresolved. [3D XY exponents](https://doi.org/10.1103/1d4g-483z)

## Reproduce the analysis

For $N=L^2$, compute the charge gap
$\Delta_c=E_0(N+1)+E_0(N-1)-2E_0(N)$.
Following [Capogrosso-Sansone et al., Fig. 2](https://arxiv.org/abs/0710.2703),
fit $L\Delta_c/t$ against $t/U$ and intersect the fitted lines.

Run the blocks as one Bash script from this directory on compute resources with Julia 1.11, Python
3.11+, NumPy, SciPy and Matplotlib. Use a fresh scratch directory per study.
Each sector has a separate checkpoint. Start with the 3×3 ED comparison.

```bash
julia --project=.. -e 'using Pkg; Pkg.instantiate()'
set -e
work_dir=$(mktemp -d)
solve_sectors() {
  local L=$1 U=$2 stages=$3 offset
  for offset in -1 0 1; do
    julia --project=.. --threads=1 staged_dmrg.jl "$L" "$U" 4 "$offset" 123 "$stages" \
      "$work_dir/L$L-U$U-sector$offset" || return 1
  done
}
solve_sectors 3 16.7424 32:2,128:4,256:4
python3 validate_ed.py "$work_dir/ed.json"
python3 analyze.py "$work_dir" "$work_dir/check"
```

Inspect `ed_comparison` in `check.json`. To reproduce the historical DMRG
crossing, use the following schedules in the same shell. The full scan
requires substantially more resources than the ED check.

```bash
for U in 16.60 16.7424 16.90 17.10; do
  solve_sectors 4 "$U" 32:1,64:1,128:2,256:3,384:6
  solve_sectors 5 "$U" 32:1,64:1,128:2,256:3,384:6,512:6
  solve_sectors 6 "$U" 32:1,64:1,128:2,256:3,384:6,512:6,768:4,1024:6
done
python3 gap_scaling.py "$work_dir" "$work_dir/gaps"
```
