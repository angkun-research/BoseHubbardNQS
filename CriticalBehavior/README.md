# Bose–Hubbard critical behavior

We study the zero-temperature superfluid–Mott transition at unit filling.
Both studies use hopping $t=1$ and onsite interaction $U n_i(n_i-1)/2$.

| Study | Transition | Main result |
| --- | --- | --- |
| [1D chains](1D/README.md) | Berezinskii–Kosterlitz–Thouless | Reanalysis of published ring data gives $U_c/t=3.27602$. |
| [2D square lattices](2D/README.md) | 3D XY | The scaled charge gaps on 5×5 and 6×6 tori cross at $U^*/t=16.833$. |

Each study includes its solver, analysis scripts and reproduction instructions.
Both use the same [Julia environment](Project.toml) with [pinned dependencies](Manifest.toml).
Run the commands from the corresponding study directory.

[Commit e22702e](https://github.com/angkun-research/BoseHubbardNQS/tree/e22702edf8e78a9a2ff23a713e4e81c46787025b/CriticalBehavior)
preserves the original measurements, sweep settings and cutoff comparisons.
