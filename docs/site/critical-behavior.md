# Bose–Hubbard critical behavior

Superfluid–Mott transitions at zero temperature and unit filling. Here $U$
multiplies $n_i(n_i-1)/2$, and the legacy 1D code takes $U/2$.
[Interaction conventions](physics.md)

## 1D BKT transition

**$U_c/t=3.27602$** from a BKT flow fit to the published $L=96,128$
DMRG rings, compared with **$3.275(2)$** in the original analysis.
[Thamm et al.](https://doi.org/10.1103/4xdz-5vq7)

![BKT flow invariant versus interaction for three pairs of ring sizes, crossing the critical value 1 near U/t = 3.276](assets/critical-behavior/bkt-crossing.png)

| Quantity | Numerical estimate | Critical prediction |
| --- | --- | --- |
| Luttinger parameter $K$ | $1.9972$ from published rings with $L\ge48$ | $2$ |
| One-body exponent $\eta$ | $0.250$–$0.252$ on independent rings with $L=16$–$64$, including the leading logarithmic correction | $1/4$ |
| Dynamical exponent $z$ | $1.0011$ from independent open-chain charge gaps through $L=256$ | $1$ |
| Essential exponent $\sigma$ in $\ln\xi\propto(U-U_c)^{-\sigma}$ | $0.52$ from continuing the published Mott-side RG flow | $1/2$ |

Varying the fit windows and ring sizes gives $U_c/t=3.27399$–$3.27617$.
Independent crossings on smaller rings drift with MPS bond dimension.
[Full results and figures](https://github.com/angkun-research/BoseHubbardNQS/blob/main/CriticalBehavior/RESULTS.md) ·
[Reproduce the analysis](https://github.com/angkun-research/BoseHubbardNQS/tree/main/CriticalBehavior#reproduce-the-analysis)

## 2D transition in the 3D XY class

**$U^*/t=16.833$** where the $5\times5$ and $6\times6$ scaled charge-gap
curves $L\Delta_c/t$ intersect at fixed $z=1$. The largest torus uses
$\chi=1024$. The published critical coupling is **$U_c/t=16.7424(1)$**.
[Bose–Hubbard QMC](https://doi.org/10.1103/PhysRevLett.110.170403)

![Scaled charge gaps on 4×4, 5×5, and 6×6 tori, with a dashed QMC benchmark line](assets/critical-behavior/xy-crossing.png)

| Quantity | Finite-size DMRG estimate | Published benchmark |
| --- | --- | --- |
| Correlation-length exponent $\nu$ | $0.721$ from the largest pair's scaled-gap slopes | $0.671718(23)$ |
| Dynamical exponent $z$ | $1.052$ from the largest pair's gap ratio at the QMC coupling | $1$ |
| Anomalous dimension $\eta$ | $-0.078$ to $0.028$ across axial and diagonal midpoint fits | $0.03816(2)$ |

The crossing is 0.54% above the QMC value. The estimates still drift with
system size and bond dimension, and the midpoint correlations leave $\eta$
unresolved.
[3D XY exponents](https://doi.org/10.1103/1d4g-483z) ·
[Full results and figures](https://github.com/angkun-research/BoseHubbardNQS/blob/main/CriticalBehavior/2D/RESULTS.md) ·
[Reproduce the analysis](https://github.com/angkun-research/BoseHubbardNQS/tree/main/CriticalBehavior/2D#reproduce-the-analysis)
