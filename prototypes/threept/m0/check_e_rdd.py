"""E: analytic RDD (rdd_analytic.py) against explicit random vertices, and the kernel normalisation."""
import numpy as np, time
from m0lib import *
from rdd_analytic import rdd_analytic, kernel_table

S = Setup(L=100., rbins=np.geomspace(0.5, 10, 5), pi_max=10., nmax=4)
i0 = S.nmax
t = time.time()
s_grid = np.linspace(0, 2 * S.rbins[-1], 600)
K = kernel_table(S.rbins, s_grid, S.nmax)
print(f"kernel table {K.shape} in {time.time() - t:.0f} s")
# normalisation: int 2 pi s K_n(s) ds = A_a A_b delta_n0
A = np.pi * (S.rbins[1:] ** 2 - S.rbins[:-1] ** 2)
ds = s_grid[1] - s_grid[0]
integ = (K * 2 * np.pi * s_grid * ds).sum(-1)
print("  int K_0 d^2s / (A_a A_b): min %.5f max %.5f" % ((integ[0] / np.outer(A, A)).min(), (integ[0] / np.outer(A, A)).max()))
print("  int K_n d^2s, n>0, max / (A A): %.1e" % (np.abs(integ[1:]).max() / np.outer(A, A).max()))

rng = np.random.default_rng(21)
pos, cof, cen = clustered(8000, S.L, rng)
w = rng.uniform(0.5, 1.5, len(pos))
t = time.time()
RDDa, _, _ = rdd_analytic(pos, w, S.L, S.rbins, S.pi_max, S.nmax, K=K, s_grid=s_grid)
print(f"analytic RDD (pairs + contraction) in {time.time() - t:.1f} s")
for fac in (10, 40):
    t = time.time()
    Rv = rng.uniform(0, S.L, (fac * len(pos), 3))
    RDDe = (w.sum() / len(Rv)) * zeta_ggg(Rv, np.ones(len(Rv)), (pos, w), (pos, w), S, True)
    rel = np.abs(RDDe - RDDa).max() / np.abs(RDDa[i0]).max()
    reln = np.abs(RDDe[i0] - RDDa[i0]) / np.abs(RDDa[i0])
    print(f"  vs {fac}x random vertices ({time.time() - t:.0f} s): n=0 max rel diff {reln.max():.4f}; "
          f"all n max |diff| / max RDD_0 {rel:.4f}")
print("  analytic RDD_n / RDD_0 at (r1, r2) = (0, 0):", np.round(RDDa[:, 0, 0].real / RDDa[i0, 0, 0].real, 4))
print("  explicit (40x)                          :", np.round(RDDe[:, 0, 0].real / RDDe[i0, 0, 0].real, 4))
