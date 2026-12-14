"""F: null test of the connected ggg with analytic random terms, on Poisson samples of a Gaussian field.

Connected:  D~D~D~_n = DDD_n - RDD_n - delta_n0 [nbar V2 DD(r1) + nbar V1 DD(r2) - 2 W nbar^2 V1 V2]
(DDR, DRD: one random leg; DRR = RDR = RRD = RRR = W nbar^2 V1 V2.)  A Gaussian intensity field has
no connected 3-point function, so the mean over realisations should vanish.
"""
import numpy as np, time
from m0lib import *
from zstats import zscores, summary
from rdd_analytic import rdd_analytic, kernel_table

S = Setup(L=100., rbins=np.geomspace(0.5, 10, 5), pi_max=10., nmax=4)
i0 = S.nmax
s_grid = np.linspace(0, 2 * S.rbins[-1], 600)
K = kernel_table(S.rbins, s_grid, S.nmax)
NG, NBAR, SIG, RS = 64, 0.02, 0.3, 3.0


def gaussian_cox(rng):
    k = np.fft.fftfreq(NG, d=S.L / NG) * 2 * np.pi
    kk = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2)
    g = np.fft.ifftn(np.fft.fftn(rng.normal(size=(NG,) * 3)) * np.exp(-0.5 * (kk * RS) ** 2)).real
    g *= SIG / g.std()
    lam = np.clip(1 + g, 0, None) * NBAR * (S.L / NG) ** 3
    cnt = rng.poisson(lam)
    cell = np.repeat(np.arange(NG ** 3), cnt.ravel())
    ijk = np.stack(np.unravel_index(cell, (NG,) * 3), 1)
    return ((ijk + rng.uniform(size=ijk.shape)) * (S.L / NG)) % S.L, (g < -1).mean()


def one(seed):
    rng = np.random.default_rng(seed)
    pos, clipfrac = gaussian_cox(rng)
    w = np.ones(len(pos)); W = w.sum(); nb = W / S.L ** 3
    DDD = zeta_ggg(pos, w, (pos, w), (pos, w), S, True)
    RDD, _, _ = rdd_analytic(pos, w, S.L, S.rbins, S.pi_max, S.nmax, K=K, s_grid=s_grid)
    a = legs(pos, pos, S)
    DD = np.bincount(a[1], w[a[0]] * w[a[3]], S.nr)
    Q = W * nb ** 2 * np.outer(S.vcyl, S.vcyl)
    corr0 = nb * (DD[:, None] * S.vcyl[None, :] + S.vcyl[:, None] * DD[None, :]) - 2 * Q
    pois = Q * np.eye(1)[0, 0]
    zc = DDD - RDD; zc[i0] -= corr0
    zp = DDD.copy(); zp[i0] -= corr0 + Q                    # RDD replaced by its Poisson value Q (n = 0)
    return zc / Q, zp / Q, clipfrac, len(pos)


t = time.time()
out = [one(s) for s in range(30)]
Zc = np.array([o[0] for o in out]); Zp = np.array([o[1] for o in out])
print(f"30 Gaussian-Cox boxes, N ~ {np.mean([o[3] for o in out]):.0f}, clipped cells {np.mean([o[2] for o in out]):.1e} ({time.time() - t:.0f} s)")
for lab, X in (("analytic RDD", Zc), ("Poisson RDD ", Zp)):
    z = zscores(X)
    print(f"  {lab}: n=0: {summary(z[i0])}; n != 0: {summary(np.delete(z, i0, 0))}; "
          f"mean zeta_0 diag {np.round(np.diag(X.mean(0)[i0].real), 4)}")
