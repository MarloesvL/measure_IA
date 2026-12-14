import numpy as np, time
from m0lib import *
rng = np.random.default_rng(11)
S = Setup(L=100., rbins=np.geomspace(0.5, 10, 5), pi_max=10., nmax=4)
pos, cof, cen = clustered(8000, S.L, rng)
eps = radial_shapes(pos, S.L, rng, cof, cen)
w = rng.uniform(0.5, 1.5, len(pos)); ws = rng.uniform(0.5, 1.5, len(pos))
WD = w.sum(); i0, ip, im = S.nmax, S.nmax + 1, S.nmax - 1
SRD_a, SDR_a, SRR_a, RRR_a = analytic_random_terms_ggI(pos, ws * eps, ws, pos, w, S)
SDD = zeta_ggI(pos, ws * eps, (pos, w), (pos, w), S, True)
print("raw SDD |n=+1| max %.3g, |n=-1| max %.3g, |n=0| max %.3g, |n=3| max %.3g" %
      tuple(np.abs(SDD[i]).max() for i in (ip, im, i0, i0 + 3)))
for fac in (10, 40):
    t = time.time()
    R = rng.uniform(0, S.L, (fac * len(pos), 3)); wR = np.ones(len(R)); sc = WD / len(R)
    SRD = sc * zeta_ggI(pos, ws * eps, (R, wR), (pos, w), S, False)
    SDR = sc * zeta_ggI(pos, ws * eps, (pos, w), (R, wR), S, False)
    SRR = sc ** 2 * zeta_ggI(pos, ws * eps, (R, wR), (R, wR), S, True)
    Rv = rng.uniform(0, S.L, (len(pos), 3))
    RRR = (ws.sum() / len(Rv)) * sc ** 2 * zeta_ggg(Rv, np.ones(len(Rv)), (R, wR), (R, wR), S, True)
    print(f"N_R = {fac} N_D ({time.time() - t:.0f} s)")
    scale = np.abs(SRD_a[ip]).max()
    for lab, ex, an, keep in (("SRD", SRD, SRD_a, ip), ("SDR", SDR, SDR_a, im)):
        rel = np.abs(ex[keep] - an[keep]).max() / np.abs(an[keep]).max()
        other = np.abs(np.delete(ex, keep, axis=0)).max() / scale
        print(f"  {lab}: surviving n={S.ns[keep]:+d}: max rel diff {rel:.3f}; all other n: max |.| / signal {other:.3f}")
    print(f"  SRR: max |.| / SRD signal {np.abs(SRR).max() / scale:.3f}")
    rel = np.abs(RRR[i0] - RRR_a[i0]).max() / np.abs(RRR_a[i0]).max()
    oth = np.abs(np.delete(RRR, i0, 0)).max() / np.abs(RRR_a[i0]).max()
    print(f"  RRR: n=0 max rel diff {rel:.4f}; other n max |.| / RRR_0 {oth:.4f}")
