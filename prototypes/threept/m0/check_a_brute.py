import numpy as np, time
from m0lib import *
rng = np.random.default_rng(3)
S = Setup(L=50., rbins=np.geomspace(0.5, 8, 5), pi_max=6., nmax=5)
pos, cof, cen = clustered(1500, S.L, rng)
eps = radial_shapes(pos, S.L, rng, cof, cen)
w = rng.uniform(0.5, 1.5, len(pos))
ws = rng.uniform(0.5, 1.5, len(pos))
R = rng.uniform(0, S.L, (3000, 3)); wR = np.ones(len(R))
t = time.time()
for name, f, b in [
    ("ggI same legs", lambda: zeta_ggI(pos, ws * eps, (pos, w), (pos, w), S, True),
                      lambda: zeta_brute(pos, ws * eps, 2, (pos, w), (pos, w), S, True)),
    ("ggI D/R legs ", lambda: zeta_ggI(pos, ws * eps, (pos, w), (R, wR), S, False),
                      lambda: zeta_brute(pos, ws * eps, 2, (pos, w), (R, wR), S, False)),
    ("ggg same legs", lambda: zeta_ggg(pos, ws, (pos, w), (pos, w), S, True),
                      lambda: zeta_brute(pos, ws, 0, (pos, w), (pos, w), S, True)),
]:
    zf, zb = f(), b()
    print(f"{name}: max |fact - brute| / max|brute| = {np.abs(zf - zb).max() / np.abs(zb).max():.1e}")
print(f"{time.time() - t:.1f} s")
