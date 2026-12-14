import numpy as np, time
from m0lib import *
from zstats import zscores, summary
S = Setup(L=100., rbins=np.geomspace(0.5, 10, 5), pi_max=10., nmax=4)
ip, im, i0 = S.nmax + 1, S.nmax - 1, S.nmax
Sa = Setup(L=S.L, rbins=[0.05, 4.0], pi_max=4.0, nmax=0)

def linear_shapes(pos, rng, a=0.03, sig=0.25):
    iv, rb, phi, j = legs(pos, pos, Sa)
    z = np.exp(2j * phi)
    lin = np.bincount(iv, z.real, len(pos)) + 1j * np.bincount(iv, z.imag, len(pos))
    noise = sig * (rng.normal(size=len(pos)) + 1j * rng.normal(size=len(pos))) / np.sqrt(2)
    return noise + a * lin

def one(seed):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0, S.L, (20000, 3)); w = np.ones(len(pos))
    eps = linear_shapes(pos, rng)
    SDD = zeta_ggI(pos, eps, (pos, w), (pos, w), S, True)
    SRD, SDR, SRR, RRR = analytic_random_terms_ggI(pos, eps, w, pos, w, S)
    return (SDD - SDR - SRD + SRR) / RRR[i0].real, SDD / RRR[i0].real

t = time.time()
G, Graw = map(np.array, zip(*[one(s) for s in range(40)]))
print(f"C: 40 Poisson realisations with linear alignment ({time.time() - t:.0f} s)")
for lab, X in (("connected", G), ("raw SDD/RRR", Graw)):
    z = zscores(X)
    print(f"  {lab:12s}: n=+-1: {summary(z[[ip, im]])}; other n: {summary(np.delete(z, [ip, im], 0))}")

# D: ggg. Does the random-vertex term RDD equal its Poisson value for clustered data?
rng = np.random.default_rng(21)
pos, cof, cen = clustered(8000, S.L, rng); w = np.ones(len(pos))
nD = w.sum() / S.L ** 3
Rv = rng.uniform(0, S.L, (40 * len(pos), 3))
RDD = (w.sum() / len(Rv)) * zeta_ggg(Rv, np.ones(len(Rv)), (pos, w), (pos, w), S, True)
pois = w.sum() * nD ** 2 * S.vcyl[:, None] * S.vcyl[None, :]
DDD = zeta_ggg(pos, w, (pos, w), (pos, w), S, True)
print("D: clustered data, RDD from 40x random vertices vs its Poisson value at n=0 (ratio, r1 = r2):",
      np.round(np.diag(RDD[i0].real / pois), 3))
print("   RDD at n != 0, max |.| / Poisson n=0:", np.round(np.abs(np.delete(RDD, i0, 0)).max() / pois.max(), 4),
      "| DDD n=0 / Poisson (diag):", np.round(np.diag(DDD[i0].real / pois), 2))
