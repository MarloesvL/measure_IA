import numpy as np, treecorr, itertools
from m0lib import *
rng = np.random.default_rng(5)
S = Setup(L=50., rbins=np.geomspace(0.5, 8, 5), pi_max=6., nmax=5)
pos, cof, cen = clustered(1500, S.L, rng)
pos[:, 2] = rng.uniform(0, 4.0, len(pos))
eps = radial_shapes(pos, S.L, rng, cof, cen)
w = rng.uniform(0.5, 1.5, len(pos)); ws = rng.uniform(0.5, 1.5, len(pos))
for metric in ("Euclidean", "Periodic"):
    Sx = Setup(L=1e7 if metric == "Euclidean" else S.L, rbins=S.rbins, pi_max=S.pi_max, nmax=S.nmax)
    ours = zeta_ggI(pos, ws * eps, (pos, w), (pos, w), Sx, True)
    cg = treecorr.Catalog(x=pos[:, 0], y=pos[:, 1], g1=eps.real, g2=eps.imag, w=ws)
    cn = treecorr.Catalog(x=pos[:, 0], y=pos[:, 1], w=w)
    kw = dict(min_sep=S.rbins[0], max_sep=S.rbins[-1], nbins=S.nr, bin_type="LogMultipole",
              max_n=S.nmax, bin_slop=0, angle_slop=0, metric=metric)
    if metric == "Periodic":
        kw.update(xperiod=S.L, yperiod=S.L)
    gnn = treecorr.GNNCorrelation(**kw); gnn.process(cg, cn)
    tcn = np.moveaxis(gnn.raw_zeta, 2, 0)
    res = []
    for sgn, flipn, tr, cj in itertools.product((1, -1), (0, 1), (0, 1), (0, 1)):
        x = ours[::-1] if flipn else ours
        x = np.swapaxes(x, 1, 2) if tr else x
        x = sgn * (np.conj(x) if cj else x)
        res.append((np.abs(tcn - x).max() / np.abs(tcn).max(), sgn, flipn, tr, cj))
    res.sort()
    print(metric, "max|tc|=%.3g max|ours|=%.3g" % (np.abs(tcn).max(), np.abs(ours).max()))
    for r in res[:2]:
        print("   rel diff %.1e  sign %+d  n->-n %d  swap r1,r2 %d  conj %d" % r)
