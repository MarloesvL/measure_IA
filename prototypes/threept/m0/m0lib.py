"""M0 scratch library: projected ggI / ggg multipoles in a periodic box (x-projection).

Conventions (plan §2):
  vertex i (shape galaxy), legs j (r1 bin) and k (r2 bin), j != k, per-leg |Pi| < pi_max,
  phi_j = arctan2(dy, dx) of (leg - vertex), theta = phi_k - phi_j.
  x-projection: vertex shape projected on the bisector, phase e^{-i(phi_j + phi_k)}.
  Radial-positive sign: no minus sign (V26 / Porth use -eps e^{-2i zeta}).
  Multipoles: Z(theta) = (1/2pi) sum_n Z_n e^{i n theta},  Z_n = sum over triplets of
  [shape phase] * w_j w_k * e^{-i n theta}.
  Factorised: Z_n = sum_i eps_i W_{n-1}(i, r1) W_{-n-1}(i, r2) - self(j = k),
  W_m(i, r) = sum_{j in r} w_j e^{i m phi_j}.
"""
import numpy as np
from scipy.spatial import cKDTree


class Setup:
    def __init__(self, L, rbins, pi_max, nmax):
        self.L = float(L)
        self.rbins = np.asarray(rbins, float)
        self.nr = len(rbins) - 1
        self.pi_max = float(pi_max)
        self.nmax = int(nmax)
        self.ns = np.arange(-nmax, nmax + 1)
        self.vcyl = np.pi * (self.rbins[1:] ** 2 - self.rbins[:-1] ** 2) * 2 * self.pi_max


def legs(vpos, lpos, S, tree=None):
    """Flattened (vertex index, r bin, phi, leg index) for every leg in a cylinder."""
    if tree is None:
        tree = cKDTree(lpos, boxsize=S.L)
    qr = np.sqrt(S.rbins[-1] ** 2 + S.pi_max ** 2)
    lists = tree.query_ball_point(vpos, qr)
    cnt = np.fromiter((len(l) for l in lists), np.int64, len(lists))
    iv = np.repeat(np.arange(len(vpos)), cnt)
    j = np.fromiter((x for l in lists for x in l), np.int64, cnt.sum())
    d = lpos[j] - vpos[iv]
    d -= S.L * np.round(d / S.L)
    rp = np.hypot(d[:, 0], d[:, 1])
    keep = (rp >= S.rbins[0]) & (rp < S.rbins[-1]) & (np.abs(d[:, 2]) < S.pi_max)
    iv, j, d, rp = iv[keep], j[keep], d[keep], rp[keep]
    rb = np.searchsorted(S.rbins, rp, side="right") - 1
    phi = np.arctan2(d[:, 1], d[:, 0])
    return iv, rb, phi, j


def wsums(nv, iv, rb, phi, wl, S, M):
    """W[m] for m = -M..M, shape (2M+1, nv, nr); index m + M."""
    cell = iv * S.nr + rb
    out = np.empty((2 * M + 1, nv, S.nr), complex)
    u = np.exp(1j * phi)
    zm = wl.astype(complex)
    for m in range(M + 1):
        re = np.bincount(cell, zm.real, nv * S.nr)
        im = np.bincount(cell, zm.imag, nv * S.nr)
        out[M + m] = (re + 1j * im).reshape(nv, S.nr)
        out[M - m] = np.conj(out[M + m])
        zm = zm * u
    return out


def self_sum(nv, iv, rb, phi, wl, S, phase_m):
    """sum_j w_j^2 e^{i phase_m phi_j} per vertex and r bin (the j = k triplets)."""
    cell = iv * S.nr + rb
    z = wl ** 2 * np.exp(1j * phase_m * phi)
    return (np.bincount(cell, z.real, nv * S.nr) + 1j * np.bincount(cell, z.imag, nv * S.nr)).reshape(nv, S.nr)


def zeta_ggI(vpos, eps, leg1, leg2, S, same_legs):
    """Z_n(r1, r2) = sum_i eps_i W1_{n-1}(r1) W2_{-n-1}(r2) [- self terms if same_legs].

    leg1/leg2: (pos, w). Returns (2nmax+1, nr, nr) complex.
    """
    M = S.nmax + 1
    nv = len(vpos)
    a = legs(vpos, leg1[0], S)
    W1 = wsums(nv, *a[:3], leg1[1][a[3]], S, M)
    if same_legs:
        W2 = W1
    else:
        b = legs(vpos, leg2[0], S)
        W2 = wsums(nv, *b[:3], leg2[1][b[3]], S, M)
    Z = np.empty((len(S.ns), S.nr, S.nr), complex)
    for t, n in enumerate(S.ns):
        Z[t] = np.einsum("i,ia,ib->ab", eps, W1[M + n - 1], W2[M - n - 1])
    if same_legs:
        s2 = (eps[:, None] * self_sum(nv, *a[:3], leg1[1][a[3]], S, -2)).sum(0)
        Z[:, np.arange(S.nr), np.arange(S.nr)] -= s2[None, :]
    return Z


def zeta_ggg(vpos, wv, leg1, leg2, S, same_legs):
    """DDD-type multipoles: sum_i w_i W1_n(r1) W2_{-n}(r2) [- self terms]."""
    M = S.nmax
    nv = len(vpos)
    a = legs(vpos, leg1[0], S)
    W1 = wsums(nv, *a[:3], leg1[1][a[3]], S, M)
    if same_legs:
        W2 = W1
    else:
        b = legs(vpos, leg2[0], S)
        W2 = wsums(nv, *b[:3], leg2[1][b[3]], S, M)
    Z = np.empty((len(S.ns), S.nr, S.nr), complex)
    for t, n in enumerate(S.ns):
        Z[t] = np.einsum("i,ia,ib->ab", wv, W1[M + n], W2[M - n])
    if same_legs:
        s2 = (wv[:, None] * self_sum(nv, *a[:3], leg1[1][a[3]], S, 0)).sum(0)
        Z[:, np.arange(S.nr), np.arange(S.nr)] -= s2[None, :]
    return Z


def zeta_brute(vpos, vfac, spin, leg1, leg2, S, same_legs):
    """Brute-force triplets. spin=2: x-projection phase on vfac; spin=0: plain vertex weight."""
    a = legs(vpos, leg1[0], S)
    b = a if same_legs else legs(vpos, leg2[0], S)
    ba = np.searchsorted(a[0], np.arange(len(vpos) + 1))
    bb = np.searchsorted(b[0], np.arange(len(vpos) + 1))
    Z = np.zeros((len(S.ns), S.nr, S.nr), complex)
    for i in range(len(vpos)):
        s1, e1 = ba[i], ba[i + 1]
        s2, e2 = bb[i], bb[i + 1]
        if e1 == s1 or e2 == s2:
            continue
        p1, r1, j1 = a[2][s1:e1], a[1][s1:e1], a[3][s1:e1]
        p2, r2, j2 = b[2][s2:e2], b[1][s2:e2], b[3][s2:e2]
        w1 = leg1[1][j1]
        w2 = leg2[1][j2]
        pj, pk = p1[:, None], p2[None, :]
        base = vfac[i] * w1[:, None] * w2[None, :]
        if spin == 2:
            base = base * np.exp(-1j * (pj + pk))
        mask = np.ones((e1 - s1, e2 - s2), bool)
        if same_legs:
            mask &= j1[:, None] != j2[None, :]
        idx = (r1[:, None] * S.nr + r2[None, :])[mask]
        th = (pk - pj)[mask]
        bm = base[mask]
        for t, n in enumerate(S.ns):
            v = bm * np.exp(-1j * n * th)
            Z[t] += (np.bincount(idx, v.real, S.nr ** 2)
                     + 1j * np.bincount(idx, v.imag, S.nr ** 2)).reshape(S.nr, S.nr)
    return Z


def gplus_sum(vpos, eps, lpos, lw, S):
    """sum_i eps_i W_{-2}(i, r): the 2-point shape-density sum per r bin (one Pi slab)."""
    a = legs(vpos, lpos, S)
    z = eps[a[0]] * lw[a[3]] * np.exp(-2j * a[2])
    return np.bincount(a[1], z.real, S.nr) + 1j * np.bincount(a[1], z.imag, S.nr)


def analytic_random_terms_ggI(vpos, eps, wv, dpos, dw, S):
    """SRD, SDR, SRR, RRR multipoles for a uniform box, normalised to the data density."""
    nD = dw.sum() / S.L ** 3
    g = gplus_sum(vpos, eps, dpos, dw, S)                 # per r bin
    shp = (len(S.ns), S.nr, S.nr)
    SRD = np.zeros(shp, complex)
    SDR = np.zeros(shp, complex)
    RRR = np.zeros(shp, complex)
    t1 = np.where(S.ns == 1)[0][0]
    tm1 = np.where(S.ns == -1)[0][0]
    t0 = np.where(S.ns == 0)[0][0]
    SRD[t1] = nD * S.vcyl[:, None] * g[None, :]           # random leg 1, data leg 2
    SDR[tm1] = nD * g[:, None] * S.vcyl[None, :]          # data leg 1, random leg 2
    RRR[t0] = wv.sum() * nD ** 2 * S.vcyl[:, None] * S.vcyl[None, :]
    return SRD, SDR, np.zeros(shp, complex), RRR


# ------------------------------------------------------------------ mock catalogues
def clustered(N, L, rng, n_sat=8, sigma=1.5):
    nc = max(1, N // (1 + n_sat))
    cen = rng.uniform(0, L, (nc, 3))
    sat = np.repeat(cen, n_sat, 0) + rng.normal(0, sigma, (nc * n_sat, 3))
    pos = np.concatenate([cen, sat]) % L
    cen_of = np.concatenate([np.arange(nc), np.repeat(np.arange(nc), n_sat)])
    return pos[:N], cen_of[:N], cen


def radial_shapes(pos, L, rng, cen_of, cen, e0=0.4, scatter=0.3):
    """Projected axis pointing (noisily) towards the group centre; complex eps = e e^{2i beta}."""
    d = cen[cen_of] - pos
    d -= L * np.round(d / L)
    beta = np.arctan2(d[:, 1], d[:, 0]) + scatter * rng.normal(size=len(pos))
    return e0 * np.exp(2j * beta)
