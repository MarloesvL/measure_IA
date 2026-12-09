"""Throwaway timing prototype: projected position-position-shape 3PCF in a periodic box.

Not part of measureia. Measures how long a vertex-centred projected 3PCF takes with
(a) naive triplet counting and (b) the Fourier-multipole method, on mock boxes.

Geometry / convention (one choice, enough for timing):
  - LOS = z. Shape galaxy V sits at the vertex; two density neighbours j, k with
    projected separation r_j, r_k in [r_min, r_max) and |Pi_Vj|, |Pi_Vk| < pi_max.
  - phi_j = projected position angle of j around V; theta = phi_k - phi_j in [0, 2pi).
  - Shape projected on leg j: complex  eps_V * exp(-2i phi_j)  (real part = -gamma_+ up to sign).
  - G(r1, r2, theta) = sum over ordered triplets (j != k) of w_j w_k eps_V e^{-2i phi_j}.
    DDD(r1, r2, theta) = same with w_V instead of the shape factor.
  - Multipoles: G_n(r1, r2) = sum_V eps_V W_{n-2}(V, r1) W_{-n}(V, r2) - (j == k terms),
    W_m(V, r) = sum_{j in bin r} w_j e^{i m phi_j}.   Cost ~ N K n_modes instead of N K^2.
"""
import argparse
import time

import numpy as np
from scipy.spatial import cKDTree


# ---------------------------------------------------------------- mock catalogues
def make_box(N, L, clustered, seed=1, n_sat=8, sigma_sat=2.0):
    rng = np.random.default_rng(seed)
    if clustered:
        n_cen = max(1, N // (1 + n_sat))
        cen = rng.uniform(0, L, (n_cen, 3))
        sat = np.repeat(cen, n_sat, axis=0) + rng.normal(0, sigma_sat, (n_cen * n_sat, 3))
        pos = np.concatenate([cen, sat])[:N] % L
        if len(pos) < N:
            pos = np.concatenate([pos, rng.uniform(0, L, (N - len(pos), 3))])
    else:
        pos = rng.uniform(0, L, (N, 3))
    e = rng.uniform(0.0, 0.6, N)
    ang = rng.uniform(0, np.pi, N)
    eps = e * np.exp(2j * ang)
    w = np.ones(N)
    return pos, eps, w


class Setup:
    def __init__(self, L, r_min, r_max, pi_max, nr, ntheta):
        self.L, self.r_min, self.r_max, self.pi_max = L, r_min, r_max, pi_max
        self.nr, self.ntheta = nr, ntheta
        self.lr0 = np.log10(r_min)
        self.dlr = (np.log10(r_max) - self.lr0) / nr
        self.dth = 2 * np.pi / ntheta
        self.query_r = np.sqrt(r_max ** 2 + pi_max ** 2)


def neighbour_pairs(tree, pos, verts, S):
    """Flattened (vertex-local index, r-bin, phi, neighbour index) for the cylinder."""
    lists = tree.query_ball_point(pos[verts], S.query_r)
    counts = np.fromiter((len(l) for l in lists), dtype=np.int64, count=len(lists))
    iv = np.repeat(np.arange(len(verts)), counts)
    j = np.fromiter((x for l in lists for x in l), dtype=np.int64, count=counts.sum())
    d = pos[j] - pos[verts][iv]
    d -= S.L * np.round(d / S.L)
    rp = np.hypot(d[:, 0], d[:, 1])
    keep = (rp >= S.r_min) & (rp < S.r_max) & (np.abs(d[:, 2]) < S.pi_max)
    iv, j, d, rp = iv[keep], j[keep], d[keep], rp[keep]
    rb = np.minimum(((np.log10(rp) - S.lr0) / S.dlr).astype(np.int64), S.nr - 1)
    phi = np.arctan2(d[:, 1], d[:, 0])
    return iv, rb, phi, j


# ---------------------------------------------------------------- naive triplets
def naive_vertex(rb, phi, wj, eps_v, w_v, S, out_G, out_D):
    K = len(rb)
    if K < 2:
        return
    z = wj * np.exp(-2j * phi) * eps_v                    # shape factor on leg j
    th = np.mod(phi[None, :] - phi[:, None], 2 * np.pi)
    tb = np.minimum((th / S.dth).astype(np.int64), S.ntheta - 1)
    idx = (rb[:, None] * S.nr + rb[None, :]) * S.ntheta + tb
    idx[np.diag_indices(K)] = S.nr * S.nr * S.ntheta     # dump bin for j == k
    idx = idx.ravel()
    size = S.nr * S.nr * S.ntheta + 1
    zr = (z.real[:, None] * wj[None, :]).ravel()
    zi = (z.imag[:, None] * wj[None, :]).ravel()
    out_G += np.bincount(idx, zr, size) + 1j * np.bincount(idx, zi, size)
    out_D += w_v * np.bincount(idx, (wj[:, None] * wj[None, :]).ravel(), size)


def run_naive(pos, eps, w, S, verts, time_budget=None):
    """Loop vertices in the given (random) order until done or out of time budget."""
    tree = cKDTree(pos, boxsize=S.L)
    size = S.nr * S.nr * S.ntheta + 1
    G = np.zeros(size, complex)
    D = np.zeros(size)
    t_search = t_count = 0.0
    done = 0
    sumK2 = 0
    chunk = 64
    t_start = time.perf_counter()
    for c0 in range(0, len(verts), chunk):
        vc = verts[c0:c0 + chunk]
        t0 = time.perf_counter()
        iv, rb, phi, j = neighbour_pairs(tree, pos, vc, S)
        t1 = time.perf_counter()
        bounds = np.searchsorted(iv, np.arange(len(vc) + 1))
        for a in range(len(vc)):
            s, e = bounds[a], bounds[a + 1]
            naive_vertex(rb[s:e], phi[s:e], w[j[s:e]], eps[vc[a]], w[vc[a]], S, G, D)
            sumK2 += (e - s) ** 2
        t2 = time.perf_counter()
        t_search += t1 - t0
        t_count += t2 - t1
        done += len(vc)
        if time_budget and time.perf_counter() - t_start > time_budget:
            break
    shp = (S.nr, S.nr, S.ntheta)
    return dict(G=G[:-1].reshape(shp), D=D[:-1].reshape(shp), done=done,
                t_search=t_search, t_count=t_count, sumK2=sumK2)


# ---------------------------------------------------------------- multipoles
def run_multipole(pos, eps, w, S, nmax, verts, pairs_per_chunk=4_000_000, Kmean=None):
    tree = cKDTree(pos, boxsize=S.L)
    nr = S.nr
    ns = np.arange(-nmax, nmax + 1)
    Gn = np.zeros((len(ns), nr, nr), complex)
    Dn = np.zeros((len(ns), nr, nr), complex)
    M = nmax + 2                                          # need |m| up to nmax+2
    chunk = max(16, int(pairs_per_chunk / max(Kmean or 100, 1)))
    t_search = t_count = 0.0
    Ktot = 0
    for c0 in range(0, len(verts), chunk):
        vc = verts[c0:c0 + chunk]
        nc = len(vc)
        t0 = time.perf_counter()
        iv, rb, phi, j = neighbour_pairs(tree, pos, vc, S)
        t1 = time.perf_counter()
        Ktot += len(iv)
        cell = iv * nr + rb
        wj = w[j]
        u = np.exp(1j * phi)
        W = np.empty((M + 1, nc, nr), complex)            # W[m] for m = 0..M
        zm = wj.astype(complex)
        for m in range(M + 1):
            W[m] = (np.bincount(cell, zm.real, nc * nr)
                    + 1j * np.bincount(cell, zm.imag, nc * nr)).reshape(nc, nr)
            zm = zm * u
        z2 = wj * wj * np.exp(-2j * phi)                  # j == k self terms
        S2 = (np.bincount(cell, z2.real, nc * nr)
              + 1j * np.bincount(cell, z2.imag, nc * nr)).reshape(nc, nr)
        W0sq = np.bincount(cell, wj * wj, nc * nr).reshape(nc, nr)

        def Wm(m):
            return W[m] if m >= 0 else np.conj(W[-m])

        ev = eps[vc][:, None]
        wv = w[vc][:, None]
        for a, n in enumerate(ns):
            B = Wm(-n)
            Gn[a] += (ev * Wm(n - 2)).T @ B
            Dn[a] += (wv * Wm(n)).T @ B
        diag = np.arange(nr)
        Gn[:, diag, diag] -= (ev * S2).sum(0)[None, :]
        Dn[:, diag, diag] -= (wv * W0sq).sum(0)[None, :]
        t_count += time.perf_counter() - t1
        t_search += t1 - t0
    return dict(Gn=Gn, Dn=Dn, ns=ns, t_search=t_search, t_count=t_count, Ktot=Ktot)


def multipoles_to_bins(Xn, ns, S):
    """Binned-theta histogram implied by multipoles: H_b = (1/2pi) sum_n X_n int_b e^{in th}."""
    edges = np.arange(S.ntheta + 1) * S.dth
    c = np.empty((len(ns), S.ntheta), complex)
    for a, n in enumerate(ns):
        if n == 0:
            c[a] = S.dth
        else:
            c[a] = (np.exp(1j * n * edges[1:]) - np.exp(1j * n * edges[:-1])) / (1j * n)
    return np.einsum("nab,nt->abt", Xn, c) / (2 * np.pi)


def naive_multipoles(pos, eps, w, S, ns, verts):
    """Exact G_n by brute force over triplets (validation only)."""
    tree = cKDTree(pos, boxsize=S.L)
    iv, rb, phi, j = neighbour_pairs(tree, pos, verts, S)
    bounds = np.searchsorted(iv, np.arange(len(verts) + 1))
    Gn = np.zeros((len(ns), S.nr, S.nr), complex)
    for a in range(len(verts)):
        s, e = bounds[a], bounds[a + 1]
        K = e - s
        if K < 2:
            continue
        p, r, wj = phi[s:e], rb[s:e], w[j[s:e]]
        z = wj * np.exp(-2j * p) * eps[verts[a]]
        th = p[None, :] - p[:, None]
        off = ~np.eye(K, dtype=bool)
        idx = (r[:, None] * S.nr + r[None, :])[off]
        for b, n in enumerate(ns):
            val = (z[:, None] * wj[None, :] * np.exp(-1j * n * th))[off]
            Gn[b] += (np.bincount(idx, val.real, S.nr ** 2)
                      + 1j * np.bincount(idx, val.imag, S.nr ** 2)).reshape(S.nr, S.nr)
    return Gn


# ---------------------------------------------------------------- driver
def validate():
    print("== validation (small box) ==")
    S = Setup(L=60.0, r_min=0.5, r_max=10.0, pi_max=10.0, nr=6, ntheta=16)
    pos, eps, w = make_box(3000, S.L, clustered=True, seed=3)
    w = np.random.default_rng(4).uniform(0.5, 1.5, len(w))   # non-trivial weights
    verts = np.arange(len(pos))
    nmax = 6
    mp = run_multipole(pos, eps, w, S, nmax, verts, Kmean=50)
    ref = naive_multipoles(pos, eps, w, S, mp["ns"], verts[:400])
    mp400 = run_multipole(pos, eps, w, S, nmax, verts[:400], Kmean=50)
    err = np.abs(mp400["Gn"] - ref).max() / np.abs(ref).max()
    print(f"  multipole G_n vs brute-force G_n (400 vertices): max rel err {err:.2e}")
    nv = run_naive(pos, eps, w, S, verts)
    for nm in (6, 20, 60):
        m = run_multipole(pos, eps, w, S, nm, verts, Kmean=50)
        HG = multipoles_to_bins(m["Gn"], m["ns"], S)
        HD = multipoles_to_bins(m["Dn"], m["ns"], S)
        eG = np.abs(HG - nv["G"]).max() / np.abs(nv["G"]).max()
        eD = np.abs(HD.real - nv["D"]).max() / nv["D"].max()
        print(f"  n_max={nm:3d}: binned-theta histogram vs naive  G {eG:.2e}   DDD {eD:.2e}")


def timing(L, nbar, pi_max, r_max, clustered, nmax, naive_budget, seed=7):
    N = int(round(nbar * L ** 3))
    S = Setup(L=L, r_min=0.1, r_max=r_max, pi_max=pi_max, nr=10, ntheta=32)
    pos, eps, w = make_box(N, S.L, clustered, seed=seed)
    rng = np.random.default_rng(seed + 1)
    verts = rng.permutation(N)
    Kexp = nbar * np.pi * (r_max ** 2 - 0.1 ** 2) * 2 * pi_max

    mp = run_multipole(pos, eps, w, S, nmax, verts, Kmean=Kexp)
    Kmean = mp["Ktot"] / N
    nv = run_naive(pos, eps, w, S, verts, time_budget=naive_budget)
    frac = nv["done"] / N
    naive_total = (nv["t_search"] + nv["t_count"]) / frac
    tag = "clust" if clustered else "unif "
    print(f"{tag} L={L:5.0f} nbar={nbar:.0e} N={N:7d} pi_max={pi_max:3.0f} "
          f"<K>={Kmean:7.1f} <K^2>/<K>^2={nv['sumK2'] / nv['done'] / Kmean ** 2:5.2f} | "
          f"multipole(nmax={nmax}) {mp['t_search'] + mp['t_count']:8.1f}s "
          f"(search {mp['t_search']:6.1f}) | naive {naive_total:10.0f}s "
          f"[extrap. from {nv['done']} verts] | ratio {naive_total / (mp['t_search'] + mp['t_count']):6.0f}x",
          flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--L", type=float, default=205.0)
    ap.add_argument("--nbar", type=float, nargs="+", default=[1e-3, 3e-3, 1e-2])
    ap.add_argument("--pi-max", type=float, nargs="+", default=[20.0])
    ap.add_argument("--r-max", type=float, default=20.0)
    ap.add_argument("--nmax", type=int, default=20)
    ap.add_argument("--naive-budget", type=float, default=20.0)
    ap.add_argument("--clustered", action="store_true")
    a = ap.parse_args()
    if a.validate:
        validate()
    else:
        for pm in a.pi_max:
            for nb in a.nbar:
                timing(a.L, nb, pm, a.r_max, a.clustered, a.nmax, a.naive_budget)
