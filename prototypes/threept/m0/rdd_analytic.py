"""Analytic random-vertex term RDD for the connected ggg in a periodic box (M0 exploration).

RDD_n(r1, r2) = nbar_D * sum_{j != k} w_j w_k K_n^{r1 r2}(s_jk) * (2 Pi - |dz_jk|)_+

  s_jk  = projected j-k separation, dz_jk = line-of-sight j-k separation (minimum image),
  K_n^{ab}(s) = int d^2u 1[|u| in a] 1[|u + s| in b] e^{i n (arg u - arg(u + s))}   (real).

The pair sum is accumulated exactly in dz and with linear (cloud-in-cell) weights on a fine s
grid, then contracted with K tabulated on that grid. Valid for r_max < L/4 and 2 Pi < L/2.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.spatial import cKDTree


def _arc_integral(n_modes, rho, s, R_lo, R_hi, xa, wa):
    """int over alpha in [0, 2pi) of 1[R_lo <= |v| < R_hi] e^{i n (alpha - arg v)}, v = s + rho e^{i alpha}.

    Returns (n_modes + 1, len(rho)) real arrays for n = 0..n_modes (the integral is real and even in n).
    """
    out = np.zeros((n_modes + 1, len(rho)))
    with np.errstate(divide="ignore", invalid="ignore"):
        c_hi = (R_hi ** 2 - rho ** 2 - s ** 2) / (2 * rho * s)
        c_lo = (R_lo ** 2 - rho ** 2 - s ** 2) / (2 * rho * s)
    a1 = np.arccos(np.clip(c_hi, -1, 1))       # |v| < R_hi  <=>  cos(alpha) < c_hi  <=>  alpha > a1
    a2 = np.arccos(np.clip(c_lo, -1, 1))       # |v| >= R_lo <=>  alpha <= a2
    ok = a2 > a1
    if not ok.any():
        return out
    r, A1, A2 = rho[ok], a1[ok], a2[ok]
    half = 0.5 * (A2 - A1)
    al = 0.5 * (A1 + A2)[:, None] + half[:, None] * xa[None, :]          # (nrho, nalpha)
    u = np.exp(1j * al)
    v = s + r[:, None] * u
    ph = u * np.conj(v) / np.abs(v)                                      # e^{i(alpha - arg v)}
    z = np.ones_like(ph)
    for n in range(n_modes + 1):
        out[n, ok] = 2 * (half * (z.real * wa[None, :]).sum(1))          # two mirror arcs -> 2 Re
        z = z * ph
    return out


def kernel_table(rbins, s_grid, n_modes, n_rho=48, n_alpha=96):
    """K[n, a, b, s] for n = 0..n_modes (K_{-n} = K_n)."""
    xr, wr = leggauss(n_rho)
    xa, wa = leggauss(n_alpha)
    nr = len(rbins) - 1
    K = np.zeros((n_modes + 1, nr, nr, len(s_grid)))
    for ia in range(nr):
        lo, hi = rbins[ia], rbins[ia + 1]
        for t, s in enumerate(s_grid):
            s = max(s, 1e-9 * rbins[-1])
            for ib in range(nr):
                Rlo, Rhi = rbins[ib], rbins[ib + 1]
                br = np.array([lo, hi] + [x for x in (abs(Rlo - s), Rlo + s, abs(Rhi - s), Rhi + s) if lo < x < hi])
                br = np.unique(br)
                tot = np.zeros(n_modes + 1)
                for p, q in zip(br[:-1], br[1:]):
                    rho = 0.5 * (p + q) + 0.5 * (q - p) * xr
                    arc = _arc_integral(n_modes, rho, s, Rlo, Rhi, xa, wa)
                    tot += 0.5 * (q - p) * (arc * (rho * wr)[None, :]).sum(1)
                K[:, ia, ib, t] = tot
    return K


def pair_histogram(pos, w, L, s_grid, pi_max):
    """H[s node] = sum over ordered pairs j != k of w_j w_k (2 Pi - |dz|)_+, CIC in s."""
    s_max = s_grid[-1]
    tree = cKDTree(pos, boxsize=L)
    pairs = tree.query_pairs(np.hypot(s_max, 2 * pi_max), output_type="ndarray")
    d = pos[pairs[:, 1]] - pos[pairs[:, 0]]
    d -= L * np.round(d / L)
    s = np.hypot(d[:, 0], d[:, 1])
    T = np.clip(2 * pi_max - np.abs(d[:, 2]), 0, None)
    keep = (s < s_max) & (T > 0)
    s, T, pr = s[keep], T[keep], pairs[keep]
    ww = 2 * w[pr[:, 0]] * w[pr[:, 1]] * T                    # ordered pairs: both directions
    ds = s_grid[1] - s_grid[0]
    x = s / ds
    i0 = np.floor(x).astype(int)
    f = x - i0
    H = np.bincount(i0, ww * (1 - f), len(s_grid)) + np.bincount(i0 + 1, ww * f, len(s_grid) + 1)[:len(s_grid)]
    return H


def rdd_analytic(pos, w, L, rbins, pi_max, nmax, n_s=600, K=None, s_grid=None):
    rbins = np.asarray(rbins, float)
    if s_grid is None:
        s_grid = np.linspace(0, 2 * rbins[-1], n_s)
    if K is None:
        K = kernel_table(rbins, s_grid, nmax)
    H = pair_histogram(pos, w, L, s_grid, pi_max)
    nbar = w.sum() / L ** 3
    pos_n = nbar * np.einsum("nabs,s->nab", K, H)            # n = 0..nmax
    return np.concatenate([pos_n[:0:-1], pos_n]), K, s_grid   # n = -nmax..nmax
