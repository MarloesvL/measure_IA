r"""Analytic random terms of the projected three-point correlations in a periodic box.

See ``plans/3PCF_M0_DERIVATION.md`` (§3, §4) for the derivations and ``triplet_kernel`` for the
geometry and sign conventions. A uniform random leg keeps only the monopole of the per-vertex
sums, ``W^R_m(i, r) = nbar V_cyl(r) delta_{m0}`` with ``V_cyl(r) = pi (r_hi^2 - r_lo^2) 2 pi_max``,
so every random term is analytic except the random-vertex term of ggg, ``RDD``. That one depends
on the data's pair clustering and is computed here as a two-point pair sum against a tabulated
kernel (no randoms):

    RDD_n(r1, r2) = nbar sum_{j != k} w_j w_k K_n^{r1 r2}(s_jk) (2 pi_max - |dz_jk|)_+

    K_n^{ab}(s) = int d^2u 1[|u| in a] 1[|u + s| in b] e^{i n (arg u - arg(u + s))}

``K`` depends only on ``|s|``, is real, even in ``n`` and symmetric in ``(a, b)``. The pair sum
is the histogram ``triplet_kernel`` accumulates on an ``s`` grid with linear (cloud-in-cell)
weights; ``RDD = nbar sum_s H(s) K(s)`` is exact for a ``K`` that is linear between grid nodes.

Status: the analytic RDD passed the M0 checks on toy boxes; its validation at realistic densities
is milestone M3b of ``plans/3PCF_PLAN.md``.
"""

import numpy as np
from numpy.polynomial.legendre import leggauss


def cylinder_volumes(r_bins, pi_max):
    """``V_cyl`` of every projected-separation bin with a per-leg ``|Pi| < pi_max`` window."""
    r_bins = np.asarray(r_bins, dtype=float)
    return np.pi * (r_bins[1:] ** 2 - r_bins[:-1] ** 2) * 2.0 * pi_max


# ------------------------------------------------------------------ gg+

def random_terms_gplus(SD, r_bins, pi_max, nbar, W_S):
    """The analytic random terms of gg+ (TreeCorr sign, plans/3PCF_PLAN.md §2).

    Parameters
    ----------
    SD : (nr,) complex
        ``sum_i w_i eps_i W_{-2}(i, r)``, the one-slab 2-point sum (``S+D - i SxD``).
    nbar : float
        Weighted density of the position sample, ``W_D / V``.
    W_S : float
        Weighted size of the shape sample (the vertices).

    Returns
    -------
    SRD, SDR : (nr, nr) complex
        The random-first-leg term, at ``n = +1`` only, ``nbar V_cyl(r1) SD(r2)``, and the
        random-second-leg term, at ``n = -1`` only, ``nbar V_cyl(r2) SD(r1)``.
    RRR : (nr, nr) float
        ``W_S nbar^2 V_cyl(r1) V_cyl(r2)``, at ``n = 0`` only. ``SRR`` is zero.
    """
    V = cylinder_volumes(r_bins, pi_max)
    SD = np.asarray(SD)
    SRD = nbar * V[:, None] * SD[None, :]
    SDR = nbar * SD[:, None] * V[None, :]
    RRR = W_S * nbar ** 2 * np.outer(V, V)
    return SRD, SDR, RRR


def estimator_gplus(SDD, SRD, SDR, RRR, ns):
    """``Gamma_n = (SDD - SDR - SRD)_n / RRR_0``: SRD enters at ``n = +1``, SDR at ``n = -1``."""
    num = np.array(SDD, dtype=complex)
    ns = list(ns)
    if 1 in ns:
        num[ns.index(1)] -= SRD
    if -1 in ns:
        num[ns.index(-1)] -= SDR
    return num / RRR[None, :, :]


# ------------------------------------------------------------------ ggg

def random_terms_ggg(DD, r_bins, pi_max, nbar, W_D):
    """The analytic random terms of ggg with one or more random legs (all at ``n = 0``).

    Parameters
    ----------
    DD : (nr,) float
        ``sum_i w_i W_0(i, r)``, the one-slab ordered pair count with position vertices.

    Returns
    -------
    DDR, DRD : (nr, nr) float
        ``nbar V_cyl(r2) DD(r1)`` and ``nbar V_cyl(r1) DD(r2)``.
    Q : (nr, nr) float
        ``W_D nbar^2 V_cyl(r1) V_cyl(r2)``, the common value of DRR, RDR, RRD and RRR.
    """
    V = cylinder_volumes(r_bins, pi_max)
    DD = np.asarray(DD, dtype=float)
    DDR = nbar * DD[:, None] * V[None, :]
    DRD = nbar * V[:, None] * DD[None, :]
    Q = W_D * nbar ** 2 * np.outer(V, V)
    return DDR, DRD, Q


def estimator_ggg(DDD, RDD, DDR, DRD, Q, ns):
    r"""``zeta_n = [DDD - RDD - delta_{n0} (DDR + DRD - 2Q)]_n / Q``, the expansion of
    ``D~D~D~ / RRR`` with ``D~ = D - R`` and DRR = RDR = RRD = RRR = Q."""
    num = np.array(DDD, dtype=complex) - RDD
    ns = list(ns)
    if 0 in ns:
        num[ns.index(0)] -= DDR + DRD - 2.0 * Q
    return num / Q[None, :, :]


# ------------------------------------------------------------------ the RDD kernel

#: Relative spacing of the logarithmic part of the default RDD ``s`` grid (M3b tunes it).
RDD_S_REL_STEP = 0.01


def rdd_s_grid(r_bins, rel_step=RDD_S_REL_STEP, n_inner=32):
    """The default ``s`` grid of the RDD pair histogram: linear on ``[0, r_bins[0]]`` and
    logarithmic, with relative step ``rel_step``, up to ``2 r_bins[-1]`` (the largest ``s`` of
    two legs)."""
    r_bins = np.asarray(r_bins, dtype=float)
    inner = np.linspace(0.0, r_bins[0], n_inner + 1)
    n_log = int(np.ceil(np.log(2.0 * r_bins[-1] / r_bins[0]) / np.log1p(rel_step)))
    outer = np.geomspace(r_bins[0], 2.0 * r_bins[-1], n_log + 1)
    return np.concatenate([inner[:-1], outer])


def _kernel_pair(a_lo, a_hi, b_lo, b_hi, s, n_max, xr, wr, xa, wa):
    """``K_n^{ab}(s)`` for n = 0..n_max at every ``s`` (vectorised), by Gauss-Legendre in polar
    coordinates: rho over ``a`` (split at the kinks ``|b_lo,hi -+ s|``), alpha over the exact arc
    where ``|u + s|`` lies in ``b`` (two mirror arcs, hence 2 Re)."""
    s = np.maximum(s, 1e-12 * a_hi)                                     # s = 0: one point, K finite
    cand = np.stack([np.abs(b_lo - s), b_lo + s, np.abs(b_hi - s), b_hi + s], axis=1)
    bp = np.concatenate([np.full((len(s), 1), a_lo), np.clip(cand, a_lo, a_hi),
                         np.full((len(s), 1), a_hi)], axis=1)
    bp.sort(axis=1)                                                     # (ns, 6) -> 5 subintervals
    lo, hi = bp[:, :-1], bp[:, 1:]
    half_r = 0.5 * (hi - lo)                                            # (ns, 5)
    rho = (0.5 * (hi + lo))[..., None] + half_r[..., None] * xr          # (ns, 5, nrho)
    S = s[:, None, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        c_hi = (b_hi ** 2 - rho ** 2 - S ** 2) / (2 * rho * S)
        c_lo = (b_lo ** 2 - rho ** 2 - S ** 2) / (2 * rho * S)
    a1 = np.arccos(np.clip(c_hi, -1, 1))                                # |u+s| < b_hi <=> alpha > a1
    a2 = np.arccos(np.clip(c_lo, -1, 1))                                # |u+s| >= b_lo <=> alpha <= a2
    half_a = np.maximum(0.5 * (a2 - a1), 0.0)
    al = (0.5 * (a1 + a2))[..., None] + half_a[..., None] * xa           # (ns, 5, nrho, nalpha)
    u = np.exp(1j * al)
    v = S[..., None] + rho[..., None] * u
    ph = u * np.conj(v) / np.abs(v)                                     # e^{i(alpha - arg v)}
    weight = (2.0 * half_a * rho * wr * half_r[..., None])[..., None] * wa   # (ns, 5, nrho, nalpha)
    K = np.empty((n_max + 1, len(s)))
    z = np.ones_like(ph)
    for n in range(n_max + 1):
        K[n] = (z.real * weight).sum(axis=(1, 2, 3))
        if n < n_max:
            z = z * ph
    return K


_KERNEL_CACHE = {}
_KERNEL_CACHE_SIZE = 4


def rdd_kernel_table(r_bins, s_grid, n_max, n_rho=48, n_alpha=None, s_chunk=16):
    """``K[n, a, b, s]`` for n = 0..n_max on ``s_grid``; cached on its arguments (a jackknife or a
    repeated call with the same bins reuses the table). Returns a read-only array; see
    ``_rdd_kernel_table`` for the computation."""
    key = (tuple(np.asarray(r_bins, dtype=float)), tuple(np.asarray(s_grid, dtype=float)), int(n_max),
           int(n_rho), n_alpha, int(s_chunk))
    if key not in _KERNEL_CACHE:
        if len(_KERNEL_CACHE) >= _KERNEL_CACHE_SIZE:
            _KERNEL_CACHE.pop(next(iter(_KERNEL_CACHE)))
        K = _rdd_kernel_table(r_bins, s_grid, n_max, n_rho, n_alpha, s_chunk)
        K.flags.writeable = False
        _KERNEL_CACHE[key] = K
    return _KERNEL_CACHE[key]


def _rdd_kernel_table(r_bins, s_grid, n_max, n_rho=48, n_alpha=None, s_chunk=16):
    """``K[n, a, b, s]`` for n = 0..n_max on ``s_grid`` (``K_{-n} = K_n``, ``K^{ab} = K^{ba}``).

    ``n_alpha`` defaults to ``64 + 4 n_max`` (the arc integrand oscillates n times). Zero outside
    the support ``max(0, b_lo - a_hi, a_lo - b_hi) <= s <= a_hi + b_hi``.
    """
    r_bins = np.asarray(r_bins, dtype=float)
    s_grid = np.asarray(s_grid, dtype=float)
    nr = len(r_bins) - 1
    if n_alpha is None:
        n_alpha = 64 + 4 * int(n_max)
    xr, wr = leggauss(n_rho)
    xa, wa = leggauss(n_alpha)
    K = np.zeros((n_max + 1, nr, nr, len(s_grid)))
    for ia in range(nr):
        for ib in range(ia, nr):
            a_lo, a_hi, b_lo, b_hi = r_bins[ia], r_bins[ia + 1], r_bins[ib], r_bins[ib + 1]
            s_lo = max(0.0, b_lo - a_hi, a_lo - b_hi)
            idx = np.flatnonzero((s_grid >= s_lo) & (s_grid <= a_hi + b_hi))
            for c in range(0, len(idx), s_chunk):
                sel = idx[c:c + s_chunk]
                K[:, ia, ib, sel] = _kernel_pair(a_lo, a_hi, b_lo, b_hi, s_grid[sel], n_max,
                                                 xr, wr, xa, wa)
            K[:, ib, ia, :] = K[:, ia, ib, :]
    return K


def rdd_from_histogram(H, K, nbar):
    """``RDD_n(r1, r2) = nbar sum_s H(s) K_|n|(r1, r2, s)`` for n = -n_max..n_max."""
    pos = nbar * np.einsum("nabs,s->nab", K, np.asarray(H, dtype=float))
    return np.concatenate([pos[:0:-1], pos]).astype(complex)


# ------------------------------------------------------------------ multipoles -> theta

def theta_bins(num_bins_theta):
    """Edges and centres of ``num_bins_theta`` equal bins of ``theta`` on ``[0, 2 pi)``."""
    edges = np.linspace(0.0, 2.0 * np.pi, int(num_bins_theta) + 1)
    return edges, 0.5 * (edges[1:] + edges[:-1])


def multipoles_to_theta(Xn, ns, num_bins_theta):
    r"""Bin-averaged ``X(r1, r2, theta) = sum_n X_n <e^{i n theta}>_bin`` on ``[0, 2 pi)``.

    With ``Z(theta) = (1 / 2 pi) sum_n Z_n e^{i n theta}`` and ``RRR(theta) = RRR_0 / 2 pi`` (a box
    has no ``n != 0`` random triplets), the normalised multipoles ``Gamma_n = Z_n / RRR_0`` give
    ``Gamma(theta) = sum_n Gamma_n e^{i n theta}``. The sum is truncated at ``n_max``, so sharp
    features ring (Gibbs); use ``n_max`` well above ``num_bins_theta``.

    Returns (centres, (nr, nr, num_bins_theta) complex).
    """
    edges, centres = theta_bins(num_bins_theta)
    width = edges[1] - edges[0]
    ns = np.asarray(ns)
    avg = np.empty((len(ns), len(centres)), dtype=complex)
    for t, n in enumerate(ns):
        if n == 0:
            avg[t] = 1.0
        else:
            avg[t] = (np.exp(1j * n * edges[1:]) - np.exp(1j * n * edges[:-1])) / (1j * n * width)
    return centres, np.einsum("nab,nt->abt", np.asarray(Xn), avg)
