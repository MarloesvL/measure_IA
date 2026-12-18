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

#: Relative spacing of the logarithmic part of the default RDD ``s`` grid.
RDD_S_REL_STEP = 0.02
#: Steps between consecutive kinks of the RDD kernel in the default ``s`` grid.
RDD_S_KINK_STEPS = 16


def rdd_s_grid(r_bins, rel_step=RDD_S_REL_STEP, n_sub=RDD_S_KINK_STEPS, n_inner=16):
    """The default ``s`` grid of the RDD pair histogram, from 0 to ``2 r_bins[-1]`` (the largest
    ``s`` of two legs).

    ``K^{ab}(s)`` is smooth except at its kinks ``s = |x - y|`` and ``s = x + y`` (``x``, ``y`` edges
    of the two bins), where the overlap of the two annuli switches a piece on or off. Between
    kinks it varies on the scale of their spacing, which for a narrow bin next to a wide one is the
    narrow bin's width, far below a logarithmic step. The grid therefore holds every kink, splits
    each interval between consecutive kinks into ``n_sub`` equal steps, and adds a logarithmic grid
    with relative step ``rel_step`` from ``r_bins[0]`` (``n_inner`` linear steps below it), so the
    linear interpolation the pair histogram implies is accurate everywhere. What that interpolation
    still misses (~1e-4 of RDD_0, which lands on zeta unchanged) is almost all in the unclustered part
    of the pair distribution, and the table's normalisation removes it (``_rdd_kernel_table``).
    """
    r_bins = np.asarray(r_bins, dtype=float)
    s_max = 2.0 * r_bins[-1]
    edges = np.concatenate([r_bins, [0.0]])
    kinks = np.abs(np.concatenate([edges[:, None] + edges[None, :], edges[:, None] - edges[None, :]]).ravel())
    kinks = np.unique(np.concatenate([[0.0, s_max], kinks[kinks <= s_max]]))
    fine = [np.linspace(k0, k1, n_sub + 1)[:-1] for k0, k1 in zip(kinks[:-1], kinks[1:])]
    n_log = int(np.ceil(np.log(s_max / r_bins[0]) / np.log1p(rel_step)))
    base = [np.linspace(0.0, r_bins[0], n_inner + 1), np.geomspace(r_bins[0], s_max, n_log + 1)]
    grid = np.unique(np.concatenate(fine + base + [[s_max]]))
    # merge nodes closer than a tiny fraction of their spacing (floating-point duplicates of a kink)
    keep = np.concatenate([[True], np.diff(grid) > 1e-9 * s_max])
    return grid[keep]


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
#: Largest RDD kernel table, in MB, that is built in full and kept in memory. A larger one would cost
#: too much memory: its size grows with ``n_max`` times the square of the number of separation bins times
#: the ``s`` grid, which itself grows with that square. Above it, ``rdd_terms`` streams the kernel pair by
#: pair instead (``_rdd_streamed``). The in-memory cache holds at most this much in total.
RDD_TABLE_MAX_MB = 500.0


def kernel_quadrature(n_max):
    """Default Gauss-Legendre node counts ``(n_rho, n_alpha)`` for multipoles up to ``n_max``: both
    integrands oscillate ~n times over their range (M3b: ~3e-6 relative at n_max 20 and 100)."""
    return 24 + int(n_max) // 4, 64 + 2 * int(n_max)


def rdd_kernel_table(r_bins, s_grid, n_max, n_rho=None, n_alpha=None, s_chunk=16, num_nodes=1, normalise=True):
    """``K[n, a, b, s]`` for n = 0..n_max on ``s_grid``; cached on its arguments (a jackknife or a
    repeated call with the same bins reuses the table). Returns a read-only array; see
    ``_rdd_kernel_table`` for the computation. ``num_nodes > 1`` computes it with the worker pool."""
    d_rho, d_alpha = kernel_quadrature(n_max)
    n_rho = d_rho if n_rho is None else int(n_rho)
    n_alpha = d_alpha if n_alpha is None else int(n_alpha)
    key = (tuple(np.asarray(r_bins, dtype=float)), tuple(np.asarray(s_grid, dtype=float)), int(n_max),
           n_rho, n_alpha, int(s_chunk), bool(normalise))
    if key not in _KERNEL_CACHE:
        K = _rdd_kernel_table(r_bins, s_grid, n_max, n_rho, n_alpha, s_chunk, num_nodes, normalise)
        K.flags.writeable = False
        # oldest first, until the cache and the new table together fit in RDD_TABLE_MAX_MB
        while _KERNEL_CACHE and (sum(v.nbytes for v in _KERNEL_CACHE.values()) + K.nbytes
                                 > RDD_TABLE_MAX_MB * 1e6):
            _KERNEL_CACHE.pop(next(iter(_KERNEL_CACHE)))
        _KERNEL_CACHE[key] = K
    return _KERNEL_CACHE[key]


def rdd_table_mb(r_bins, s_grid, n_max):
    """Memory of the full RDD kernel table ``K[n, a, b, s]`` in MB."""
    nr = len(r_bins) - 1
    return (int(n_max) + 1) * nr * nr * len(s_grid) * 8 / 1e6


def _kernel_task(args):
    """One block of the table: (bin a, bin b, s indices) -> K values. Top level, for the pool."""
    ia, ib, sel, r_bins, s_grid, n_max, n_rho, n_alpha, s_chunk = args
    xr, wr = leggauss(n_rho)
    xa, wa = leggauss(n_alpha)
    a_lo, a_hi, b_lo, b_hi = r_bins[ia], r_bins[ia + 1], r_bins[ib], r_bins[ib + 1]
    out = np.empty((n_max + 1, len(sel)))
    for c in range(0, len(sel), s_chunk):
        out[:, c:c + s_chunk] = _kernel_pair(a_lo, a_hi, b_lo, b_hi, s_grid[sel[c:c + s_chunk]], n_max,
                                             xr, wr, xa, wa)
    return ia, ib, sel, out


def _rdd_kernel_table(r_bins, s_grid, n_max, n_rho=None, n_alpha=None, s_chunk=16, num_nodes=1, normalise=True):
    """``K[n, a, b, s]`` for n = 0..n_max on ``s_grid`` (``K_{-n} = K_n``, ``K^{ab} = K^{ba}``).

    Node counts default to ``kernel_quadrature(n_max)``. Zero outside the support
    ``max(0, b_lo - a_hi, a_lo - b_hi) <= s <= a_hi + b_hi``. The work is split into blocks of
    (bin pair, s nodes), run with ``num_nodes`` workers when ``num_nodes > 1``; the blocks are
    independent, so the table does not depend on ``num_nodes``.

    With ``normalise`` (the default) the table is then made exact for an unclustered pair
    distribution: ``sum_s h(s) K_0^{ab}(s) = A_a A_b`` and ``sum_s h(s) K_{n>0}^{ab}(s) = 0``, with
    ``h`` the histogram's own weights for uniform pairs (``rdd_histogram_weights``). The pair
    histogram interpolates K linearly between grid nodes, which misses ~1e-4 of RDD_0 near the
    kinks; RDD enters zeta at order one, so that is a bias of ~1e-4 in zeta, several sigma in the
    largest bins of a weakly clustered sample (M3b null test). Almost all of it is in the uniform
    part of the pair distribution, which these identities fix exactly; what remains scales with the
    clustering and is ~1e-3 of the statistical error (M3b, ``validation/README.md``).
    ``K_0`` is rescaled per bin pair; ``K_n`` loses the multiple of ``K_0`` with the same sum.
    """
    r_bins = np.asarray(r_bins, dtype=float)
    s_grid = np.asarray(s_grid, dtype=float)
    nr = len(r_bins) - 1
    d_rho, d_alpha = kernel_quadrature(n_max)
    n_rho = d_rho if n_rho is None else int(n_rho)
    n_alpha = d_alpha if n_alpha is None else int(n_alpha)
    block = 8 * s_chunk
    tasks = []
    for ia in range(nr):
        for ib in range(ia, nr):
            s_lo = max(0.0, r_bins[ib] - r_bins[ia + 1], r_bins[ia] - r_bins[ib + 1])
            idx = np.flatnonzero((s_grid >= s_lo) & (s_grid <= r_bins[ia + 1] + r_bins[ib + 1]))
            for c in range(0, len(idx), block):
                tasks.append((ia, ib, idx[c:c + block], r_bins, s_grid, int(n_max), n_rho, n_alpha, s_chunk))
    if num_nodes > 1 and len(tasks) > 1:
        from . import worker_pool
        with worker_pool.active_pool(num_nodes) as pool:
            results = pool.map(_kernel_task, tasks)
    else:
        results = map(_kernel_task, tasks)
    K = np.zeros((n_max + 1, nr, nr, len(s_grid)))
    for ia, ib, sel, out in results:
        K[:, ia, ib, sel] = out
        K[:, ib, ia, sel] = out
    if normalise:
        A = np.pi * np.diff(r_bins ** 2)
        AA = np.outer(A, A)
        S = np.einsum("nabs,s->nab", K, rdd_histogram_weights(s_grid))
        K[0] *= (AA / S[0])[..., None]
        K[1:] -= (S[1:] / AA[None])[..., None] * K[0][None]
    return K


def rdd_histogram_weights(s_grid):
    """``h_i = int hat_i(s) 2 pi s ds``: what the RDD pair histogram holds at node ``i`` per unit
    pair density for uniformly distributed pairs (its cloud-in-cell assignment is linear between
    nodes), so ``sum_i h_i K(s_i)`` is the histogram's version of ``int K d^2 s``."""
    g = np.asarray(s_grid, dtype=float)
    d = np.diff(g)
    h = np.zeros(len(g))
    h[:-1] += d * (2.0 * g[:-1] + g[1:]) / 6.0
    h[1:] += d * (g[:-1] + 2.0 * g[1:]) / 6.0
    return 2.0 * np.pi * h


def rdd_from_histogram(H, K, nbar):
    """``RDD_n(r1, r2) = nbar sum_s H(s) K_|n|(r1, r2, s)`` for n = -n_max..n_max."""
    pos = nbar * np.einsum("nabs,s->nab", K, np.asarray(H, dtype=float))
    return np.concatenate([pos[:0:-1], pos]).astype(complex)


def _pair_tasks(r_bins, s_grid, block):
    """Blocks of (bin pair a <= b, s indices within the pair's support), as in ``_rdd_kernel_table``."""
    nr = len(r_bins) - 1
    for ia in range(nr):
        for ib in range(ia, nr):
            s_lo = max(0.0, r_bins[ib] - r_bins[ia + 1], r_bins[ia] - r_bins[ib + 1])
            idx = np.flatnonzero((s_grid >= s_lo) & (s_grid <= r_bins[ia + 1] + r_bins[ib + 1]))
            for c in range(0, len(idx), block):
                yield ia, ib, idx[c:c + block]


def _stream_task(args):
    """One block of one bin pair: its contribution to ``sum_s H(s) K_n(s)`` for every histogram row of
    ``H`` (only the block's columns are sent), and to the normalisation sums ``sum_s h(s) K_n(s)``. The
    kernel values themselves are not returned. Top level, for the pool."""
    ia, ib, s_vals, H_cols, h_cols, n_max, n_rho, n_alpha, s_chunk, r_bins = args
    xr, wr = leggauss(n_rho)
    xa, wa = leggauss(n_alpha)
    a_lo, a_hi, b_lo, b_hi = r_bins[ia], r_bins[ia + 1], r_bins[ib], r_bins[ib + 1]
    K = np.empty((n_max + 1, len(s_vals)))
    for c in range(0, len(s_vals), s_chunk):
        K[:, c:c + s_chunk] = _kernel_pair(a_lo, a_hi, b_lo, b_hi, s_vals[c:c + s_chunk], n_max, xr, wr, xa, wa)
    return ia, ib, K @ h_cols, H_cols @ K.T


def _rdd_streamed(H, r_bins, s_grid, n_max, n_rho, n_alpha, s_chunk, num_nodes, normalise):
    """``sum_s H_r(s) K_n^{ab}(s)`` for every row r of ``H`` (R, n_s), as (R, n_max + 1, nr, nr), without
    building the table: each block of each bin pair is computed, contracted and discarded. The same
    kernel values and the same normalisation as ``_rdd_kernel_table``. The normalisation is linear in
    K, so it is applied to the contracted sums: with C_n = sum_s H K_n and S_n = sum_s h K_n,
    C_0 -> C_0 A_a A_b / S_0 and C_n -> C_n - (S_n / A_a A_b) C_0 (after the C_0 rescaling), exactly as
    ``K_0`` and ``K_n`` are changed there. Memory: one block per worker."""
    r_bins = np.asarray(r_bins, dtype=float)
    s_grid = np.asarray(s_grid, dtype=float)
    nr = len(r_bins) - 1
    R = H.shape[0]
    h = rdd_histogram_weights(s_grid)
    tasks = ((ia, ib, s_grid[sel], np.ascontiguousarray(H[:, sel]), h[sel], int(n_max), n_rho, n_alpha,
              s_chunk, r_bins) for ia, ib, sel in _pair_tasks(r_bins, s_grid, 8 * s_chunk))
    C = np.zeros((R, n_max + 1, nr, nr))
    S = np.zeros((n_max + 1, nr, nr))

    def collect(results):
        for ia, ib, S_part, C_part in results:
            S[:, ia, ib] += S_part
            C[:, :, ia, ib] += C_part

    if num_nodes > 1:
        # in bounded batches: the pool reads an iterable of tasks to its end at once, and the
        # histogram columns of every task would then sit in its queue together
        import itertools
        from . import worker_pool
        with worker_pool.active_pool(num_nodes) as pool:
            while True:
                batch = list(itertools.islice(tasks, 16 * num_nodes))
                if not batch:
                    break
                collect(pool.imap_unordered(_stream_task, batch, chunksize=2))
    else:
        collect(map(_stream_task, tasks))
    iu = np.triu_indices(nr)
    if normalise:
        A = np.pi * np.diff(r_bins ** 2)
        AA = np.outer(A, A)[iu]
        Cu, Su = C[:, :, iu[0], iu[1]], S[:, iu[0], iu[1]]
        Cu[:, 0] *= AA / Su[0]
        Cu[:, 1:] -= (Su[1:] / AA)[None] * Cu[:, :1]
        C[:, :, iu[0], iu[1]] = Cu
    C[:, :, iu[1], iu[0]] = C[:, :, iu[0], iu[1]]                       # K^{ab} = K^{ba}
    return C


def rdd_terms(H, r_bins, s_grid, n_max, nbar, n_rho=None, n_alpha=None, s_chunk=16, num_nodes=1, normalise=True,
              max_table_mb=None):
    """``RDD_n(r1, r2) = nbar sum_s H(s) K_|n|(r1, r2, s)`` for n = -n_max..n_max, for one histogram
    ``H`` (n_s,) with a scalar ``nbar``, or for several at once, ``H`` (R, n_s) with ``nbar`` (R,)
    (the full sample and every jackknife realisation).

    The kernel table ``K`` is built in full and cached (``rdd_kernel_table``) when it takes at most
    ``max_table_mb`` (default ``RDD_TABLE_MAX_MB``). A larger one is streamed bin pair by bin pair and
    never held in memory (``_rdd_streamed``). The two give the same values up to rounding, but the
    streamed kernel is recomputed on every call, so pass every histogram of a measurement in one call.

    Returns (2 n_max + 1, nr, nr) complex, or (R, 2 n_max + 1, nr, nr) complex for a 2D ``H``.
    """
    H = np.asarray(H, dtype=float)
    single = H.ndim == 1
    H2 = H[None] if single else H
    nb = np.broadcast_to(np.asarray(nbar, dtype=float), (H2.shape[0],))
    d_rho, d_alpha = kernel_quadrature(n_max)
    n_rho = d_rho if n_rho is None else int(n_rho)
    n_alpha = d_alpha if n_alpha is None else int(n_alpha)
    limit = RDD_TABLE_MAX_MB if max_table_mb is None else float(max_table_mb)
    if rdd_table_mb(r_bins, s_grid, n_max) <= limit:
        K = rdd_kernel_table(r_bins, s_grid, n_max, n_rho, n_alpha, s_chunk, num_nodes, normalise)
        pos = np.stack([np.einsum("nabs,s->nab", K, Hr) for Hr in H2])    # as rdd_from_histogram, row by row
    else:
        pos = _rdd_streamed(H2, r_bins, s_grid, int(n_max), n_rho, n_alpha, int(s_chunk), num_nodes, normalise)
    pos = nb[:, None, None, None] * pos
    out = np.concatenate([pos[:, :0:-1], pos], axis=1).astype(complex)
    return out[0] if single else out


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
