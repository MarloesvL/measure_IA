r"""Triplet-accumulation kernel for the projected three-point correlations of a periodic box.

See ``plans/3PCF_PLAN.md`` and ``plans/3PCF_M0_DERIVATION.md``. This module holds the
three-point counting loop; it reuses ``pair_kernel``'s sample preparation (``SampleSet``,
``prepare_box_samples``) and its separation-binning rule (``separation_bin_scale``), and
changes nothing there.

Geometry
    A vertex galaxy ``i`` and two *leg* galaxies ``j`` and ``k`` from the position sample, with
    ``j != k``. Each leg is selected on its own: projected separation ``r_p(i, j)`` in one of
    the ``r_bins`` (bin ``r1`` for ``j``, ``r2`` for ``k``) and line-of-sight separation
    ``-pi_max <= Pi_ij < pi_max``, with ``Pi_ij = (x_i - x_j)`` along the line of sight (the
    2-point convention, shape minus position). The third side ``j-k`` is unconstrained.
    ``phi_j`` is the position angle of ``x_j - x_i`` in the ``(not_LOS[0], not_LOS[1])``
    frame (the frame the 2-point ``e_x`` sign is defined in) and ``theta = phi_k - phi_j``.

Statistics (``stats``)
    ``"gg+"``: the shape galaxy is the vertex. Its shape is projected on the bisector
    ``zeta = (phi_j + phi_k) / 2`` (the x-projection of Porth et al. 2024), and each triplet
    carries ``eps e^{-2 i zeta} = e_+ - i e_x`` about ``zeta``, with ``eps = e e^{2 i beta}`` and
    the 2-point ``e_+ = e cos 2(zeta - beta)`` (radial positive) and
    ``e_x = e sin 2(zeta - beta)``: TreeCorr's convention (see "Sign conventions" below).
    ``"ggg"``: a position galaxy is the vertex, with its weight. ``"both"``: both.

Multipoles
    ``Z(theta) = (1 / 2 pi) sum_n Z_n e^{i n theta}`` with
    ``Z_n(r1, r2) = sum_{i, j in r1, k in r2, j != k} f_i w_j w_k e^{-i n theta}``, which
    factorises per vertex with ``W_m(i, r) = sum_{j in r} w_j e^{i m phi_j}``:

    - gg+: ``SDD_n = sum_i w_i eps_i W_{n-1}(r1) W_{-n-1}(r2)``
    - ggg: ``DDD_n = sum_i w_i W_n(r1) W_{-n}(r2)``

    minus the ``j = k`` terms, which have ``theta = 0`` and so are the same for every ``n``
    and sit on the diagonal ``r1 = r2`` only. ``SDD_n`` equals the multipoles of TreeCorr's
    ``GNNCorrelation`` (``bin_type='LogMultipole'``, ``g1 + i g2 = eps``) exactly.

    The same per-vertex sums also give the two-point sums the analytic random terms need, in
    one ``Pi`` slab: ``SD(r) = sum_i w_i eps_i W_{-2}(i, r)`` (the 2-point ``S+D - i SxD``)
    and ``DD(r) = sum_i w_i W_0(i, r)`` (ordered pairs, position vertices).

Sign conventions (decided December 2026; locked by ``tests/test_triplet_kernel.py``)
    - ``eps = e (a_0 + i a_1)^2 = e e^{2 i beta}``, with ``a`` the unit projected major axis in
      the ``(not_LOS[0], not_LOS[1])`` frame and ``beta`` its angle in that frame.
    - Each gg+ triplet carries ``eps e^{-2 i zeta} = e_+ - i e_x`` about the bisector
      ``zeta``, where ``e_+ = e cos 2(zeta - beta)`` and ``e_x = e sin 2(zeta - beta)`` are the
      2-point definitions (``MeasureIABase.get_ellipticity_from_direction``: ``e_+`` radial
      positive, ``e_x`` with the sign of ``w_gx``). So ``Re Gamma`` is the + component with the
      sign of the package's ``w_g+``, and ``Im Gamma`` is **minus** the x component, i.e.
      opposite to the package's ``w_gx`` sign. Likewise ``SD = S+D - i SxD``.
    - This is TreeCorr's convention: ``SDD_n`` equals TreeCorr ``GNNCorrelation`` multipoles
      with ``g1 + i g2 = eps``, with no conjugation or sign change.
    - Radial alignment (major axis along the bisector) gives ``Re > 0``; tangential gives
      ``Re < 0``.
    - Vedder et al. 2026 (arXiv:2601.17914) and Porth et al. 2024 use
      ``-eps e^{-2 i zeta} = -e_+ + i e_x`` (tangential positive): their values are ``-1`` times
      ours, real and imaginary parts alike.
    - ``theta = phi_k - phi_j`` is counter-clockwise in the ``(not_LOS[0], not_LOS[1])`` frame;
      for ``LOS = 1`` that frame is ``(x, z)``, as in the 2-point code.

Nothing here divides by the responsivity: ``SDD`` and ``SD`` carry the raw ``e``, like the
2-point kernel's grids before its ``1 / (2R)``.
"""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional

import numpy as np
from scipy.spatial import KDTree

from .pair_kernel import separation_bin_scale

#: Accepted values of ``stats``; they mirror the method's corr types.
TRIPLET_STATS = ("gg+", "ggg", "both")


@dataclass
class TripletGrids:
    """Raw triplet multipoles and the matching two-point sums of one accumulation.

    ``n`` holds the mode indices ``-n_max .. n_max`` of the first axis of ``SDD``/``DDD``;
    the other two axes are ``(r1, r2)``. Fields of a statistic that was not requested are None.
    """
    n: np.ndarray
    SDD: Optional[np.ndarray] = None   # (2 n_max + 1, nr, nr) complex, gg+
    SD: Optional[np.ndarray] = None    # (nr,) complex, sum_i w_i eps_i W_{-2}(i, r) = S+D - i SxD
    DDD: Optional[np.ndarray] = None   # (2 n_max + 1, nr, nr) complex, ggg
    DD: Optional[np.ndarray] = None    # (nr,) float, sum_i w_i W_0(i, r), position vertices


def _validate(r_bins, pi_max, n_max, boxsize, stats, backend):
    if stats not in TRIPLET_STATS:
        raise ValueError(f"triplet_kernel: stats must be one of {TRIPLET_STATS}; got {stats!r}.")
    if backend not in ("tree", "brute"):
        raise ValueError(f"triplet_kernel: backend must be 'tree' or 'brute'; got {backend!r}.")
    r_bins = np.asarray(r_bins, dtype=float)
    if r_bins.ndim != 1 or len(r_bins) < 2 or np.any(np.diff(r_bins) <= 0):
        raise ValueError("triplet_kernel: r_bins must be a 1D increasing array of bin edges.")
    if r_bins[0] <= 0:
        raise ValueError("triplet_kernel: the smallest r_p bin edge must be > 0 "
                         "(the position angle of a leg at r_p = 0 is undefined).")
    if int(n_max) != n_max or n_max < 0:
        raise ValueError(f"triplet_kernel: n_max must be a non-negative integer; got {n_max!r}.")
    if pi_max <= 0:
        raise ValueError(f"triplet_kernel: pi_max must be > 0; got {pi_max!r}.")
    if r_bins[-1] > boxsize / 2 or pi_max > boxsize / 2:
        raise ValueError("triplet_kernel: r_max and pi_max must not exceed half the box size "
                         "(each leg needs a unique periodic image).")
    return r_bins


def _bin_index_fn(r_bins, binning):
    """r_p -> bin index, with the 2-point rule (``separation_bin_scale``, upper edge folded)."""
    scale_base = SimpleNamespace(r_min=r_bins[0], r_max=r_bins[-1], num_bins_r=len(r_bins) - 1,
                                 binning=binning)
    transform, width = separation_bin_scale(scale_base)
    offset = transform(r_bins[0]) / width
    nr = len(r_bins) - 1

    def index(rp):
        ind = np.floor(transform(rp) / width - offset).astype(int)
        ind[ind >= nr] = nr - 1
        return ind
    return index


def _vertex_legs(vpos, lpos, *, cand, boxsize, r_bins, pi_max, LOS_ind, not_LOS, bin_index):
    """Legs of a chunk of vertices: (local vertex, r bin, e^{i phi}, leg index).

    ``cand`` is a list (one entry per vertex) of candidate leg indices.
    """
    counts = np.fromiter((len(c) for c in cand), dtype=np.int64, count=len(cand))
    iv = np.repeat(np.arange(len(cand)), counts)
    if counts.sum() == 0:
        empty = np.zeros(0)
        return iv, iv.copy(), empty.astype(complex), iv.copy()
    j = np.concatenate([np.asarray(c, dtype=np.int64) for c in cand])
    sep = vpos[iv] - lpos[j]                      # 2-point convention: vertex minus leg
    sep -= boxsize * np.round(sep / boxsize)
    los = sep[:, LOS_ind]
    proj = -sep[:, not_LOS]                       # leg minus vertex, for the angle
    rp = np.sqrt(proj[:, 0] ** 2 + proj[:, 1] ** 2)
    keep = (rp >= r_bins[0]) & (rp < r_bins[-1]) & (los >= -pi_max) & (los < pi_max)
    iv, j, proj, rp = iv[keep], j[keep], proj[keep], rp[keep]
    u = (proj[:, 0] + 1j * proj[:, 1]) / rp       # e^{i phi}
    return iv, bin_index(rp), u, j


def _w_sums(nv, nr, iv, rb, u, w, m_max):
    """W[m] for m = 0..m_max, shape (m_max + 1, nv, nr); W_{-m} = conj(W_m) (real weights)."""
    cell = iv * nr + rb
    out = np.empty((m_max + 1, nv, nr), dtype=complex)
    z = w.astype(complex)
    for m in range(m_max + 1):
        out[m] = (np.bincount(cell, weights=z.real, minlength=nv * nr)
                  + 1j * np.bincount(cell, weights=z.imag, minlength=nv * nr)).reshape(nv, nr)
        z = z * u
    return out


def _w(W, m):
    return W[m] if m >= 0 else np.conj(W[-m])


def accumulate_triplets(sample_set, *, r_bins, pi_max, n_max, boxsize, stats="gg+",
                        binning="log", backend="tree", chunk_size=1000, pos_tree=None):
    """Accumulate the raw triplet multipoles of a periodic box.

    Parameters
    ----------
    sample_set : SampleSet
        From ``pair_kernel.prepare_box_samples`` (masks applied). ``gg+`` needs
        ``axis_direction`` (M, 2, unit projected axes in the ``not_LOS`` frame) and ``e``;
        ``ggg`` uses only positions and weights.
    r_bins : array_like
        Projected-separation bin edges of both legs; ``r_bins[0] > 0``.
    pi_max : float
        Per-leg line-of-sight cut, ``-pi_max <= Pi < pi_max``.
    n_max : int
        Largest multipole; modes ``-n_max .. n_max`` are returned.
    boxsize : float
        Periodic box size; ``r_bins[-1]`` and ``pi_max`` must not exceed half of it.
    stats : {"gg+", "ggg", "both"}
    binning : {"log", "linear"}
        How an ``r_p`` is turned into a bin index, as in the 2-point methods (the edges must be
        the matching log- or linear-spaced ones).
    backend : {"tree", "brute"}
        ``"tree"`` queries a periodic KD-tree on the positions (ball of radius
        ``sqrt(r_max^2 + pi_max^2)``); ``"brute"`` takes every position as a candidate.
        Both keep exactly the same legs, so the results agree to floating-point summation order.
    chunk_size : int
        Vertices per chunk (memory ~ ``chunk_size * len(r_bins) * n_max``).
    pos_tree : scipy.spatial.KDTree, optional
        A prebuilt periodic tree on ``sample_set.pos``.

    Returns
    -------
    TripletGrids
    """
    r_bins = _validate(r_bins, pi_max, n_max, boxsize, stats, backend)
    n_max = int(n_max)
    nr = len(r_bins) - 1
    bin_index = _bin_index_fn(r_bins, binning)
    LOS_ind, not_LOS = sample_set.LOS_ind, sample_set.not_LOS
    if LOS_ind is None:
        raise ValueError("triplet_kernel: the catalogue needs a line of sight (LOS).")
    lpos = np.asarray(sample_set.pos, dtype=float)
    lw = np.asarray(sample_set.weight, dtype=float)
    ns = np.arange(-n_max, n_max + 1)
    out = TripletGrids(n=ns)

    if backend == "tree" and pos_tree is None:
        pos_tree = KDTree(lpos % boxsize, boxsize=boxsize)
    query_r = np.sqrt(r_bins[-1] ** 2 + pi_max ** 2)
    geom = dict(boxsize=boxsize, r_bins=r_bins, pi_max=pi_max, LOS_ind=LOS_ind,
                not_LOS=not_LOS, bin_index=bin_index)

    def candidates(vchunk):
        if backend == "tree":
            return pos_tree.query_ball_point(vchunk % boxsize, query_r)
        everything = np.arange(len(lpos))
        return [everything] * len(vchunk)

    def run(vpos, vfac, spin2):
        """Sum the multipoles and the 2-point sum over all vertices; vfac = vertex factor."""
        m_max = n_max + 1 if spin2 else n_max
        m_max = max(m_max, 2 if spin2 else 0)
        Z = np.zeros((len(ns), nr, nr), dtype=complex)
        two = np.zeros(nr, dtype=complex)
        diag = np.arange(nr)
        for c0 in range(0, len(vpos), chunk_size):
            vc = vpos[c0:c0 + chunk_size]
            fc = vfac[c0:c0 + chunk_size]
            iv, rb, u, j = _vertex_legs(vc, lpos, cand=candidates(vc), **geom)
            if len(iv) == 0:
                continue
            wj = lw[j]
            W = _w_sums(len(vc), nr, iv, rb, u, wj, m_max)
            cell = iv * nr + rb
            if spin2:
                for t, n in enumerate(ns):
                    Z[t] += (fc[:, None] * _w(W, n - 1)).T @ _w(W, -n - 1)
                selfz = wj ** 2 * np.conj(u) ** 2                      # j = k: e^{-2 i phi_j}
                two += (fc[:, None] * np.conj(W[2])).sum(0)            # W_{-2}
            else:
                for t, n in enumerate(ns):
                    Z[t] += (fc[:, None] * _w(W, n)).T @ _w(W, -n)
                selfz = (wj ** 2).astype(complex)
                two += (fc[:, None] * W[0]).sum(0)
            S = (np.bincount(cell, weights=selfz.real, minlength=len(vc) * nr)
                 + 1j * np.bincount(cell, weights=selfz.imag, minlength=len(vc) * nr)).reshape(len(vc), nr)
            Z[:, diag, diag] -= (fc[:, None] * S).sum(0)[None, :]
        return Z, two

    if stats in ("gg+", "both"):
        if sample_set.axis_direction is None or sample_set.e is None:
            raise ValueError("triplet_kernel: gg+ needs the shape sample's axis_direction and e.")
        a = np.asarray(sample_set.axis_direction, dtype=float)
        eps = np.asarray(sample_set.e, dtype=float) * (a[:, 0] + 1j * a[:, 1]) ** 2
        vfac = np.asarray(sample_set.weight_shape, dtype=float) * eps
        vfac[~np.isfinite(vfac)] = 0.0                                 # as the 2-point e_+ NaN rule
        out.SDD, out.SD = run(np.asarray(sample_set.pos_shape, dtype=float), vfac, True)
    if stats in ("ggg", "both"):
        Z, two = run(lpos, lw.astype(complex), False)
        out.DDD, out.DD = Z, two.real
    return out
