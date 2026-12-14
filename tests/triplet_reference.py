"""Independent brute-force references for the projected three-point correlations.

Deliberately written without the per-vertex factorisation of ``triplet_kernel``: every ordered
pair of legs ``(j, k)``, ``j != k``, of every vertex is visited explicitly and its value is
built from the triangle's own angles (``e_+ - i e_x`` about the bisector, TreeCorr's sign,
with the 2-point ``e_+`` / ``e_x`` of ``MeasureIABase.get_ellipticity_from_direction``), then projected on
``e^{-i n theta}``. Conventions are those of ``plans/3PCF_PLAN.md`` §2 (implementation sign).
O(N K^2): keep catalogues small.
"""
import numpy as np


def _legs_of(vertex, pos, *, L, r_bins, pi_max, los, not_los):
    """Indices, r bins and position angles of the legs of one vertex (2-point Pi convention)."""
    sep = vertex - pos                                  # vertex minus leg, as shape minus position
    sep = sep - L * np.round(sep / L)
    rp = np.hypot(sep[:, not_los[0]], sep[:, not_los[1]])
    pi = sep[:, los]
    keep = np.flatnonzero((rp >= r_bins[0]) & (rp < r_bins[-1]) & (pi >= -pi_max) & (pi < pi_max))
    rb = np.searchsorted(r_bins, rp[keep], side="right") - 1
    rb = np.minimum(rb, len(r_bins) - 2)
    phi = np.arctan2(-sep[keep, not_los[1]], -sep[keep, not_los[0]])   # angle of leg - vertex
    return keep, rb, phi


def triplets(pos_v, pos_l, w_l, *, L, r_bins, pi_max, n_max, los,
             vertex_weight, axis=None, e=None):
    """Brute-force multipoles. With ``axis``/``e`` (gg+): the vertex value is
    ``w_v (e_+ - i e_x)`` about the bisector; without (ggg): ``w_v``.

    Returns (2 n_max + 1, nr, nr) complex, modes -n_max..n_max.
    """
    not_los = [a for a in range(3) if a != los]
    nr = len(r_bins) - 1
    ns = np.arange(-n_max, n_max + 1)
    Z = np.zeros((len(ns), nr, nr), dtype=complex)
    for i in range(len(pos_v)):
        idx, rb, phi = _legs_of(pos_v[i], pos_l, L=L, r_bins=r_bins, pi_max=pi_max,
                                los=los, not_los=not_los)
        for a in range(len(idx)):
            for b in range(len(idx)):
                if a == b:
                    continue
                val = vertex_weight[i] * w_l[idx[a]] * w_l[idx[b]]
                if axis is not None:
                    beta = np.arctan2(axis[i, 1], axis[i, 0])
                    zeta = 0.5 * (phi[a] + phi[b])
                    # e_+ - i e_x about the bisector; the bisector's pi-ambiguity is harmless
                    # (2 zeta shifts by 2 pi only when phi_a + phi_b does).
                    val = val * e[i] * (np.cos(2 * (zeta - beta)) - 1j * np.sin(2 * (zeta - beta)))
                theta = phi[b] - phi[a]
                Z[:, rb[a], rb[b]] += val * np.exp(-1j * ns * theta)
    return Z


def two_point(pos_v, pos_l, w_l, *, L, r_bins, pi_max, los, vertex_weight, axis=None, e=None):
    """Brute-force two-point sums in one Pi slab: sum w_v w_j (e_+ - i e_x) or sum w_v w_j."""
    not_los = [a for a in range(3) if a != los]
    out = np.zeros(len(r_bins) - 1, dtype=complex)
    for i in range(len(pos_v)):
        idx, rb, phi = _legs_of(pos_v[i], pos_l, L=L, r_bins=r_bins, pi_max=pi_max,
                                los=los, not_los=not_los)
        val = vertex_weight[i] * w_l[idx]
        if axis is not None:
            beta = np.arctan2(axis[i, 1], axis[i, 0])
            val = val * e[i] * np.exp(-2j * (phi - beta))
        np.add.at(out, rb, val)
    return out
