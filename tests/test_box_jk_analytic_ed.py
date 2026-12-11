"""
tests/test_box_jk_analytic_ed.py
================================
Milestone 4 of the 3D alignment work (plans/3D_ALIGNMENT_PLAN.md): the geometry of the 3D ED
shape-random term of the box jackknife (``box_jk_analytic.analytic_ed_terms``).

A shape galaxy at x with major axis a, next to the deleted sub-box C_k, keeps only the randoms
outside C_k. Over a full shell (r <= L/2) the integral of (a.s^)^2 - 1/3 vanishes, so the
retained randoms give minus the hole integral

    H_k(x; b) = int_b d^3s 1[x + s in C_k] [(a.s^)^2 - 1/3],

computed from the r-mu overlap machinery with the cos phi / sin phi arc moments and three
height kernels (rho^2/s^2, rho z/s^2, z^2/s^2).

Sections
--------
1. arc_integrals with first harmonics; the height-kernel antiderivatives
2. subbox_ed_overlap: exact identities (orthonormal triad, axis sign), partition over all
   sub-boxes (a full shell gives zero), simple configurations, brute-force Monte Carlo
3. analytic_ed_terms: the retained sums against the per-galaxy overlaps, chunking and worker
   processes, the half-box limit
"""

import numpy as np
import pytest

from measureia import box_jk_analytic as bja
import box_jk_reference as ref


BOXSIZE = 150.0
R_BINS = np.logspace(0, np.log10(60.0), 6)       # reaches beyond L_sub = 37.5 at N_jk = 64
V_B = 4 * np.pi / 3 * np.diff(R_BINS ** 3)


def _labels(points, L_subboxes, boxsize=BOXSIZE):
    i = np.floor(points / (boxsize / L_subboxes)).astype(int)
    return i[:, 0] * L_subboxes ** 2 + i[:, 1] * L_subboxes + i[:, 2]


# Quadrature accuracy of H, in units of V_b. The hole integrals themselves are up to ~6% of V_b in
# these configurations; measured |H - MC| <= 8e-4 V_b (16 nodes at N_jk = 8, 8 nodes from 27) and
# |sum_k H| <= 1e-4 V_b, so these bounds keep a factor ~2.5-10 of headroom.
H_ATOL = 2e-3
PARTITION_ATOL = 1e-3


def _mock(seed, n=60):
    rng = np.random.default_rng(seed)
    return rng.uniform(0, BOXSIZE, (n, 3)), rng.normal(size=(n, 3)), rng.uniform(0.5, 1.5, n)


# ---------------------------------------------------------------------------
# 1. Building blocks
# ---------------------------------------------------------------------------

class TestArcFirstHarmonics:

    @staticmethod
    def _numeric(r, ax, bx, ay, by, n=400_000):
        phi = (np.arange(n) + 0.5) * 2 * np.pi / n - np.pi
        x, y = r * np.cos(phi), r * np.sin(phi)
        inside = (x >= ax) & (x <= bx) & (y >= ay) & (y <= by)
        d = 2 * np.pi / n
        return (inside * np.cos(phi)).sum() * d, (inside * np.sin(phi)).sum() * d

    def test_matches_numeric_quadrature_on_random_rectangles(self):
        rng = np.random.default_rng(3)
        for _ in range(40):
            r = rng.uniform(1, 10)
            ax, ay = rng.uniform(-12, 8, 2)
            bx, by = ax + rng.uniform(0.5, 15), ay + rng.uniform(0.5, 15)
            got = bja.arc_integrals(r, ax, bx, ay, by, first_harmonics=True)[3:]
            want = self._numeric(r, ax, bx, ay, by)
            np.testing.assert_allclose(got, want, atol=1e-4)

    def test_full_circle_and_half_planes(self):
        I = bja.arc_integrals(2.0, -5, 5, -5, 5, first_harmonics=True)
        np.testing.assert_allclose(I[3:], [0.0, 0.0], atol=1e-14)
        # right half plane: int_{-pi/2}^{pi/2} cos = 2; upper half plane: int_0^pi sin = 2
        np.testing.assert_allclose(bja.arc_integrals(2.0, 0, 5, -5, 5, first_harmonics=True)[3], 2.0, rtol=1e-13)
        np.testing.assert_allclose(bja.arc_integrals(2.0, -5, 5, 0, 5, first_harmonics=True)[4], 2.0, rtol=1e-13)

    def test_second_harmonics_unchanged_by_the_flag(self):
        rng = np.random.default_rng(4)
        args = (rng.uniform(1, 10, 50), *rng.uniform(-12, 0, (2, 50)))
        r, ax, ay = args
        plain = bja.arc_integrals(r, ax, ax + 7, ay, ay + 9)
        with_first = bja.arc_integrals(r, ax, ax + 7, ay, ay + 9, first_harmonics=True)
        assert len(plain) == 3 and len(with_first) == 5
        for a, b in zip(plain, with_first[:3]):
            np.testing.assert_array_equal(a, b)


class TestHeightKernels:

    @pytest.mark.parametrize("kernel,f", [
        ("perp", lambda z, rho: rho ** 2 / (rho ** 2 + z ** 2)),
        ("cross", lambda z, rho: rho * z / (rho ** 2 + z ** 2)),
        ("los", lambda z, rho: z ** 2 / (rho ** 2 + z ** 2)),
    ])
    def test_antiderivative(self, kernel, f):
        z = np.linspace(-20, 20, 81)
        for rho in (0.3, 2.0, 15.0):
            h = 1e-5
            deriv = (bja._height_antiderivative(kernel, z + h, rho)
                     - bja._height_antiderivative(kernel, z - h, rho)) / (2 * h)
            np.testing.assert_allclose(deriv, f(z, rho), rtol=1e-7, atol=1e-9)

    def test_unknown_kernel_raises(self):
        with pytest.raises(ValueError, match="height kernel"):
            bja._height_antiderivative("nope", 1.0, 1.0)


# ---------------------------------------------------------------------------
# 2. Per-galaxy hole integral
# ---------------------------------------------------------------------------

class TestSubboxEDOverlap:

    def test_orthonormal_triad_sums_to_zero(self):
        """sum over an orthonormal triad of (a.s^)^2 is 1, so the three H add up to zero exactly
        (the moment weights cancel term by term, quadrature included)."""
        pts, axes, _ = _mock(5, 20)
        q, _ = np.linalg.qr(np.random.default_rng(6).normal(size=(3, 3)))
        for k in (0, 3, 7):
            total = sum(bja.subbox_ed_overlap(pts, np.tile(q[:, i], (20, 1)), k, 2, boxsize=BOXSIZE,
                                              r_bins=R_BINS) for i in range(3))
            np.testing.assert_allclose(total, 0.0, atol=1e-10 * V_B.max())

    def test_axis_sign_and_normalisation_do_not_matter(self):
        pts, axes, _ = _mock(7, 20)
        a = bja.subbox_ed_overlap(pts, axes, 5, 2, boxsize=BOXSIZE, r_bins=R_BINS)
        b = bja.subbox_ed_overlap(pts, -3.0 * axes, 5, 2, boxsize=BOXSIZE, r_bins=R_BINS)
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12 * V_B.max())

    @pytest.mark.parametrize("L_subboxes", [2, 3, 4])
    def test_full_shell_sums_to_zero(self, L_subboxes):
        pts, axes, _ = _mock(8 + L_subboxes, 15)
        total = sum(bja.subbox_ed_overlap(pts, axes, k, L_subboxes, boxsize=BOXSIZE, r_bins=R_BINS)
                    for k in range(L_subboxes ** 3))
        assert np.all(np.abs(total) <= PARTITION_ATOL * V_B[None])

    def test_distant_subbox_and_own_subbox(self):
        """A galaxy at the centre of its sub-box with shells inside it: zero hole integral in every
        other sub-box; in its own the shell is whole, so zero again (to quadrature accuracy)."""
        L_sub = BOXSIZE / 2
        x = np.array([[0.5 * L_sub] * 3])
        r_bins = np.array([1.0, 5.0, 20.0, 0.45 * L_sub])
        axis = np.array([[0.3, -0.5, 0.8]])
        for k in range(1, 8):
            np.testing.assert_array_equal(
                bja.subbox_ed_overlap(x, axis, k, 2, boxsize=BOXSIZE, r_bins=r_bins), 0.0)
        own = bja.subbox_ed_overlap(x, axis, 0, 2, boxsize=BOXSIZE, r_bins=r_bins)
        assert np.all(np.abs(own) <= PARTITION_ATOL * 4 * np.pi / 3 * np.diff(r_bins ** 3))

    @pytest.mark.parametrize("L_subboxes", [2, 3, 4])
    def test_matches_monte_carlo(self, L_subboxes):
        """Galaxies near sub-box edges and corners (incl. across the periodic boundary)."""
        L_sub = BOXSIZE / L_subboxes
        rng = np.random.default_rng(11 + L_subboxes)
        pts = np.array([[L_sub - 3.0, 0.5 * L_sub, 4.0],          # near a face and the periodic edge
                        [L_sub + 2.0, L_sub - 6.0, L_sub + 1.0],    # near a corner
                        [BOXSIZE - 5.0, 7.0, 0.5 * L_sub]])
        axes = rng.normal(size=(3, 3))
        largest = 0.0
        for k in rng.choice(L_subboxes ** 3, 4, replace=False):
            H = bja.subbox_ed_overlap(pts, axes, int(k), L_subboxes, boxsize=BOXSIZE, r_bins=R_BINS)
            for g in range(3):
                for b in range(len(R_BINS) - 1):
                    m, s = ref.mc_ed_overlap(pts[g], axes[g], int(k), L_subboxes, boxsize=BOXSIZE,
                                             r1=R_BINS[b], r2=R_BINS[b + 1], n=300_000, seed=100 * g + b)
                    assert abs(H[g, b] - m) <= 5 * s + H_ATOL * V_B[b], (g, k, b, H[g, b], m, s)
                    largest = max(largest, abs(m) / V_B[b])
        assert largest > 5 * H_ATOL       # the configurations do probe non-trivial overlaps


# ---------------------------------------------------------------------------
# 3. Per-realisation term
# ---------------------------------------------------------------------------

class TestAnalyticEDTerms:

    @pytest.mark.parametrize("L_subboxes", [2, 3])
    def test_retained_sum_of_per_galaxy_overlaps(self, L_subboxes):
        pts, axes, w = _mock(20 + L_subboxes, 40)
        lab = _labels(pts, L_subboxes)
        n_jk = L_subboxes ** 3
        got = bja.analytic_ed_terms(pts, axes, lab, L_subboxes, weight_shape=w, boxsize=BOXSIZE, r_bins=R_BINS)
        V = BOXSIZE ** 3
        for k in range(n_jk):
            keep = lab != k
            H = bja.subbox_ed_overlap(pts[keep], axes[keep], k, L_subboxes, boxsize=BOXSIZE, r_bins=R_BINS)
            want = -(w[keep, None] * H).sum(0) / (w[keep].sum() * (V - V / n_jk))
            np.testing.assert_allclose(got[k], want, rtol=1e-10, atol=1e-14 * np.abs(want).max())

    def test_chunk_size_does_not_change_the_result(self):
        pts, axes, w = _mock(30, 50)
        lab = _labels(pts, 2)
        a = bja.analytic_ed_terms(pts, axes, lab, 2, weight_shape=w, chunk_size=7, boxsize=BOXSIZE, r_bins=R_BINS)
        b = bja.analytic_ed_terms(pts, axes, lab, 2, weight_shape=w, chunk_size=10_000, boxsize=BOXSIZE,
                                  r_bins=R_BINS)
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12 * np.abs(b).max())

    def test_num_nodes_does_not_change_the_result(self):
        pts, axes, w = _mock(31, 70)
        lab = _labels(pts, 3)
        kw = dict(weight_shape=w, chunk_size=11, boxsize=BOXSIZE, r_bins=R_BINS)
        serial = bja.analytic_ed_terms(pts, axes, lab, 3, num_nodes=1, **kw)
        parallel = bja.analytic_ed_terms(pts, axes, lab, 3, num_nodes=2, **kw)
        np.testing.assert_allclose(parallel, serial, rtol=1e-12, atol=1e-12 * np.abs(serial).max())

    def test_unit_weights_by_default(self):
        pts, axes, _ = _mock(32, 30)
        lab = _labels(pts, 2)
        np.testing.assert_array_equal(
            bja.analytic_ed_terms(pts, axes, lab, 2, boxsize=BOXSIZE, r_bins=R_BINS),
            bja.analytic_ed_terms(pts, axes, lab, 2, weight_shape=np.ones(30), boxsize=BOXSIZE, r_bins=R_BINS))

    def test_empty_realisation_gives_zero(self):
        """All shape galaxies in one sub-box: deleting it leaves nothing."""
        pts = np.full((5, 3), 10.0) + np.arange(5)[:, None]
        axes = np.random.default_rng(0).normal(size=(5, 3))
        lab = _labels(pts, 2)
        out = bja.analytic_ed_terms(pts, axes, lab, 2, boxsize=BOXSIZE, r_bins=R_BINS)
        np.testing.assert_array_equal(out[lab[0]], 0.0)

    def test_r_max_beyond_half_box_raises(self):
        pts = np.array([[10.0, 20.0, 30.0]])
        r_bins = np.array([1.0, 10.0, 0.5 * BOXSIZE + 1.0])
        with pytest.raises(ValueError, match="half the box"):
            bja.analytic_ed_terms(pts, pts, _labels(pts, 2), 2, boxsize=BOXSIZE, r_bins=r_bins)
        with pytest.raises(ValueError, match="half the box"):
            bja.subbox_ed_overlap(pts, pts, 0, 2, boxsize=BOXSIZE, r_bins=r_bins)

    def test_kernels_need_rmu(self):
        pts = np.array([[10.0, 20.0, 30.0]])
        with pytest.raises(ValueError, match="rmu"):
            bja._retained_overlap_sums(pts, _labels(pts, 2), 2, [(np.ones(1), None, None)], boxsize=BOXSIZE,
                                       r_bins=R_BINS, bins2=np.array([-1.0, 1.0]), binning="rppi", reflect=False,
                                       rp_cut=0.0, chunk_size=10, kernels=["perp"])
