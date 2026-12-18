"""
Cross-package validation tests.

Compares measureia results on the synthetic radial-alignment mock against
committed reference outputs produced by external packages (halotools,
treecorr) via the scripts in validation/. The external packages are NOT
needed to run these tests — only the committed reference files are.

If a reference file is missing (e.g. freshly cloned before the validation
scripts were ever run with the external package installed), the
corresponding tests are skipped, not failed.
"""

import os
import sys

import h5py
import numpy as np
import pytest

_VALIDATION_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "validation")
sys.path.insert(0, _VALIDATION_DIR)

import run_box_halotools as box_halotools
import run_box_shape_shape_halotools as box_shape_shape
import run_box_3d_halotools as box_3d
import run_box_cov_bridge as box_cov_bridge
import run_box_corrpc_cov as box_corrpc_cov
import run_box_multipoles_corrpc as box_multipoles
import run_lightcone_corrpc as lc_corrpc
import run_lightcone_corrpc_cov as lc_corrpc_cov
import run_lightcone_multipoles_corrpc as lc_multipoles
import run_lightcone_multipoles_corrpc_cov as lc_mp_corrpc_cov
import run_lightcone_treecorr as lc_treecorr
import run_lightcone_shape_shape_treecorr as lc_shape_shape
import run_lightcone_treecorr_cov as lc_treecorr_cov
import run_plane_parallel as plane_parallel
import run_3pcf_treecorr as box_3pcf_treecorr
from measureia.mocks import (radial_alignment_box_mock, responsivity,
                             radial_alignment_lightcone_mock, radial_alignment_box_mock_3d)

_BOX_REF = box_halotools.REFERENCE_FILE
_BOX_SS_REF = box_shape_shape.REFERENCE_FILE
_BOX_3D_REF = box_3d.REFERENCE_FILE
_LC_REF = lc_treecorr.REFERENCE_FILE
_LC_SS_REF = lc_shape_shape.REFERENCE_FILE
_BOX_3PCF_REF = box_3pcf_treecorr.REFERENCE_FILE


def _reference_patches(reference_file, ia, data, randoms, num_jk, seed):
    """Jackknife patches for a covariance comparison.

    The external code's covariance in a reference file was computed with one
    specific patch assignment, so the comparison is only meaningful against
    those same patches. They are stored in the reference file for exactly this
    reason — reading them back keeps the test independent of how measureia
    happens to generate patches today. Falls back to generating them when a
    reference predates the stored labels.
    """
    with h5py.File(reference_file, "r") as f:
        if "patches" in f:
            return {key: f["patches"][key][:] for key in f["patches"]}
    patches = ia.assign_jackknife_patches(data, randoms, num_jk, seed=seed)
    if "randoms_position" not in patches:
        patches["randoms_position"] = patches["randoms"]
        patches["randoms_shape"] = patches["randoms"]
    return patches

requires_box_reference = pytest.mark.skipif(
    not os.path.exists(_BOX_REF),
    reason="no committed halotools reference outputs; run "
           "validation/run_box_halotools.py with halotools installed first",
)


@pytest.fixture(scope="module")
def box_measureia_results(tmp_path_factory):
    """measureia w_g+ / w_gg on the validation mock (same config as the script)."""
    mock = radial_alignment_box_mock()
    out = str(tmp_path_factory.mktemp("validation") / "box_halotools_mock.hdf5")
    rp, w_g_plus, w_gg = box_halotools.run_measureia(mock, out)
    return {"rp": rp, "w_g_plus": w_g_plus, "w_gg": w_gg,
            "R": responsivity(mock)}


@requires_box_reference
class TestBoxAgainstHalotools:
    def test_reference_binning_matches(self, box_measureia_results):
        with h5py.File(_BOX_REF, "r") as f:
            rp_bins = f["rp_bins"][:]
            assert f.attrs["pi_max"] == box_halotools.PI_MAX
        expected = np.logspace(np.log10(box_halotools.RP_LIMS[0]),
                               np.log10(box_halotools.RP_LIMS[1]),
                               box_halotools.NUM_BINS_RP + 1)
        np.testing.assert_allclose(rp_bins, expected, rtol=1e-10)

    def test_w_g_plus_matches_halotools_up_to_2R(self, box_measureia_results):
        """measureia w_g+ times the responsivity 2R equals halotools w_g+."""
        with h5py.File(_BOX_REF, "r") as f:
            wgp_halotools = f["w_g_plus"][:]
        wgp_measureia = box_measureia_results["w_g_plus"]
        R = box_measureia_results["R"]
        np.testing.assert_allclose(wgp_measureia * 2 * R, wgp_halotools,
                                   rtol=1e-10, atol=1e-12)

    def test_w_gg_matches_halotools(self, box_measureia_results):
        with h5py.File(_BOX_REF, "r") as f:
            wgg_halotools = f["w_gg"][:]
        np.testing.assert_allclose(box_measureia_results["w_gg"], wgg_halotools,
                                   rtol=1e-10, atol=1e-12)


requires_box_shape_shape_reference = pytest.mark.skipif(
    not os.path.exists(_BOX_SS_REF),
    reason="no committed halotools shape-shape reference outputs; run "
           "validation/run_box_shape_shape_halotools.py with halotools installed first",
)


def _q_responsivity(q):
    e = (1 - q ** 2) / (1 + q ** 2)
    return np.mean(1 - e ** 2 / 2.0)


@pytest.fixture(scope="module")
def box_shape_shape_results(tmp_path_factory):
    """measureia shape-shape on the validation mock, auto and cross."""
    mock = radial_alignment_box_mock(density_shapes=True)
    tmp = tmp_path_factory.mktemp("validation")
    rp, w_pp, w_xx, w_px = box_shape_shape.run_measureia(
        mock, str(tmp / "box_shape_shape_mock.hdf5"))
    _, x_pp, x_xx, x_px = box_shape_shape.run_measureia(
        mock, str(tmp / "box_shape_shape_cross.hdf5"), cross=True)
    return {"rp": rp, "w_plus_plus": w_pp, "w_cross_cross": w_xx,
            "w_plus_cross": w_px, "R": responsivity(mock),
            "cross_w_plus_plus": x_pp, "cross_w_plus_cross": x_px,
            "R_density": _q_responsivity(mock["q_density_sample"])}


@requires_box_shape_shape_reference
class TestBoxShapeShapeAgainstHalotools:
    """w_++ against halotools ii_plus_projected, on the shape sample's II
    auto-correlation.

    Only w_++ is enforced. halotools' ii_minus_projected depends on the *sign*
    of the orientation vectors, a degree of freedom with no physical meaning --
    flipping a random half of the signs leaves ii_plus bit-identical and moves
    ii_minus by 113%, while both measureia products are bit-identical. Four
    other explanations (different pair set, a global sign convention, ii_minus
    being xi_- rather than xi_xx, and a particular input convention) were tested
    and ruled out; see validation/README.md.

    Note this does NOT validate measureia's w_xx: invariance is necessary but
    not sufficient, and a statistic can be convention-independent and still
    wrong. w_xx has no external validation yet -- treecorr's xi_+/xi_- is the
    intended reference.
    """

    def test_reference_binning_matches(self, box_shape_shape_results):
        with h5py.File(_BOX_SS_REF, "r") as f:
            rp_bins = f["rp_bins"][:]
            assert f.attrs["pi_max"] == box_shape_shape.PI_MAX
        expected = np.logspace(np.log10(box_shape_shape.RP_LIMS[0]),
                               np.log10(box_shape_shape.RP_LIMS[1]),
                               box_shape_shape.NUM_BINS_RP + 1)
        np.testing.assert_allclose(rp_bins, expected, rtol=1e-10)

    def test_w_plus_plus_matches_halotools_up_to_2R_squared(self, box_shape_shape_results):
        """A shape-shape product carries one responsivity factor per sample.

        Both slots hold the same catalogue here, so the factor is (2R)^2.
        halotools applies no responsivity at all.
        """
        with h5py.File(_BOX_SS_REF, "r") as f:
            wpp_halotools = f["w_plus_plus"][:]
        R = box_shape_shape_results["R"]
        np.testing.assert_allclose(
            box_shape_shape_results["w_plus_plus"] * (2 * R) ** 2, wpp_halotools,
            rtol=1e-10, atol=1e-12)

    def test_cross_correlation_matches_halotools(self, box_shape_shape_results):
        """The genuine two-catalogue cross correlation, not just the auto case.

        Density sample (centrals + satellites, carrying their own shapes) against
        the shape sample (satellites). The two samples now have *different*
        responsivities, so the factor is (2R_shape)(2R_density) rather than
        (2R)^2 -- which is the part of the estimator this test actually pins
        down beyond the auto case.
        """
        with h5py.File(_BOX_SS_REF, "r") as f:
            if "cross_w_plus_plus" not in f:
                pytest.skip("reference file predates the cross comparison; "
                            "rerun validation/run_box_shape_shape_halotools.py")
            wpp_halotools = f["cross_w_plus_plus"][:]
        resp = (2 * box_shape_shape_results["R"]) * (2 * box_shape_shape_results["R_density"])
        np.testing.assert_allclose(
            box_shape_shape_results["cross_w_plus_plus"] * resp, wpp_halotools,
            rtol=1e-10, atol=1e-12)

    def test_cross_differs_from_auto(self, box_shape_shape_results):
        """Guard: the cross test would be vacuous if it silently ran the auto case."""
        auto = box_shape_shape_results["w_plus_plus"]
        cross = box_shape_shape_results["cross_w_plus_plus"]
        assert not np.allclose(auto, cross, rtol=1e-3)

    def test_two_responsivities_actually_differ(self, box_shape_shape_results):
        """Guard on the (2R_s)(2R_d) factor above: if the two samples happened to
        share a responsivity, the cross test could not distinguish it from (2R)^2."""
        assert box_shape_shape_results["R"] != box_shape_shape_results["R_density"]

    def test_signal_is_non_null(self, box_shape_shape_results):
        """Guard: agreement on an all-zero signal would prove nothing."""
        assert np.max(np.abs(box_shape_shape_results["w_plus_plus"])) > 1.0

    def test_parity_null_is_small(self, box_shape_shape_results):
        """w_+x is the parity-odd null and should be far below w_++."""
        w_pp = np.abs(box_shape_shape_results["w_plus_plus"])
        w_px = np.abs(box_shape_shape_results["w_plus_cross"])
        assert np.max(w_px) < 0.25 * np.max(w_pp)


requires_box_3pcf_reference = pytest.mark.skipif(
    not os.path.exists(_BOX_3PCF_REF),
    reason="no committed TreeCorr 3PCF reference outputs; run "
           "validation/run_3pcf_treecorr.py reference with treecorr installed first",
)


@pytest.fixture(scope="module")
def box_3pcf_results():
    """measure_3pcf's raw SDD_n and DDD_n on the 3PCF reference catalogue (single core)."""
    return box_3pcf_treecorr.run_measureia_reference(threads=1)


@requires_box_3pcf_reference
class TestBox3PCFAgainstTreecorr:
    """Raw triplet multipoles of measure_3pcf against TreeCorr's GNN / NNN LogMultipole.

    TreeCorr has no periodic box with a line-of-sight window. So the box is placed far away on the
    sky, the legs are padded with periodic images, and metric='Rperp' with min/max_rpar = -/+ Pi
    gives the per-leg Pi cut. Galaxies whose pairs fall within 1e-5 of a bin edge are dropped,
    because the sky placement moves separations by about 1e-6 (validation/run_3pcf_treecorr.py,
    plans/3PCF_M4_DESIGN.md). The agreement is about 1e-7 of each mode's largest value; it is
    limited by the sky placement, not by measureia."""

    def test_reference_binning_matches(self):
        with h5py.File(_BOX_3PCF_REF, "r") as f:
            np.testing.assert_allclose(f["r_bins"][:], box_3pcf_treecorr.reference_r_bins(), rtol=1e-12)
            assert f.attrs["n_max"] == box_3pcf_treecorr.REF["n_max"]

    @pytest.mark.parametrize("key", ["SDD", "DDD"])
    def test_raw_multipoles_match_treecorr(self, box_3pcf_results, key):
        with h5py.File(_BOX_3PCF_REF, "r") as f:
            ref = f[key][:]
        ours = box_3pcf_results[key]
        assert ours.shape == ref.shape
        # every mode n = -n_max..n_max (TreeCorr's sign, no conjugation), relative to its own scale
        for n in range(ref.shape[0]):
            scale = np.abs(ref[n]).max()
            assert np.abs(ours[n] - ref[n]).max() <= 1e-5 * scale, n
        assert np.abs(ours - ref).max() <= 1e-6 * np.abs(ref).max()


requires_box_3d_reference = pytest.mark.skipif(
    not os.path.exists(_BOX_3D_REF),
    reason="no committed halotools 3D reference outputs; run "
           "validation/run_box_3d_halotools.py with halotools installed first",
)


@pytest.fixture(scope="module")
def box_3d_results(tmp_path_factory):
    """measureia measure_xi_3d on the 3D validation mock, unweighted and weighted."""
    mock = radial_alignment_box_mock_3d(density_shapes=True)
    tmp = tmp_path_factory.mktemp("validation")
    return {weighted: box_3d.run_measureia(mock, str(tmp / f"box_3d_{weighted}.hdf5"), weighted=weighted)
            for weighted in (False, True)}


@requires_box_3d_reference
class TestBox3DAgainstHalotools:
    """measure_xi_3d against halotools ed_3d / ee_3d / tpcf. The definitions are identical (no
    responsivity or other conversion factor), so the agreement is to float precision."""

    def test_reference_binning_matches(self):
        with h5py.File(_BOX_3D_REF, "r") as f:
            np.testing.assert_allclose(f["r_bins"][:], box_3d.r_bins(), rtol=1e-12)

    @pytest.mark.parametrize("weighted,prefix", [(False, ""), (True, "weighted_")])
    @pytest.mark.parametrize("key", ["ED", "EE"])
    def test_pair_means_match_halotools(self, box_3d_results, weighted, prefix, key):
        with h5py.File(_BOX_3D_REF, "r") as f:
            ref = f[prefix + key][:]
        np.testing.assert_allclose(box_3d_results[weighted][key], ref, rtol=1e-10, atol=1e-13)

    def test_xi_gg_matches_halotools(self, box_3d_results):
        with h5py.File(_BOX_3D_REF, "r") as f:
            ref = f["xi_gg"][:]
        np.testing.assert_allclose(box_3d_results[False]["xi_gg"], ref, rtol=1e-10, atol=1e-12)

    def test_weights_change_the_result(self, box_3d_results):
        """Otherwise the weighted comparison would not test the weights."""
        for key in ("ED", "EE"):
            assert np.max(np.abs(box_3d_results[True][key] - box_3d_results[False][key])) > 1e-3

    def test_signal_is_non_null(self, box_3d_results):
        """Radially aligned satellites: a clearly positive ED and EE on one-halo scales."""
        res = box_3d_results[False]
        one_halo = (res["r"] > 0.5) & (res["r"] < 2.0)   # EE falls off faster than ED
        assert np.all(res["ED"][one_halo] > 0.05)
        assert np.all(res["EE"][one_halo] > 0.05)
        assert res["xi_gg"][0] > 10.0

    def test_xi_ed_is_ed_times_one_plus_xi_gg(self, box_3d_results):
        res = box_3d_results[False]
        np.testing.assert_allclose(res["xi_ED"], res["ED"] * (1 + res["xi_gg"]), rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(res["xi_EE"], res["EE"] * (1 + res["xi_gg"]), rtol=1e-12, atol=1e-14)


class TestShapeShapeOrientationSignInvariance:
    """measureia's shape-shape products do not depend on the arbitrary sign of
    the orientation vectors, and halotools' ii_minus does.

    The first half locks the Milestone-0 projection fix at the level of the
    public estimator; the second documents why w_xx cannot be enforced against
    halotools. Neither needs halotools installed for the measureia half.
    """

    @staticmethod
    def _flip(mock, seed=0):
        flipped = dict(mock)
        rng = np.random.default_rng(seed)
        signs = rng.choice([-1.0, 1.0], len(mock["Axis_Direction"]))
        flipped["Axis_Direction"] = mock["Axis_Direction"] * signs[:, None]
        return flipped

    def test_measureia_products_are_invariant(self, tmp_path):
        mock = radial_alignment_box_mock()
        a = box_shape_shape.run_measureia(mock, str(tmp_path / "a.hdf5"))
        b = box_shape_shape.run_measureia(self._flip(mock), str(tmp_path / "b.hdf5"))
        for got, want, name in zip(b[1:], a[1:], ("w_++", "w_xx", "w_+x")):
            np.testing.assert_array_equal(got, want, err_msg=name)
        assert np.max(np.abs(a[1])) > 1.0, "w_++ is trivially zero"

    def test_halotools_ii_minus_is_not_invariant(self, tmp_path):
        """Documents the premise of the w_xx exclusion above.

        If halotools ever makes ii_minus sign-invariant, this test fails and
        w_xx can be enforced against it too -- which is the point of pinning it.
        """
        pytest.importorskip("halotools")
        mock = radial_alignment_box_mock()
        rp_bins = np.logspace(np.log10(box_shape_shape.RP_LIMS[0]),
                              np.log10(box_shape_shape.RP_LIMS[1]),
                              box_shape_shape.NUM_BINS_RP + 1)
        pp_a, xx_a = box_shape_shape.run_halotools(mock, rp_bins)
        pp_b, xx_b = box_shape_shape.run_halotools(self._flip(mock), rp_bins)
        np.testing.assert_array_equal(pp_a, pp_b)          # ii_plus is invariant
        assert not np.allclose(xx_a, xx_b, rtol=1e-6), (
            "halotools ii_minus is now orientation-sign invariant; w_xx can be "
            "enforced against it, and the exclusion above should be removed")


requires_lc_shape_shape_reference = pytest.mark.skipif(
    not os.path.exists(_LC_SS_REF),
    reason="no committed treecorr shape-shape reference outputs; run "
           "validation/run_lightcone_shape_shape_treecorr.py with treecorr installed first",
)


@pytest.fixture(scope="module")
def lc_shape_shape_results(tmp_path_factory):
    """measureia shape-shape sums on the lightcone mock (same config as the script)."""
    data, randoms, dist = lc_shape_shape.build_catalogues()
    tmp = tmp_path_factory.mktemp("validation_lc_ss")
    out = str(tmp / "lc_shape_shape_mock.hdf5")
    rp, SpSp, SxSx, w_pp, w_xx, w_px = lc_shape_shape.run_measureia(
        data, randoms, out, str(tmp))
    return {"rp": rp, "SplusSplus": SpSp, "ScrossScross": SxSx,
            "w_plus_plus": w_pp, "w_cross_cross": w_xx, "w_plus_cross": w_px}


@requires_lc_shape_shape_reference
class TestLightconeShapeShapeAgainstTreecorr:
    """w_++ AND w_xx against treecorr GG, on the shape sample's II auto-correlation.

    This is the leg that validates the cross-cross signal: treecorr works with
    spin-2 shear components, so xi_+ = xi_tt + xi_xx and xi_- = xi_tt - xi_xx
    are well defined and free of the orientation-sign ambiguity that makes
    halotools' ii_minus unusable as a reference (see
    TestBoxShapeShapeAgainstHalotools).

    The comparison is at the level of the raw pair sums, which isolates the
    projection: no RR, no estimator, no Pi integral in between.

    The only convention difference is the separation *magnitude* (treecorr's
    Rperp vs measureia's midpoint-LOS), which migrates pairs near bin edges.
    The projection direction is NOT a difference: measureia's
    midpoint-LOS-perpendicular direction equals treecorr's great-circle bearing
    exactly -- see test_projection_direction_is_the_great_circle_bearing in
    tests/test_pair_kernel_shape_shape.py, and validation/README.md for the
    proof.
    """

    #: The two codes' separation and projection definitions differ by curvature
    #: terms, which grow with the pair opening angle, so the residual grows with
    #: rp rather than with sparseness -- measured on this mock the outermost bin
    #: has the MOST pairs (7200 vs 3014 in the next one in) and the worst
    #: agreement. Hence a scale-split rather than a count-split.
    _INNER = slice(0, 7)     # rp <~ 10 Mpc: agreement <= 7e-3
    _OUTER = slice(7, None)  # rp ~ 16 Mpc:  agreement <= 5.3e-2
    _RTOL_INNER = 1e-2
    _RTOL_OUTER = 1e-1

    def test_reference_binning_matches(self, lc_shape_shape_results):
        with h5py.File(_LC_SS_REF, "r") as f:
            rp_bins = f["rp_bins"][:]
            assert f.attrs["pi_max"] == lc_shape_shape.PI_MAX
        expected = np.logspace(np.log10(lc_shape_shape.RP_LIMS[0]),
                               np.log10(lc_shape_shape.RP_LIMS[1]),
                               lc_shape_shape.NUM_BINS_RP + 1)
        np.testing.assert_allclose(rp_bins, expected, rtol=1e-10)

    @pytest.mark.parametrize("key", ["SplusSplus", "ScrossScross"])
    def test_raw_sums_match_treecorr(self, lc_shape_shape_results, key):
        """Both II products against treecorr GG, at the raw pair-sum level.

        ScrossScross is the one that validates w_xx. Nothing else in the suite
        confirms the cross-cross sign or amplitude: halotools cannot serve as a
        reference for it, and measureia's own invariance tests are necessary but
        not sufficient.
        """
        with h5py.File(_LC_SS_REF, "r") as f:
            tc = f[key][:].sum(axis=1)
        mia = lc_shape_shape_results[key].sum(axis=1)
        np.testing.assert_allclose(mia[self._INNER], tc[self._INNER],
                                   rtol=self._RTOL_INNER,
                                   err_msg=f"{key}, rp <~ 10 Mpc")
        np.testing.assert_allclose(mia[self._OUTER], tc[self._OUTER],
                                   rtol=self._RTOL_OUTER,
                                   err_msg=f"{key}, outermost rp bin")

    def test_cross_cross_signal_is_non_null_and_changes_sign(self,
                                                             lc_shape_shape_results):
        """Guard on the test above.

        Agreement would be trivial on a null signal, and a sign error would be
        invisible if the signal never left one side of zero. This mock's
        xi_xx does both.
        """
        tc_file = h5py.File(_LC_SS_REF, "r")
        tc = tc_file["ScrossScross"][:].sum(axis=1)
        tc_file.close()
        assert np.max(np.abs(tc)) > 1.0
        assert np.min(tc) < 0 < np.max(tc), "signal never changes sign"

    def test_parity_null_is_small(self, lc_shape_shape_results):
        w_pp = np.abs(lc_shape_shape_results["w_plus_plus"])
        w_px = np.abs(lc_shape_shape_results["w_plus_cross"])
        assert np.max(w_px) < 0.1 * np.max(w_pp)


requires_lc_reference = pytest.mark.skipif(
    not os.path.exists(_LC_REF),
    reason="no committed treecorr reference outputs; run "
           "validation/run_lightcone_treecorr.py with treecorr installed first",
)


@pytest.fixture(scope="module")
def lc_measureia_results(tmp_path_factory):
    """measureia lightcone w_g+ / w_gg on the validation mock (same config
    as run_lightcone_treecorr.py)."""
    data, randoms, info, dist = lc_treecorr.build_catalogues()
    tmp = tmp_path_factory.mktemp("validation_lc")
    out = str(tmp / "lc_treecorr_mock.hdf5")
    ia, rp, w_g_plus, w_gg = lc_treecorr.run_measureia(data, randoms, out, str(tmp) + "/")
    return {"rp": rp, "w_g_plus": w_g_plus, "w_gg": w_gg,
            "r_bins": ia.r_bins, "pi_bins": ia.pi_bins}


@requires_lc_reference
class TestLightconeAgainstTreecorr:
    """Agreement is close but not machine precision: treecorr's Rperp
    separation definition differs from measureia's midpoint-LOS one by
    curvature terms, so a few pairs migrate bins. The shear projection itself
    is identical (both use each shape's own frame, along the great-circle
    bearing). On this mock: w_g+ agrees to <~2e-5 (relative) in the
    high-signal bins and ~1e-9 where no pair migrates, w_gg to <=0.5%; the
    atol term covers the near-zero outer bins."""

    def test_reference_binning_matches(self, lc_measureia_results):
        with h5py.File(_LC_REF, "r") as f:
            np.testing.assert_allclose(f["r_bins"][:], lc_measureia_results["r_bins"],
                                       rtol=1e-10)
            np.testing.assert_allclose(f["pi_bins"][:], lc_measureia_results["pi_bins"],
                                       rtol=1e-10)

    def test_w_g_plus_matches_treecorr(self, lc_measureia_results):
        with h5py.File(_LC_REF, "r") as f:
            wgp_treecorr = f["w_g_plus"][:]
        np.testing.assert_allclose(lc_measureia_results["w_g_plus"], wgp_treecorr,
                                   rtol=5e-3, atol=0.05)

    def test_w_gg_matches_treecorr(self, lc_measureia_results):
        with h5py.File(_LC_REF, "r") as f:
            wgg_treecorr = f["w_gg"][:]
        np.testing.assert_allclose(lc_measureia_results["w_gg"], wgg_treecorr,
                                   rtol=5e-3, atol=0.05)


@pytest.fixture(scope="module")
def plane_parallel_results(tmp_path_factory):
    """Box and lightcone measurements of the identical (margin) mock,
    plus the responsivity — see validation/run_plane_parallel.py."""
    mock = plane_parallel.build_mock()
    tmp = tmp_path_factory.mktemp("validation_pp")
    box = plane_parallel.run_box(mock, str(tmp / "pp_box.hdf5"))
    lc = plane_parallel.run_lightcone(mock, str(tmp / "pp_lc.hdf5"), str(tmp) + "/")
    return {"box": box, "lc": lc, "R": responsivity(mock)}


class TestPlaneParallelConsistency:
    """The box pipeline (validated against halotools at machine precision)
    and the lightcone pipeline (validated against treecorr) must agree on
    the identical catalogue in the plane-parallel limit.

    Known, intended differences (see validation/run_plane_parallel.py):
    the box divides S+ terms by the responsivity 2R, the lightcone does
    not; and the box's analytic RR assumes a periodic box while the
    lightcone's empirical randoms live in a bounded window. The tests
    below compare pair counts directly and the w statistics with the RR
    difference removed. The first and last separation bins are excluded
    where their pair counts are too small (single pair migrations between
    bins move them by several percent)."""

    def test_DD_pair_counts_agree(self, plane_parallel_results):
        box, lc = plane_parallel_results["box"], plane_parallel_results["lc"]
        ratio = lc["DD"].sum(axis=1) / box["DD"].sum(axis=1)
        np.testing.assert_allclose(ratio, 1.0, atol=0.025)

    def test_SplusD_agrees_up_to_2R(self, plane_parallel_results):
        """The raw S+D sums differ by exactly the responsivity factor 2R."""
        box, lc = plane_parallel_results["box"], plane_parallel_results["lc"]
        R = plane_parallel_results["R"]
        ratio = lc["SplusD"].sum(axis=1) / box["SplusD"].sum(axis=1) / (2 * R)
        np.testing.assert_allclose(ratio[1:7], 1.0, atol=0.03)

    def test_w_gg_agrees_with_matched_RR(self, plane_parallel_results):
        box, lc = plane_parallel_results["box"], plane_parallel_results["lc"]
        _, wgg_ana = plane_parallel.lightcone_w_with_analytic_RR(
            box, lc, plane_parallel_results["R"])
        np.testing.assert_allclose(wgg_ana / box["w_gg"], 1.0, atol=0.04)

    def test_w_g_plus_agrees_with_matched_RR(self, plane_parallel_results):
        box, lc = plane_parallel_results["box"], plane_parallel_results["lc"]
        wgp_ana, _ = plane_parallel.lightcone_w_with_analytic_RR(
            box, lc, plane_parallel_results["R"])
        np.testing.assert_allclose((wgp_ana / box["w_g_plus"])[1:6], 1.0, atol=0.05)


_COV_REF = os.path.join(_VALIDATION_DIR, "reference_outputs", "lightcone_treecorr_cov.hdf5")

requires_cov_reference = pytest.mark.skipif(
    not os.path.exists(_COV_REF),
    reason="no committed treecorr jackknife covariance reference; run "
           "validation/run_lightcone_treecorr_cov.py with treecorr installed first",
)


@requires_cov_reference
class TestJackknifeCovarianceAgainstTreecorr:
    """measureia's jackknife covariance vs an explicit delete-one-patch
    jackknife built from treecorr counts, using the identical (seeded)
    kmeans patch assignment — see validation/run_lightcone_treecorr_cov.py.
    Both compute the same deterministic statistic, so agreement is limited
    only by the estimator-level differences (~1e-5 on w_g+)."""

    @pytest.fixture(scope="class")
    def cov_results(self, tmp_path_factory):
        import run_lightcone_treecorr_cov as v
        data, randoms, info, dist = v.build_catalogues()
        tmp = tmp_path_factory.mktemp("validation_cov")
        out = str(tmp / "cov_mia.hdf5")
        ia = v.make_measureia(data, randoms, out)
        patches = _reference_patches(_COV_REF, ia, data, randoms,
                                     v.NUM_JK, v.PATCH_SEED)
        if os.path.exists(out):
            os.remove(out)
        ia, mia = v.run_measureia_jk(data, randoms, patches, out, str(tmp) + "/")
        with h5py.File(_COV_REF, "r") as f:
            assert f.attrs["patch_seed"] == v.PATCH_SEED
            return mia, f["cov_w_g_plus"][:], f["cov_w_gg"][:]

    @staticmethod
    def _corrmat(cov):
        s = np.sqrt(np.diag(cov))
        return cov / np.outer(s, s)

    def test_w_g_plus_jackknife_std(self, cov_results):
        mia, cov_gp_tc, _ = cov_results
        np.testing.assert_allclose(mia["std_gp"], np.sqrt(np.diag(cov_gp_tc)),
                                   rtol=0.03)

    def test_w_gg_jackknife_std(self, cov_results):
        mia, _, cov_gg_tc = cov_results
        np.testing.assert_allclose(mia["std_gg"], np.sqrt(np.diag(cov_gg_tc)),
                                   rtol=0.03)

    def test_correlation_matrix_structure(self, cov_results):
        mia, cov_gp_tc, cov_gg_tc = cov_results
        np.testing.assert_allclose(self._corrmat(mia["cov_gp"]),
                                   self._corrmat(cov_gp_tc), atol=0.05)
        np.testing.assert_allclose(self._corrmat(mia["cov_gg"]),
                                   self._corrmat(cov_gg_tc), atol=0.05)


class TestResponsivityOption:
    """The responsivity flag divides all S+ terms by 2R. Defaults: box True
    (shapes derive from raw axis ratios), lightcone False (e1/e2 are treated
    as calibrated shear estimates). Toggling the flag must rescale w_g+ by
    exactly 2R and leave w_gg untouched."""

    def test_box_flag_rescales_by_2R(self, tmp_path):
        import run_box_halotools as v
        mock = radial_alignment_box_mock()
        R = responsivity(mock)
        data = {k: mock[k] for k in
                ["Position", "Position_shape_sample", "Axis_Direction", "q", "LOS"]}
        from measureia import MeasureIABox
        results = {}
        for flag in (True, False):
            ia = MeasureIABox(
                data, str(tmp_path / f"box_resp_{flag}.hdf5"),
                simulation=None, snapshot=None,
                separation_limits=v.RP_LIMS, num_bins_r=v.NUM_BINS_RP,
                num_bins_pi=v.NUM_BINS_PI, pi_max=v.PI_MAX,
                boxsize=mock["boxsize"], num_nodes=1)
            ia.measure_xi_w(v.DATASET, "both", 0, temp_file_path=False,
                            responsivity=flag)
            with h5py.File(str(tmp_path / f"box_resp_{flag}.hdf5")) as f:
                results[flag] = (f[f"w_g_plus/{v.DATASET}"][:], f[f"w_gg/{v.DATASET}"][:])
        np.testing.assert_allclose(results[False][0], results[True][0] * 2 * R,
                                   rtol=1e-12)
        np.testing.assert_allclose(results[False][1], results[True][1], rtol=1e-12)

    def test_lightcone_flag_rescales_by_2R(self, tmp_path):
        import run_lightcone_treecorr as v
        data, randoms, info, dist = v.build_catalogues()
        e = np.sqrt(data["e1"] ** 2 + data["e2"] ** 2)
        w = data["weight_shape_sample"]
        R = np.sum(w * (1 - e ** 2 / 2.0)) / np.sum(w)
        from measureia import MeasureIALightcone
        results = {}
        for flag in (True, False):
            out = str(tmp_path / f"lc_resp_{flag}.hdf5")
            ia = MeasureIALightcone(
                data={k: v_ for k, v_ in data.items()},
                randoms_data={k: v_ for k, v_ in randoms.items()},
                output_file_name=out,
                separation_limits=v.RP_LIMS, num_bins_r=v.NUM_BINS_RP,
                num_bins_pi=v.NUM_BINS_PI, pi_max=v.PI_MAX, num_nodes=1)
            ia.measure_xi_w("galaxies", v.DATASET, "both", 
                            tree=True, cosmology=v.COSMOLOGY, over_h=False,
                            temp_file_path=str(tmp_path) + "/", responsivity=flag)
            with h5py.File(out) as f:
                results[flag] = (f[f"w_g_plus/{v.DATASET}"][:], f[f"w_gg/{v.DATASET}"][:])
        np.testing.assert_allclose(results[False][0], results[True][0] * 2 * R,
                                   rtol=1e-10)
        np.testing.assert_allclose(results[False][1], results[True][1], rtol=1e-12)

    def test_box_jackknife_realisations_honour_flag(self, tmp_path):
        """The flag must reach the per-realisation responsivity too: each
        delete-one w_g+ realisation rescales by exactly its own 2 R_jk(i)
        and the w_gg realisations are untouched. Regression test: R_jk used
        to be computed unconditionally, so responsivity=False produced
        realisations (and covariances) still divided by 2R — caught by the
        corr_pc delete-one comparison (TestBoxJackknifeAgainstCorrPC)."""
        v = box_corrpc_cov
        mock = radial_alignment_box_mock()
        data = {k: mock[k] for k in
                ["Position", "Position_shape_sample", "Axis_Direction", "q", "LOS"]}
        from measureia import MeasureIABox
        jk = f"{v.DATASET}_jk{v.NUM_JK}"
        results = {}
        labels_shape = None
        for flag in (True, False):
            out = str(tmp_path / f"box_jk_resp_{flag}.hdf5")
            ia = MeasureIABox(
                data, out, simulation=None, snapshot=None,
                separation_limits=v.SEP_LIMS, num_bins_r=v.NUM_BINS_R,
                num_bins_pi=v.NUM_BINS_PI, pi_max=v.PI_MAX,
                boxsize=mock["boxsize"], num_nodes=1)
            ia.measure_xi_w(v.DATASET, "both", num_jk=v.NUM_JK,
                            temp_file_path=str(tmp_path) + "/", responsivity=flag)
            labels_shape = ia._get_jackknife_region_indices(
                None, round(v.NUM_JK ** (1 / 3)))[1]
            with h5py.File(out) as f:
                results[flag] = {
                    "gp": np.array([f[f"w_g_plus/{jk}/{v.DATASET}_{i}"][:]
                                    for i in range(v.NUM_JK)]),
                    "gg": np.array([f[f"w_gg/{jk}/{v.DATASET}_{i}"][:]
                                    for i in range(v.NUM_JK)]),
                }
        e = (1 - mock["q"] ** 2) / (1 + mock["q"] ** 2)
        for i in range(v.NUM_JK):
            R_i = np.mean(1 - e[labels_shape != i] ** 2 / 2.0)
            np.testing.assert_allclose(results[False]["gp"][i],
                                       results[True]["gp"][i] * 2 * R_i,
                                       rtol=1e-10)
        np.testing.assert_allclose(results[False]["gg"], results[True]["gg"],
                                   rtol=1e-12)


_LC_CORRPC_REF = lc_corrpc.REFERENCE_FILE

requires_lc_corrpc_reference = pytest.mark.skipif(
    not os.path.exists(_LC_CORRPC_REF),
    reason="no committed corr_pc lightcone reference; build corr_pc (with the "
           "DRs patch) and run validation/run_lightcone_corrpc.py",
)


@requires_lc_corrpc_reference
class TestLightconeAgainstCorrPC:
    """measureia's lightcone 'galaxies' estimator vs corr_pc sky mode
    (coordinates=0), which implements the identical estimator with explicit
    randoms — a second, independent lightcone cross-check besides treecorr.
    Differences are limited by the rp/pi separation definitions (corr_pc:
    great-circle angle x mean comoving distance, plane-parallel radial pi;
    measureia: midpoint-LOS projections), the same class as treecorr's
    Rperp. On this mock: w_g+ agrees to <=0.15%, w_gg to <=0.4% (near-zero
    outer bins covered by the atol term). Reuses the treecorr-comparison
    mock and configuration, hence the shared fixture."""

    def test_w_g_plus_matches_corrpc(self, lc_measureia_results):
        with h5py.File(_LC_CORRPC_REF, "r") as f:
            wgp_pc = f["w_g_plus"][:]
        np.testing.assert_allclose(lc_measureia_results["w_g_plus"], wgp_pc,
                                   rtol=5e-3, atol=0.05)

    def test_w_gg_matches_corrpc(self, lc_measureia_results):
        with h5py.File(_LC_CORRPC_REF, "r") as f:
            wgg_pc = f["w_gg"][:]
        np.testing.assert_allclose(lc_measureia_results["w_gg"], wgg_pc,
                                   rtol=5e-3, atol=0.05)


_LC_MULTIPOLES_REF = lc_multipoles.REFERENCE_FILE

requires_lc_multipoles_reference = pytest.mark.skipif(
    not os.path.exists(_LC_MULTIPOLES_REF),
    reason="no committed corr_pc lightcone multipoles reference; build corr_pc "
           "(with the DRs patch) and run "
           "validation/run_lightcone_multipoles_corrpc.py",
)


@requires_lc_multipoles_reference
class TestLightconeMultipolesAgainstCorrPC:
    """measureia's lightcone multipoles vs corr_pc sky r-mu mode
    (coordinates=1), with measureia's Legendre integration applied to the
    corr_pc grid. The even-in-mu Legendre weights cancel corr_pc's internal
    signed-pi reordering, so the multipole level is the meaningful
    comparison. Differences are limited by the separation-definition
    curvature terms (as for w): <=0.4% in all signal bins on this mock,
    near-zero outer bins covered by atol."""

    @pytest.fixture(scope="class")
    def mp_results(self, tmp_path_factory):
        data, randoms, info = lc_multipoles.build_catalogues()
        tmp = tmp_path_factory.mktemp("validation_lc_mp")
        out = str(tmp / "lc_multipoles.hdf5")
        return lc_multipoles.run_measureia(data, randoms, out, str(tmp) + "/")

    def test_multipole_g_plus_matches_corrpc(self, mp_results):
        with h5py.File(_LC_MULTIPOLES_REF, "r") as f:
            mp_gp_pc = f["multipole_gp"][:]
        np.testing.assert_allclose(mp_results["multipole_gp"], mp_gp_pc,
                                   rtol=5e-3, atol=0.05)

    def test_multipole_gg_matches_corrpc(self, mp_results):
        with h5py.File(_LC_MULTIPOLES_REF, "r") as f:
            mp_gg_pc = f["multipole_gg"][:]
        np.testing.assert_allclose(mp_results["multipole_gg"], mp_gg_pc,
                                   rtol=5e-3, atol=0.05)

    def test_signal_is_non_null(self, mp_results):
        assert mp_results["multipole_gp"][0] > 10.0
        assert mp_results["multipole_gg"][0] > 100.0


_MULTIPOLES_REF = box_multipoles.REFERENCE_FILE

requires_multipoles_reference = pytest.mark.skipif(
    not os.path.exists(_MULTIPOLES_REF),
    reason="no committed corr_pc reference outputs; build corr_pc and run "
           "validation/run_box_multipoles_corrpc.py with CORR_PC_BIN set",
)


@pytest.fixture(scope="module")
def multipoles_measureia_results(tmp_path_factory):
    """measureia box multipoles on the validation mock (same config as
    run_box_multipoles_corrpc.py)."""
    mock = radial_alignment_box_mock()
    out = str(tmp_path_factory.mktemp("validation_mp") / "multipoles.hdf5")
    mia = box_multipoles.run_measureia(mock, out)
    return {"mia": mia, "R": responsivity(mock)}


@requires_multipoles_reference
class TestBoxMultipolesAgainstCorrPC:
    """measureia's box multipoles vs corr_pc (github.com/sukhdeep2/corr_pc,
    Singh 2021) in periodic-box (r, mu) mode, with measureia's own Legendre
    integration applied to the corr_pc grid. Documented convention
    adjustments: responsivity 2R and corr_pc's opposite e2 chirality (handled
    when writing its inputs). Both codes normalise the analytic RR by
    N_pos * N_shape; measureia is constructed with num_overlap=0 to state that
    convention explicitly. Agreement is limited only by corr_pc's 6-significant-digit
    text output (~1e-6; a few 1e-5 in near-zero bins)."""

    def test_reference_binning_matches(self, multipoles_measureia_results):
        """Bin centres agree to corr_pc's 6-significant-digit text output."""
        with h5py.File(_MULTIPOLES_REF, "r") as f:
            np.testing.assert_allclose(f["r"][:], multipoles_measureia_results["mia"]["r"],
                                       rtol=1e-5)
            np.testing.assert_allclose(f["mu"][:], multipoles_measureia_results["mia"]["mu"],
                                       rtol=1e-5)

    def test_xi_grids_match_corrpc(self, multipoles_measureia_results):
        res = multipoles_measureia_results
        with h5py.File(_MULTIPOLES_REF, "r") as f:
            xi_gp_pc, xi_gg_pc = f["xi_gp"][:], f["xi_gg"][:]
        np.testing.assert_allclose(
            res["mia"]["xi_gp"] * 2 * res["R"], xi_gp_pc,
            rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(
            res["mia"]["xi_gg"] + 1, xi_gg_pc + 1,
            rtol=1e-4, atol=1e-6)

    def test_multipoles_match_corrpc(self, multipoles_measureia_results):
        res = multipoles_measureia_results
        with h5py.File(_MULTIPOLES_REF, "r") as f:
            mp_gp_pc, mp_gg_pc = f["multipole_gp"][:], f["multipole_gg"][:]
        np.testing.assert_allclose(
            res["mia"]["multipole_gp"] * 2 * res["R"], mp_gp_pc,
            rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(
            res["mia"]["multipole_gg"] + 1, mp_gg_pc + 1,
            rtol=1e-4, atol=1e-6)

    def test_signal_is_non_null(self, multipoles_measureia_results):
        mia = multipoles_measureia_results["mia"]
        assert np.max(np.abs(mia["multipole_gp"])) > 1.0
        assert mia["multipole_gg"][0] > 10.0


@pytest.fixture(scope="module")
def box_jk_delete_one(tmp_path_factory):
    """Box jackknife run plus independent direct measurements on each
    physically deleted subbox catalogue (see validation/run_box_cov_bridge.py)."""
    mock = plane_parallel.build_mock()
    tmp = tmp_path_factory.mktemp("validation_boxjk")
    box = box_cov_bridge.run_box_jk(mock, str(tmp / "box_jk.hdf5"), str(tmp) + "/")
    direct = box_cov_bridge.run_delete_one_direct(
        mock, str(tmp / "direct.hdf5"), str(tmp) + "/")
    return box, direct


class TestBoxJackknifeDeleteOneIdentity:
    """The box jackknife reconstructs each delete-one realisation by count
    subtraction (a pair is removed when either member is in the deleted
    subbox) with the analytic RR rescaled to the retained counts and volume.
    Each reconstruction must equal an independent direct measurement on the
    physically deleted catalogue at floating-point precision — no external
    package and no approximation is involved in this identity."""

    @pytest.fixture(scope="class")
    def identity(self, box_jk_delete_one):
        box, direct = box_jk_delete_one
        return box_cov_bridge.delete_one_identity(box, direct)

    def test_dd_count_grids(self, identity):
        assert identity["DD"] < 1e-10

    def test_splusd_grids_with_per_realisation_responsivity(self, identity):
        assert identity["SplusD"] < 1e-10

    def test_rr_volume_factor(self, identity):
        """RR_jk equals the direct-run analytic RR times exactly V/V_del."""
        assert identity["RR"] < 1e-12

    def test_w_realisations(self, identity):
        assert identity["w_g_plus"] < 1e-10
        assert identity["w_gg"] < 1e-10


_BRIDGE_REF = box_cov_bridge.REFERENCE_FILE

requires_bridge_reference = pytest.mark.skipif(
    not os.path.exists(_BRIDGE_REF),
    reason="no committed box covariance bridge reference; run "
           "validation/run_box_cov_bridge.py first",
)


@requires_bridge_reference
class TestBoxCovarianceBridge:
    """Box jackknife vs the treecorr-validated lightcone jackknife with the
    identical subbox partition on the plane-parallel embedding. Agreement is
    loose BY EXPECTATION (see validation/run_box_cov_bridge.py): with 8
    patches the delete-one deviations are only a few % of the mean, so the
    ~0.1-1% plane-parallel-vs-sky pair migrations plus the genuinely
    different estimator definitions move the stds by tens of percent. The
    sharp statement is that the box-style estimator rebuilt from the
    lightcone's own retained counts reproduces the lightcone stds — the
    residual lives in the counts/estimators, not the jackknife machinery
    (which TestBoxJackknifeDeleteOneIdentity locks at machine precision)."""

    def test_box_covariance_regression(self, box_jk_delete_one):
        """Fresh box jackknife covariance matches the committed snapshot."""
        box, _ = box_jk_delete_one
        with h5py.File(_BRIDGE_REF, "r") as f:
            np.testing.assert_allclose(box["std_gp"], f["box_std_gp"][:], rtol=1e-8)
            np.testing.assert_allclose(box["std_gg"], f["box_std_gg"][:], rtol=1e-8)
            np.testing.assert_allclose(box["cov_gp"], f["box_cov_gp"][:], rtol=1e-8,
                                       atol=1e-12)
            np.testing.assert_allclose(box["cov_gg"], f["box_cov_gg"][:], rtol=1e-8,
                                       atol=1e-12)

    def test_committed_identity_metrics(self):
        """The committed run's delete-one identity held at machine precision."""
        with h5py.File(_BRIDGE_REF, "r") as f:
            for key in ["DD", "SplusD", "RR", "w_g_plus", "w_gg"]:
                assert f.attrs[f"identity_{key}"] < 1e-9

    def test_bridge_agreement_level(self):
        """Cross-pipeline std ratios stay within the documented loose band."""
        with h5py.File(_BRIDGE_REF, "r") as f:
            for key in ["gp", "gg"]:
                ratio = f[f"box_std_{key}"][:] / f[f"lightcone_std_{key}"][:]
                assert np.all((ratio > 0.6) & (ratio < 1.15))

    def test_boxstyle_reconstruction_matches_lightcone(self):
        """Box-style estimator from lightcone counts reproduces lightcone stds."""
        with h5py.File(_BRIDGE_REF, "r") as f:
            for key in ["gp", "gg"]:
                ratio = f[f"boxstyle_std_{key}"][:] / f[f"lightcone_std_{key}"][:]
                assert np.all((ratio > 0.7) & (ratio < 1.15))

    def test_analytic_rr_shape_approximation_is_small(self):
        """The hole-boundary bin-shape the analytic RR misses stays ~2%."""
        with h5py.File(_BRIDGE_REF, "r") as f:
            assert f.attrs["rr_shape_error"] < 0.04


_BOX_CORRPC_COV_REF = box_corrpc_cov.REFERENCE_FILE

requires_box_corrpc_cov_reference = pytest.mark.skipif(
    not os.path.exists(_BOX_CORRPC_COV_REF),
    reason="no committed corr_pc box covariance reference; build corr_pc and "
           "run validation/run_box_corrpc_cov.py first",
)


@pytest.fixture(scope="module")
def box_corrpc_cov_results(tmp_path_factory):
    """measureia box jackknife (w + multipoles, responsivity off) with the
    script's configuration, plus the committed corr_pc delete-one reference
    mapped into the jackknife-realisation convention."""
    mock = radial_alignment_box_mock()
    out = str(tmp_path_factory.mktemp("validation") / "box_corrpc_cov.hdf5")
    temp = str(tmp_path_factory.mktemp("validation_tmp")) + "/"
    mia, _ = box_corrpc_cov.run_measureia_jk(mock, out, temp)
    pc = {}
    with h5py.File(_BOX_CORRPC_COV_REF, "r") as f:
        for k in ["w_gp_full", "w_gg_full", "mult_gp_full", "mult_gg_full",
                  "w_gp", "w_gg", "mult_gp", "mult_gg", "n_pos"]:
            pc[k] = f[k][:]
        pc["n_pos_full"] = f.attrs["n_pos_full"]
    return mia, pc, box_corrpc_cov.map_corrpc_to_jk(pc)


@requires_box_corrpc_cov_reference
class TestBoxJackknifeAgainstCorrPC:
    """Explicit delete-one loop against corr_pc's periodic-box pipeline: each
    of the L^3 subboxes is physically removed from both samples and corr_pc
    measures the full estimator on the deleted catalogue, in rp-pi mode
    (coordinates=6 -> w) and r-mu mode (coordinates=7 -> multipoles). The
    direct measurements are mapped into measureia's jackknife-realisation
    convention through the exact affine volume-factor relations (see
    validation/run_box_corrpc_cov.py), so measureia's count-subtraction
    reconstructions must match realisation by realisation and at the
    covariance level. corr_pc's built-in periodic-box do_jk is NOT used: it
    tallies cross-region pairs stochastically (random per-galaxy jk_prob),
    which is a different jackknife definition from union deletion."""

    def test_full_sample_w_signal(self, box_corrpc_cov_results):
        """Box w vs corr_pc coordinates=6 (previously halotools-only); no
        RR-normalisation factor in this mode, responsivity off on both
        sides, so the vectors match directly."""
        mia, pc, _ = box_corrpc_cov_results
        np.testing.assert_allclose(mia["w_gp_full"], pc["w_gp_full"], rtol=1e-4)
        np.testing.assert_allclose(mia["w_gg_full"], pc["w_gg_full"], rtol=1e-4)

    def test_full_sample_multipole_signal(self, box_corrpc_cov_results):
        """Multipoles vs corr_pc coordinates=7 with the (N-1)/N analytic-RR
        normalisation difference applied (r-mu mode only)."""
        mia, pc, _ = box_corrpc_cov_results
        np.testing.assert_allclose(mia["mult_gp_full"],
                                   pc["mult_gp_full"], rtol=1e-4)
        np.testing.assert_allclose(mia["mult_gg_full"],
                                   pc["mult_gg_full"], rtol=1e-4)

    def test_delete_one_realisations(self, box_corrpc_cov_results):
        """Every jackknife realisation equals corr_pc's direct measurement
        on the physically deleted catalogue (mapped, all four channels)."""
        mia, _, mapped = box_corrpc_cov_results
        for key in ["w_gp", "w_gg", "mult_gp", "mult_gg"]:
            scale = np.maximum(np.abs(mapped[key]),
                               1e-3 * np.max(np.abs(mapped[key])))
            assert np.max(np.abs(mia[key] - mapped[key]) / scale) < 5e-4, key

    def test_jackknife_std(self, box_corrpc_cov_results):
        mia, _, mapped = box_corrpc_cov_results
        for key in ["w_gp", "w_gg", "mult_gp", "mult_gg"]:
            std_pc = np.sqrt(np.diag(box_corrpc_cov.jk_cov(mapped[key])))
            ratio = mia[f"std_{key}"] / std_pc
            assert np.max(np.abs(ratio - 1)) < 1e-3, key

    def test_correlation_matrices(self, box_corrpc_cov_results):
        mia, _, mapped = box_corrpc_cov_results
        for key in ["w_gp", "w_gg", "mult_gp", "mult_gg"]:
            corr_pc_mat = box_corrpc_cov.corrmat(box_corrpc_cov.jk_cov(mapped[key]))
            corr_mia = box_corrpc_cov.corrmat(mia[f"cov_{key}"])
            assert np.max(np.abs(corr_mia - corr_pc_mat)) < 1e-3, key


_LC_CORRPC_COV_REF = lc_corrpc_cov.REFERENCE_FILE
_LC_MP_CORRPC_COV_REF = lc_mp_corrpc_cov.REFERENCE_FILE

requires_lc_corrpc_cov_reference = pytest.mark.skipif(
    not os.path.exists(_LC_CORRPC_COV_REF),
    reason="no committed corr_pc lightcone covariance reference; build "
           "corr_pc (both patches) and run validation/run_lightcone_corrpc_cov.py",
)

requires_lc_mp_corrpc_cov_reference = pytest.mark.skipif(
    not os.path.exists(_LC_MP_CORRPC_COV_REF),
    reason="no committed corr_pc lightcone multipole covariance reference; "
           "build corr_pc (both patches) and run "
           "validation/run_lightcone_multipoles_corrpc_cov.py",
)


def _load_pc_cov_reference(path, value_keys):
    pc = {"counts": {}, "counts_full": {}}
    with h5py.File(path, "r") as f:
        for k in value_keys:
            pc[k] = f[k][:]
        for k in lc_corrpc_cov.COUNT_KEYS:
            pc["counts_full"][k] = f[f"counts_full/{k}"][:]
            pc["counts"][k] = f[f"counts/{k}"][:]
    return pc


@pytest.fixture(scope="module")
def lc_corrpc_cov_results(tmp_path_factory):
    """measureia lightcone jackknife (identical seeded patches as the
    committed corr_pc do_jk run) plus the corr_pc reference."""
    data, randoms, info, dist = lc_treecorr.build_catalogues()
    out = str(tmp_path_factory.mktemp("validation") / "lc_corrpc_cov.hdf5")
    temp = str(tmp_path_factory.mktemp("validation_tmp")) + "/"
    ia = lc_treecorr_cov.make_measureia(data, randoms, out)
    patches = _reference_patches(_LC_CORRPC_COV_REF, ia, data, randoms,
                                 lc_corrpc_cov.NUM_JK, lc_corrpc_cov.PATCH_SEED)
    if os.path.exists(out):
        os.remove(out)
    mia = lc_corrpc_cov.run_measureia_jk(data, randoms, patches, out, temp)
    pc = _load_pc_cov_reference(
        _LC_CORRPC_COV_REF, ["w_gp_full", "w_gg_full", "w_gp_own", "w_gg_own"])
    return mia, pc, lc_corrpc_cov.sample_sizes(data, randoms)


@requires_lc_corrpc_cov_reference
class TestLightconeJackknifeAgainstCorrPC:
    """measureia's lightcone jackknife vs corr_pc's built-in delete-one
    jackknife (do_jk=1) with the identical seeded kmeans patches. corr_pc's
    sky-mode jackknife has the same union (two-sided) pair-deletion
    semantics, so the retained counts must match; the estimator conventions
    differ in two documented ways (corr_pc normalises every delete-one
    sample by full-sample weights and zeroes xi_g+ cells whose SD, SR or RR
    term is empty), so the covariance comparison is enforced with the
    convention held fixed (corr_pc's convention rebuilt from measureia's
    counts) and the own-convention ratio is only banded. See
    validation/run_lightcone_corrpc_cov.py."""

    def test_retained_counts(self, lc_corrpc_cov_results):
        """Union-deletion count subtraction matches corr_pc's externally:
        pair counts exactly (+-1-2 boundary pairs), e+ sums to the
        signed-pi-mirroring level."""
        mia, pc, N = lc_corrpc_cov_results
        for k, tol in [("DD", 1e-5), ("RD", 1e-5), ("SR", 1e-5),
                       ("RR", 2e-3), ("SpD", 2e-3), ("SpR", 2e-2)]:
            assert lc_corrpc_cov.maxrel(
                mia[k].sum(axis=2), pc["counts"][k].sum(axis=2)) < tol, k

    def test_matched_convention_realisations(self, lc_corrpc_cov_results):
        mia, pc, N = lc_corrpc_cov_results
        wgp_conv, wgg_conv = lc_corrpc_cov.pc_convention_w(mia, N)
        assert lc_corrpc_cov.maxrel(wgp_conv, pc["w_gp_own"]) < 2e-3
        assert lc_corrpc_cov.maxrel(wgg_conv, pc["w_gg_own"]) < 5e-3

    def test_matched_convention_std(self, lc_corrpc_cov_results):
        mia, pc, N = lc_corrpc_cov_results
        wgp_conv, wgg_conv = lc_corrpc_cov.pc_convention_w(mia, N)
        for conv, own in [(wgp_conv, pc["w_gp_own"]), (wgg_conv, pc["w_gg_own"])]:
            ratio = (np.sqrt(np.diag(lc_corrpc_cov.jk_cov(conv)))
                     / np.sqrt(np.diag(lc_corrpc_cov.jk_cov(own))))
            assert np.max(np.abs(ratio - 1)) < 1e-2

    def test_own_convention_band(self, lc_corrpc_cov_results):
        """Each code's own normalisation: expected to differ (documented),
        stays within a loose band."""
        mia, pc, N = lc_corrpc_cov_results
        for key, own in [("gp", pc["w_gp_own"]), ("gg", pc["w_gg_own"])]:
            ratio = mia[f"std_{key}"] / np.sqrt(np.diag(lc_corrpc_cov.jk_cov(own)))
            assert np.all((ratio > 0.5) & (ratio < 1.5)), key


@pytest.fixture(scope="module")
def lc_mp_corrpc_cov_results(tmp_path_factory):
    data, randoms, info = lc_multipoles.build_catalogues()
    out = str(tmp_path_factory.mktemp("validation") / "lc_mp_corrpc_cov.hdf5")
    temp = str(tmp_path_factory.mktemp("validation_tmp")) + "/"
    ia = lc_mp_corrpc_cov.make_measureia(data, randoms, out)
    patches = _reference_patches(_LC_MP_CORRPC_COV_REF, ia, data, randoms,
                                 lc_corrpc_cov.NUM_JK, lc_corrpc_cov.PATCH_SEED)
    if os.path.exists(out):
        os.remove(out)
    mia = lc_mp_corrpc_cov.run_measureia_jk(data, randoms, patches, out, temp)
    pc = _load_pc_cov_reference(
        _LC_MP_CORRPC_COV_REF,
        ["mu", "mult_gp_full", "mult_gg_full", "mult_gp_own", "mult_gg_own"])
    return mia, pc, lc_corrpc_cov.sample_sizes(data, randoms)


@requires_lc_mp_corrpc_cov_reference
class TestLightconeMultipolesJackknifeAgainstCorrPC:
    """Multipole-level version of TestLightconeJackknifeAgainstCorrPC
    (corr_pc sky r-mu mode, coordinates=1; measureia's Legendre integration
    on both sides). Tolerances are wider than the w leg because the two
    codes' r and mu definitions differ at the curvature level, migrating
    ~1e-3 of pairs across (r, mu) cell edges (the w-level rp binning is
    identical, the r-mu binning is not); the multipole signal agreement is
    0.2-0.3% and the matched-convention delete-one stds inherit that at the
    few-percent level. See validation/run_lightcone_multipoles_corrpc_cov.py."""

    def test_retained_counts(self, lc_mp_corrpc_cov_results):
        mia, pc, N = lc_mp_corrpc_cov_results
        for k in ["DD", "RD", "SR", "RR"]:
            assert lc_corrpc_cov.maxrel(
                mia[k].sum(axis=2), pc["counts"][k].sum(axis=2)) < 1e-2, k

    def test_matched_convention_realisations(self, lc_mp_corrpc_cov_results):
        mia, pc, N = lc_mp_corrpc_cov_results
        mgp_conv, mgg_conv = lc_mp_corrpc_cov.pc_convention_multipoles(
            {k: mia[k] for k in lc_corrpc_cov.COUNT_KEYS}, N, pc["mu"])
        assert lc_corrpc_cov.maxrel(mgp_conv, pc["mult_gp_own"]) < 2e-2
        assert lc_corrpc_cov.maxrel(mgg_conv, pc["mult_gg_own"]) < 2e-2

    def test_matched_convention_std(self, lc_mp_corrpc_cov_results):
        mia, pc, N = lc_mp_corrpc_cov_results
        mgp_conv, mgg_conv = lc_mp_corrpc_cov.pc_convention_multipoles(
            {k: mia[k] for k in lc_corrpc_cov.COUNT_KEYS}, N, pc["mu"])
        for conv, own in [(mgp_conv, pc["mult_gp_own"]),
                          (mgg_conv, pc["mult_gg_own"])]:
            ratio = (np.sqrt(np.diag(lc_corrpc_cov.jk_cov(conv)))
                     / np.sqrt(np.diag(lc_corrpc_cov.jk_cov(own))))
            assert np.max(np.abs(ratio - 1)) < 0.1

    def test_own_convention_band(self, lc_mp_corrpc_cov_results):
        mia, pc, N = lc_mp_corrpc_cov_results
        for key, own in [("gp", pc["mult_gp_own"]), ("gg", pc["mult_gg_own"])]:
            ratio = mia[f"std_{key}"] / np.sqrt(np.diag(lc_corrpc_cov.jk_cov(own)))
            assert np.all((ratio > 0.3) & (ratio < 2.0)), key


class TestMockCatalogue:
    """The mock itself must stay byte-identical across versions — the committed
    reference outputs are only valid for this exact catalogue."""

    def test_mock_is_deterministic(self):
        m1 = radial_alignment_box_mock()
        m2 = radial_alignment_box_mock()
        for key in ["Position", "Position_shape_sample", "Axis_Direction", "q"]:
            np.testing.assert_array_equal(m1[key], m2[key])

    def test_mock_fingerprint(self):
        """Guards the reference files against silent generator changes."""
        mock = radial_alignment_box_mock()
        fingerprint = np.array([
            mock["Position"].sum(),
            mock["Position_shape_sample"].sum(),
            mock["Axis_Direction"].sum(),
            mock["q"].sum(),
        ])
        np.testing.assert_allclose(
            fingerprint,
            [825592.8323787726, 734008.7125466282, -39.8313510979187, 1430.6731584753884],
            rtol=1e-12,
        )

    def test_3d_mock_fingerprint(self):
        """Guards the 3D reference file against generator changes. The positions are those of
        radial_alignment_box_mock (same seed and draw order)."""
        mock = radial_alignment_box_mock_3d(density_shapes=True)
        fingerprint = np.array([
            mock["Position"].sum(),
            mock["Position_shape_sample"].sum(),
            mock["Axis_Direction"].sum(),
            mock["Axis_Direction_density_sample"].sum(),
        ])
        np.testing.assert_allclose(
            fingerprint,
            [825592.8323787726, 734008.7125466282, -22.367872249585453, -27.069130981189012],
            rtol=1e-12,
        )
        np.testing.assert_allclose(np.linalg.norm(mock["Axis_Direction"], axis=1), 1.0, rtol=1e-12)

    def test_3d_mock_leaves_the_2d_mock_unchanged(self):
        """The 3D mock is a separate function; the default projected mock is untouched."""
        self.test_mock_fingerprint()

    def test_signal_is_non_null(self, box_measureia_results):
        """w_g+ and w_gg must be clearly non-zero on small scales, otherwise
        the cross-package ratios are meaningless."""
        assert abs(box_measureia_results["w_g_plus"][0]) > 1.0
        assert box_measureia_results["w_gg"][0] > 10.0

    def test_lightcone_mock_fingerprint(self):
        """Guards the lightcone reference files against generator changes."""
        data, rand, info = radial_alignment_lightcone_mock()
        fingerprint = np.array([
            data["RA"].sum(),
            data["RA_shape_sample"].sum(),
            data["e1"].sum(),
            data["e2"].sum(),
            rand["RA"].sum() + rand["RA_shape_sample"].sum(),
        ])
        np.testing.assert_allclose(
            fingerprint,
            [18032.789003600938, 144263.78097673124, -30.911144187049196,
             12.974747765854334, 809976.0453178096],
            rtol=1e-12,
        )

    def test_lightcone_signal_is_non_null(self, lc_measureia_results):
        assert abs(lc_measureia_results["w_g_plus"][0]) > 100.0
        assert lc_measureia_results["w_gg"][0] > 100.0
