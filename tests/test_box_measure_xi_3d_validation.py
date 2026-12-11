"""
test_box_measure_xi_3d_validation.py
====================================
Milestone 5 of the 3D alignment work (plans/3D_ALIGNMENT_PLAN.md): measure_xi_3d on toy
catalogues whose answer is known. (The comparison with halotools ed_3d / ee_3d / tpcf is in
test_validation_references.py.)

  1. Known ED: perfectly radially aligned satellites (measureia.mocks.radial_alignment_box_mock_3d
     with alignment_scatter=0) against their centrals only. Every central-satellite pair of the
     same halo has (a.r^)^2 = 1, i.e. contributes 2/3; pairs with other centrals point in uniformly
     random directions and average to zero. So ED(r) = (2/3) N_own(r) / DD(r), with the other
     pairs' scatter (variance 4/45 each, independent) as the only noise.
  2. Known EE: "twins", density galaxies at a fixed separation d from each shape galaxy with the
     same axis. A twin pair contributes 2/3 to EE, every other pair has independent axes. In the
     bin containing d, EE = (2/3) N_twin / DD; elsewhere, and ED everywhere, zero within noise.
  3. Nulls with jackknife errors: isotropic random axes on the clustered 3D mock give ED, EE,
     xi_ED and xi_EE consistent with zero; the radially aligned mock gives a significant positive
     ED on one-halo scales that is consistent with zero on large scales.
"""

import numpy as np
import pytest
import h5py

from measureia import MeasureIABox
from measureia.mocks import radial_alignment_box_mock_3d

PER_PAIR_VAR = 4.0 / 45.0       # variance of (a.r^)^2 - 1/3 for an isotropic direction


def _read(path, group, dataset="d"):
    with h5py.File(path, "r") as f:
        g = f[group]
        return {name[len(dataset):]: g[name][()] for name in g if isinstance(g[name], h5py.Dataset)}


def _r_bins(sep, n):
    return np.logspace(np.log10(sep[0]), np.log10(sep[1]), n + 1)


# ---------------------------------------------------------------------------
# 1. Known ED
# ---------------------------------------------------------------------------

def test_radially_aligned_satellites_give_the_known_ed(tmp_path):
    mock = radial_alignment_box_mock_3d(alignment_scatter=0.0, n_centrals=400)
    n_c = 400
    centrals = mock["Position"][:n_c]
    sep, nr = [0.3, 25.0], 10
    data = {"Position": centrals, "Position_shape_sample": mock["Position_shape_sample"],
            "Axis_Direction": mock["Axis_Direction"]}
    p = tmp_path / "ed.hdf5"
    MeasureIABox(data, str(p), boxsize=mock["boxsize"], separation_limits=sep, num_bins_r=nr).measure_xi_3d(
        "d", "ED", temp_file_path=False)
    out = _read(p, "3d/ED")
    DD = out["_DD"]

    # own-halo separations, minimum image (all well below L/2)
    d = mock["Position_shape_sample"] - centrals[mock["central_index"]]
    d -= mock["boxsize"] * np.round(d / mock["boxsize"])
    n_own = np.histogram(np.linalg.norm(d, axis=1), bins=_r_bins(sep, nr))[0]
    expected = (2.0 / 3.0) * n_own / DD
    sigma = np.sqrt(PER_PAIR_VAR * (DD - n_own)) / DD
    np.testing.assert_array_less(np.abs(out[""] - expected), 4 * sigma + 1e-12)
    # own pairs dominate the smallest bins: there ED is close to its maximum of 2/3
    assert out[""][0] > 0.6
    # and the expectation is far from zero there, so the comparison has power
    assert np.all(expected[:4] > 10 * sigma[:4])


# ---------------------------------------------------------------------------
# 2. Known EE
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def twins(tmp_path_factory):
    rng = np.random.default_rng(31)
    L, n, d_twin = 100.0, 1500, 1.0
    pos = rng.uniform(0, L, (n, 3))
    axis = rng.normal(size=(n, 3))
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    data = {"Position": (pos + d_twin * u) % L, "Position_shape_sample": pos, "Axis_Direction": axis,
            "Axis_Direction_density_sample": axis.copy()}
    sep, nr = [0.25, 20.0], 8
    p = tmp_path_factory.mktemp("twins") / "o.hdf5"
    MeasureIABox(data, str(p), boxsize=L, separation_limits=sep, num_bins_r=nr).measure_xi_3d(
        "d", "all", temp_file_path=False)
    edges = _r_bins(sep, nr)
    twin_bin = np.searchsorted(edges, d_twin) - 1
    return {"path": p, "n": n, "twin_bin": twin_bin, "edges": edges}


def test_twins_give_the_known_ee(twins):
    out = _read(twins["path"], "3d/EE")
    DD = out["_DD"]
    n_twin = np.zeros_like(DD)
    n_twin[twins["twin_bin"]] = twins["n"]
    expected = (2.0 / 3.0) * n_twin / DD
    sigma = np.sqrt(PER_PAIR_VAR * (DD - n_twin)) / np.where(DD > 0, DD, 1)
    np.testing.assert_array_less(np.abs(out[""] - expected), 4 * sigma + 1e-12)
    assert expected[twins["twin_bin"]] > 10 * sigma[twins["twin_bin"]]


def test_twins_give_the_known_xi_ee(twins):
    """The RR-normalised version: S_EE = (2/3) N_twin in the twin bin, divided by the analytic RR."""
    out = _read(twins["path"], "3d/xi_plus_plus")
    tb = twins["twin_bin"]
    n_other = _read(twins["path"], "3d/EE")["_DD"].copy()
    n_other[tb] -= twins["n"]
    expected_S = np.zeros_like(out["_SS"])
    expected_S[tb] = (2.0 / 3.0) * twins["n"]
    np.testing.assert_array_less(np.abs(out["_SS"] - expected_S), 4 * np.sqrt(PER_PAIR_VAR * n_other) + 1e-12)
    np.testing.assert_allclose(out[""], out["_SS"] / out["_RR"], rtol=1e-12)


def test_twins_carry_no_ed(twins):
    """The twin direction is independent of the axis, so ED is zero within the pair noise."""
    out = _read(twins["path"], "3d/ED")
    sigma = np.sqrt(PER_PAIR_VAR / np.where(out["_DD"] > 0, out["_DD"], 1))
    np.testing.assert_array_less(np.abs(out[""]), 4 * sigma)


# ---------------------------------------------------------------------------
# 3. Nulls and signal with jackknife errors
# ---------------------------------------------------------------------------

def _jk_measure(tmp_path, mock, name):
    data = {"Position": mock["Position"], "Position_shape_sample": mock["Position_shape_sample"],
            "Axis_Direction": mock["Axis_Direction"],
            "Axis_Direction_density_sample": mock["Axis_Direction_density_sample"]}
    p = tmp_path / f"{name}.hdf5"
    MeasureIABox(data, str(p), boxsize=mock["boxsize"], separation_limits=[0.5, 30.0], num_bins_r=8).measure_xi_3d(
        "d", "all", num_jk=27, temp_file_path=False)
    res = {}
    with h5py.File(p, "r") as f:
        for group in ("ED", "EE", "xi_g_plus", "xi_plus_plus"):
            res[group] = (f[f"3d/{group}/d"][:], f[f"3d/{group}/d_jackknife_27"][:])
        res["r"] = f["3d/ED/d_r"][:]
    return res


def test_isotropic_axes_are_consistent_with_zero(tmp_path):
    mock = radial_alignment_box_mock_3d(density_shapes=True)
    rng = np.random.default_rng(99)
    mock["Axis_Direction"] = rng.normal(size=mock["Axis_Direction"].shape)
    mock["Axis_Direction_density_sample"] = rng.normal(size=mock["Axis_Direction_density_sample"].shape)
    res = _jk_measure(tmp_path, mock, "iso")
    for group in ("ED", "EE", "xi_g_plus", "xi_plus_plus"):
        value, sigma = res[group]
        z = value / sigma
        assert np.all(np.abs(z) < 4), (group, z)
        assert np.mean(z ** 2) < 3, (group, z)


def test_radial_alignment_is_detected_on_one_halo_scales_only(tmp_path):
    res = _jk_measure(tmp_path, radial_alignment_box_mock_3d(density_shapes=True), "radial")
    r = res["r"]
    for group in ("ED", "xi_g_plus"):
        value, sigma = res[group]
        z = value / sigma
        assert np.all(z[(r > 1.0) & (r < 6.0)] > 5), (group, z)   # the smallest bin has few pairs
        assert np.all(np.abs(z[r > 15.0]) < 4), (group, z)
