"""
test_box_measure_xi_3d.py
=========================
Milestone 2 of the 3D alignment work (plans/3D_ALIGNMENT_PLAN.md): the full-sample
(no jackknife) ``MeasureIABox.measure_xi_3d`` -- backends, reductions and output.

  1. Output layout: which groups and datasets each corr_type writes
  2. Reductions: xi_gg = DD/RR - 1, xi_ED = S_ED/RR, ED = S_ED/DD (and EE likewise),
     the analytic shell RR, and the identity xi_ED = ED * DD / RR
  3. Backends: brute == tree == multiprocessing; 'gg' == the DD of the shape runs
  4. Against an independent brute-force pair sum
  5. Bookkeeping: masks, the auto case, self.data restored after multiprocessing
"""

import numpy as np
import pytest
import h5py

from measureia import MeasureIABox
from measureia.measure_IA_base import PRODUCTS_3D, CORR_TYPES_3D

L, SEP, NR = 60.0, [0.5, 20.0], 6


def _unit(v):
    return v / np.linalg.norm(v, axis=1)[:, None]


def _catalogue(n_pos=300, n_shape=250, seed=20261212, weights=True):
    rng = np.random.default_rng(seed)
    cat = {
        "Position": rng.uniform(0, L, (n_pos, 3)),
        "Position_shape_sample": rng.uniform(0, L, (n_shape, 3)),
        "Axis_Direction": rng.normal(size=(n_shape, 3)),
        "Axis_Direction_density_sample": rng.normal(size=(n_pos, 3)),
    }
    if weights:
        cat["weight"] = rng.uniform(0.5, 1.5, n_pos)
        cat["weight_shape_sample"] = rng.uniform(0.5, 1.5, n_shape)
    return cat


def _obj(cat, path, num_nodes=1, **kw):
    return MeasureIABox(cat, str(path), boxsize=L, separation_limits=SEP, num_bins_r=NR,
                        num_nodes=num_nodes, **kw)


def _read(path, snap=""):
    out = {}
    with h5py.File(path, "r") as f:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                out[name] = obj[()]
        f.visititems(visit)
    return out


def _reference(cat, r_bins):
    pos, pos_s = cat["Position"], cat["Position_shape_sample"]
    a, a_pos = _unit(cat["Axis_Direction"]), _unit(cat["Axis_Direction_density_sample"])
    w = cat.get("weight", np.ones(len(pos)))
    w_s = cat.get("weight_shape_sample", np.ones(len(pos_s)))
    nr = len(r_bins) - 1
    DD, ED, EE = np.zeros(nr), np.zeros(nr), np.zeros(nr)
    for i in range(len(pos_s)):
        d = pos_s[i] - pos
        d -= L * np.round(d / L)
        r = np.linalg.norm(d, axis=1)
        keep = (r >= r_bins[0]) & (r < r_bins[-1])
        b = np.digitize(r[keep], r_bins) - 1
        ww = w[keep] * w_s[i]
        np.add.at(DD, b, ww)
        np.add.at(ED, b, ww * (((d[keep] @ a[i]) / r[keep]) ** 2 - 1 / 3))
        np.add.at(EE, b, ww * ((a_pos[keep] @ a[i]) ** 2 - 1 / 3))
    return DD, ED, EE


@pytest.fixture(scope="module")
def cat():
    return _catalogue()


@pytest.fixture(scope="module")
def all_tree(cat, tmp_path_factory):
    p = tmp_path_factory.mktemp("tree") / "o.hdf5"
    _obj(cat, p).measure_xi_3d("d", "all", temp_file_path=str(p.parent))
    return _read(p)


# ---------------------------------------------------------------------------
# 1. Output layout
# ---------------------------------------------------------------------------

SUFFIXES = {
    "3d/xi_gg": ["", "_DD", "_RR", "_r"],
    "3d/xi_g_plus": ["", "_SD", "_RR", "_r"],
    "3d/xi_plus_plus": ["", "_SS", "_RR", "_r"],
    "3d/ED": ["", "_SD", "_DD", "_r"],
    "3d/EE": ["", "_SS", "_DD", "_r"],
}


@pytest.mark.parametrize("corr_type", CORR_TYPES_3D)
def test_each_corr_type_writes_exactly_its_groups(cat, tmp_path, corr_type):
    p = tmp_path / "o.hdf5"
    _obj(cat, p).measure_xi_3d("d", corr_type, temp_file_path=str(tmp_path))
    out = _read(p)
    expected = {f"{g}/d{s}" for g in PRODUCTS_3D[corr_type] for s in SUFFIXES[g]}
    assert set(out) == expected
    for name, arr in out.items():
        assert arr.shape == (NR,), name


def test_snapshot_group_prefix(cat, tmp_path):
    p = tmp_path / "o.hdf5"
    MeasureIABox(cat, str(p), simulation="TNG300", snapshot=99, separation_limits=SEP,
                 num_bins_r=NR).measure_xi_3d("d", "gg", temp_file_path=False)
    assert "Snapshot_99/3d/xi_gg/d" in _read(p)


# ---------------------------------------------------------------------------
# 2. Reductions
# ---------------------------------------------------------------------------

def test_reductions(all_tree, cat):
    o = all_tree
    DD, RR = o["3d/xi_gg/d_DD"], o["3d/xi_gg/d_RR"]
    SD, SS = o["3d/ED/d_SD"], o["3d/EE/d_SS"]
    np.testing.assert_array_equal(o["3d/xi_g_plus/d_SD"], SD)
    np.testing.assert_array_equal(o["3d/xi_plus_plus/d_SS"], SS)
    np.testing.assert_allclose(o["3d/xi_gg/d"], DD / RR - 1, rtol=1e-14)
    np.testing.assert_allclose(o["3d/xi_g_plus/d"], SD / RR, rtol=1e-14)
    np.testing.assert_allclose(o["3d/xi_plus_plus/d"], SS / RR, rtol=1e-14)
    # an empty bin (DD == 0) gets a pair mean of 0 (the package's empty-bin convention)
    DDs = np.where(DD > 0, DD, 1.0)
    np.testing.assert_allclose(o["3d/ED/d"], np.where(DD > 0, SD / DDs, 0.0), rtol=1e-14)
    np.testing.assert_allclose(o["3d/EE/d"], np.where(DD > 0, SS / DDs, 0.0), rtol=1e-14)
    # the identity the plan relies on: xi_ED = ED * DD / RR = ED * (1 + xi_gg)
    np.testing.assert_allclose(o["3d/xi_g_plus/d"], o["3d/ED/d"] * (1 + o["3d/xi_gg/d"]), rtol=1e-12)


def test_rr_is_the_analytic_shell_count(all_tree, cat):
    r_bins = np.logspace(np.log10(SEP[0]), np.log10(SEP[1]), NR + 1)
    w_pairs = cat["weight"].sum() * cat["weight_shape_sample"].sum()  # disjoint samples: no overlap
    expected = 4 * np.pi / 3 * np.diff(r_bins ** 3) * w_pairs / L ** 3
    np.testing.assert_allclose(all_tree["3d/xi_gg/d_RR"], expected, rtol=1e-12)


def test_r_is_the_bin_midpoint(all_tree):
    r_bins = np.logspace(np.log10(SEP[0]), np.log10(SEP[1]), NR + 1)
    np.testing.assert_allclose(all_tree["3d/ED/d_r"], 0.5 * (r_bins[1:] + r_bins[:-1]))


def test_empty_bins_are_zero(tmp_path):
    """Two galaxies 3 apart: every other bin is empty, and its pair mean is 0, not NaN."""
    cat = {"Position": np.array([[10.0, 10.0, 10.0]]),
           "Position_shape_sample": np.array([[13.0, 10.0, 10.0]]),
           "Axis_Direction": np.array([[1.0, 0.0, 0.0]]),
           "Axis_Direction_density_sample": np.array([[1.0, 0.0, 0.0]])}
    p = tmp_path / "o.hdf5"
    _obj(cat, p).measure_xi_3d("d", "all", temp_file_path=False)
    o = _read(p)
    for g in ("3d/ED/d", "3d/EE/d"):
        assert np.all(np.isfinite(o[g]))
        assert np.count_nonzero(o[g]) == 1
        np.testing.assert_allclose(o[g][o[g] != 0], 2 / 3)


# ---------------------------------------------------------------------------
# 3. Backends
# ---------------------------------------------------------------------------

def test_brute_tree_multiprocessing_agree(cat, all_tree, tmp_path):
    pb = tmp_path / "brute.hdf5"
    _obj(cat, pb).measure_xi_3d("d", "all", temp_file_path=False)
    pm = tmp_path / "mp.hdf5"
    _obj(cat, pm, num_nodes=2).measure_xi_3d("d", "all", temp_file_path=str(tmp_path), chunk_size=60)
    brute, mp = _read(pb), _read(pm)
    assert set(brute) == set(all_tree) == set(mp)
    for k in all_tree:
        np.testing.assert_allclose(brute[k], all_tree[k], rtol=1e-12, atol=1e-13, err_msg=k)
        np.testing.assert_allclose(mp[k], all_tree[k], rtol=1e-12, atol=1e-13, err_msg=k)


@pytest.mark.parametrize("temp", ["tree", "brute", "mp"])
def test_gg_path_matches_the_shape_runs(cat, all_tree, tmp_path, temp):
    p = tmp_path / "gg.hdf5"
    nodes = 2 if temp == "mp" else 1
    _obj(cat, p, num_nodes=nodes).measure_xi_3d(
        "d", "gg", temp_file_path=False if temp == "brute" else str(tmp_path))
    o = _read(p)
    np.testing.assert_allclose(o["3d/xi_gg/d_DD"], all_tree["3d/xi_gg/d_DD"], rtol=1e-12)
    np.testing.assert_allclose(o["3d/xi_gg/d"], all_tree["3d/xi_gg/d"], rtol=1e-11, atol=1e-13)


def test_gg_needs_no_shapes_and_no_density_axes(tmp_path):
    cat = _catalogue()
    del cat["Axis_Direction_density_sample"]
    p = tmp_path / "o.hdf5"
    _obj(cat, p).measure_xi_3d("d", "gg", temp_file_path=False)
    assert "3d/xi_gg/d" in _read(p)


# ---------------------------------------------------------------------------
# 4. Against a brute-force pair sum
# ---------------------------------------------------------------------------

def test_against_brute_force_reference(cat, all_tree):
    r_bins = np.logspace(np.log10(SEP[0]), np.log10(SEP[1]), NR + 1)
    DD, ED, EE = _reference(cat, r_bins)
    assert DD.sum() > 2000
    np.testing.assert_allclose(all_tree["3d/xi_gg/d_DD"], DD, rtol=1e-12)
    np.testing.assert_allclose(all_tree["3d/ED/d_SD"], ED, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(all_tree["3d/EE/d_SS"], EE, rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------------------
# 5. Bookkeeping
# ---------------------------------------------------------------------------

def test_return_output(cat, all_tree, tmp_path):
    obj = _obj(cat, tmp_path / "unused.hdf5")
    obj._corr_type_3d = "all"
    products = obj._measure_xi_r_3d_box_tree("d", return_output=True)
    assert set(products) == set(PRODUCTS_3D["all"])
    np.testing.assert_allclose(products["3d/ED"][""], all_tree["3d/ED/d"], rtol=1e-12)
    assert not (tmp_path / "unused.hdf5").exists()


def test_masks(cat, tmp_path):
    keep_s = np.arange(250) % 4 != 0
    keep_p = np.arange(300) % 5 != 0
    p = tmp_path / "masked.hdf5"
    _obj(cat, p).measure_xi_3d("d", "all", temp_file_path=str(tmp_path),
                               masks={"Position": keep_p, "Position_shape_sample": keep_s})
    sub = {"Position": cat["Position"][keep_p], "Position_shape_sample": cat["Position_shape_sample"][keep_s],
           "Axis_Direction": cat["Axis_Direction"][keep_s],
           "Axis_Direction_density_sample": cat["Axis_Direction_density_sample"][keep_p],
           "weight": cat["weight"][keep_p], "weight_shape_sample": cat["weight_shape_sample"][keep_s]}
    q = tmp_path / "subset.hdf5"
    _obj(sub, q).measure_xi_3d("d", "all", temp_file_path=str(tmp_path))
    a, b = _read(p), _read(q)
    for k in b:
        np.testing.assert_allclose(a[k], b[k], rtol=1e-12, atol=1e-13, err_msg=k)


def test_masks_with_multiprocessing(cat, tmp_path):
    keep_s = np.arange(250) % 4 != 0
    masks = {"Position_shape_sample": keep_s}
    pt, pm = tmp_path / "t.hdf5", tmp_path / "m.hdf5"
    _obj(cat, pt).measure_xi_3d("d", "all", temp_file_path=str(tmp_path), masks=dict(masks))
    _obj(cat, pm, num_nodes=2).measure_xi_3d("d", "all", temp_file_path=str(tmp_path), masks=dict(masks),
                                             chunk_size=50)
    a, b = _read(pt), _read(pm)
    for k in a:
        np.testing.assert_allclose(b[k], a[k], rtol=1e-12, atol=1e-13, err_msg=k)


def test_auto_case_removes_self_pairs_from_rr(tmp_path):
    """Shape sample == density sample: RR uses N(N - 1), and the self-pairs (r = 0) are not counted."""
    rng = np.random.default_rng(3)
    pos = rng.uniform(0, L, (200, 3))
    ax = rng.normal(size=(200, 3))
    cat = {"Position": pos, "Position_shape_sample": pos.copy(), "Axis_Direction": ax,
           "Axis_Direction_density_sample": ax.copy()}
    p = tmp_path / "auto.hdf5"
    _obj(cat, p).measure_xi_3d("d", "all", temp_file_path=False)
    o = _read(p)
    r_bins = np.logspace(np.log10(SEP[0]), np.log10(SEP[1]), NR + 1)
    np.testing.assert_allclose(o["3d/xi_gg/d_RR"],
                               4 * np.pi / 3 * np.diff(r_bins ** 3) * 200 * 199 / L ** 3, rtol=1e-12)
    # ordered pairs: every unordered pair is counted twice, so DD is even in unit weights
    np.testing.assert_allclose(o["3d/xi_gg/d_DD"] % 2, 0)


def test_data_restored_after_multiprocessing(cat, tmp_path):
    obj = _obj(dict(cat), tmp_path / "o.hdf5", num_nodes=2)
    before = {k: np.array(v, copy=True) for k, v in obj.data.items()}
    obj.measure_xi_3d("d", "ED", temp_file_path=str(tmp_path), chunk_size=80)
    assert set(obj.data) == set(before)  # in particular no 'LOS' key appears
    for k in before:
        np.testing.assert_array_equal(obj.data[k], before[k])
    assert not list(tmp_path.glob("r3d_*"))  # temp file removed
