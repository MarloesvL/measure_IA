"""
test_pair_kernel_3d.py
======================
Milestone 1 of the 3D alignment work (plans/3D_ALIGNMENT_PLAN.md): the ``BoxR``
binning and the ``shapes="3d"`` / ``"3d_both"`` branch of the pair kernel, tested
directly against hand-computed values and an independent O(N^2) reference.

Per pair (weight w = w_shape * w_density) the kernel accumulates
    ED_D += w [(a.r)^2 - 1/3]        EE += w [(a_1.a_2)^2 - 1/3]
with unit 3D major axes a and the unit 3D separation r, in shells of 3D r.

Sections
--------
  1. Hand-built configuration with exact expected sums (incl. a pair along the
     LOS axis and one across the periodic boundary)
  2. Random catalogues against a brute-force reference; tree == brute
  3. Jackknife: the union-deletion twins against a reference
  4. Invariances: axis sign, axis normalisation, sample-free LOS
  5. Guards: which binning goes with which mode
"""

import numpy as np
import pytest

from measureia import MeasureIABox
from measureia import pair_kernel


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _obj(data, tmp_path, L, sep, nr):
    return MeasureIABox(data, str(tmp_path / "pk3d.hdf5"), boxsize=L,
                        separation_limits=sep, num_bins_r=nr)


def _run(data, tmp_path, *, L, sep, nr, shapes="3d_both", backend="tree",
         jk=False, num_box=None, jk_pos=None, jk_shape=None):
    obj = _obj(data, tmp_path, L, sep, nr)
    ss = pair_kernel.prepare_box_samples(
        obj.data, None, obj.Num_position, obj.Num_shape,
        shapes=shapes, ellipticity="distortion", base=obj)
    if jk:
        ss.jk_pos, ss.jk_shape = jk_pos, jk_shape
    grids = pair_kernel.accumulate(
        ss, pair_kernel.BoxR(obj), base=obj, shapes=shapes, chunk_axis="shape",
        chunk_size_outer=7, backend=backend, jk=jk, num_box=num_box)
    return grids, obj


def _unit(v):
    return v / np.linalg.norm(v, axis=1)[:, None]


def _random_catalogue(n_pos=260, n_shape=240, L=60.0, seed=20261211):
    rng = np.random.default_rng(seed)
    return {
        "Position": rng.uniform(0, L, (n_pos, 3)),
        "Position_shape_sample": rng.uniform(0, L, (n_shape, 3)),
        # deliberately not unit length: the kernel must normalise
        "Axis_Direction": rng.normal(size=(n_shape, 3)) * rng.uniform(0.5, 3.0, (n_shape, 1)),
        "Axis_Direction_density_sample": rng.normal(size=(n_pos, 3)),
        "weight": rng.uniform(0.5, 1.5, n_pos),
        "weight_shape_sample": rng.uniform(0.5, 1.5, n_shape),
    }


def _reference(data, L, r_bins, jk_pos=None, jk_shape=None, num_box=None):
    """All ordered (shape, density) pairs by brute force, minimum-image periodic."""
    pos, pos_s = data["Position"], data["Position_shape_sample"]
    a = _unit(data["Axis_Direction"])
    a_pos = _unit(data["Axis_Direction_density_sample"])
    w, w_s = data["weight"], data["weight_shape_sample"]
    nr = len(r_bins) - 1
    DD, ED, EE = np.zeros(nr), np.zeros(nr), np.zeros(nr)
    jk = num_box is not None
    DD_jk = np.zeros((num_box or 1, nr))
    ED_jk, EE_jk = np.zeros_like(DD_jk), np.zeros_like(DD_jk)
    for i in range(len(pos_s)):
        d = pos_s[i] - pos
        d -= L * np.round(d / L)
        r = np.linalg.norm(d, axis=1)
        b = np.digitize(r, r_bins) - 1
        keep = (r >= r_bins[0]) & (r < r_bins[-1])
        ww = w[keep] * w_s[i]
        p_ed = ((d[keep] @ a[i]) / r[keep]) ** 2 - 1 / 3
        p_ee = (a_pos[keep] @ a[i]) ** 2 - 1 / 3
        np.add.at(DD, b[keep], ww)
        np.add.at(ED, b[keep], ww * p_ed)
        np.add.at(EE, b[keep], ww * p_ee)
        if jk:
            for k in range(num_box):
                # union deletion: the pair is removed when either member is in patch k
                gone = (jk_shape[i] == k) | (jk_pos[keep] == k)
                np.add.at(DD_jk[k], b[keep][gone], ww[gone])
                np.add.at(ED_jk[k], b[keep][gone], (ww * p_ed)[gone])
                np.add.at(EE_jk[k], b[keep][gone], (ww * p_ee)[gone])
    return DD, ED, EE, DD_jk, ED_jk, EE_jk


# ---------------------------------------------------------------------------
# 1. Hand-built configuration
# ---------------------------------------------------------------------------

class TestHandBuilt:
    """One shape galaxy at the centre with its major axis along x (given with
    length 3, to exercise the normalisation); four density galaxies:

        g0 (51, 51, 50)   r = sqrt(2)  (a.r)^2 = 1/2  axis (0,1,1)/sqrt2  w = 0.5
        g1 (52.5, 50, 50) r = 2.5      (a.r)^2 = 1    axis (0,0,1)        w = 1
        g2 (50, 53, 50)   r = 3        (a.r)^2 = 0    axis (1,1,0)/sqrt2  w = 2
        g3 (50, 50, 55)   r = 5        (a.r)^2 = 0    axis (1,0,0)        w = 3

    g3 lies exactly along the z axis (the conventional LOS), which BoxRMuR with
    rp_cut = 0 would drop; BoxR must keep it. Shape weight 2. Bins [1, 2, 4, 8, 16].
    """
    L, SEP, NR = 100.0, [1.0, 16.0], 4

    def _data(self):
        return {
            "Position": np.array([[51, 51, 50], [52.5, 50, 50], [50, 53, 50], [50, 50, 55]], float),
            "Position_shape_sample": np.array([[50.0, 50.0, 50.0]]),
            "Axis_Direction": np.array([[3.0, 0.0, 0.0]]),
            "Axis_Direction_density_sample": np.array(
                [[0, 1, 1], [0, 0, 1], [1, 1, 0], [1, 0, 0]], float),
            "weight": np.array([0.5, 1.0, 2.0, 3.0]),
            "weight_shape_sample": np.array([2.0]),
        }

    def test_exact_sums(self, tmp_path):
        g, _ = _run(self._data(), tmp_path, L=self.L, sep=self.SEP, nr=self.NR)
        # DD:  bin0 2*0.5; bin1 2*(1+2); bin2 2*3
        np.testing.assert_allclose(g.DD[:, 0], [1.0, 6.0, 6.0, 0.0], rtol=0, atol=1e-14)
        # ED:  bin0 1*(1/2-1/3); bin1 2*(1*(2/3) + 2*(-1/3)); bin2 6*(-1/3)
        np.testing.assert_allclose(g.ED_D[:, 0], [1 / 6, 0.0, -2.0, 0.0], rtol=0, atol=1e-14)
        # EE:  bin0 1*(0-1/3); bin1 2*(1*(-1/3) + 2*(1/2-1/3)); bin2 6*(1-1/3)
        np.testing.assert_allclose(g.EE[:, 0], [-1 / 3, 0.0, 4.0, 0.0], rtol=0, atol=1e-14)

    def test_grid_layout(self, tmp_path):
        g, _ = _run(self._data(), tmp_path, L=self.L, sep=self.SEP, nr=self.NR)
        for grid in (g.DD, g.ED_D, g.EE):
            assert grid.shape == (self.NR, 1)
        # the projected grids stay off in the 3D modes
        assert g.Splus_D is None and g.Splus_Splus is None

    def test_ed_only_mode_has_no_ee(self, tmp_path):
        g, _ = _run(self._data(), tmp_path, L=self.L, sep=self.SEP, nr=self.NR, shapes="3d")
        assert g.EE is None
        np.testing.assert_allclose(g.ED_D[:, 0], [1 / 6, 0.0, -2.0, 0.0], rtol=0, atol=1e-14)

    def test_pair_across_the_periodic_boundary(self, tmp_path):
        """Shape at x = 1, density at x = 98: separation 3 along x through the boundary."""
        data = {
            "Position": np.array([[98.0, 50.0, 50.0]]),
            "Position_shape_sample": np.array([[1.0, 50.0, 50.0]]),
            "Axis_Direction": np.array([[1.0, 0.0, 0.0]]),
            "Axis_Direction_density_sample": np.array([[1.0, 0.0, 0.0]]),
        }
        g, _ = _run(data, tmp_path, L=self.L, sep=self.SEP, nr=self.NR)
        np.testing.assert_allclose(g.DD[:, 0], [0, 1, 0, 0], atol=1e-14)
        np.testing.assert_allclose(g.ED_D[:, 0], [0, 2 / 3, 0, 0], atol=1e-14)
        np.testing.assert_allclose(g.EE[:, 0], [0, 2 / 3, 0, 0], atol=1e-14)


# ---------------------------------------------------------------------------
# 2. Random catalogues against the brute-force reference
# ---------------------------------------------------------------------------

L_R, SEP_R, NR_R = 60.0, [0.5, 20.0], 6


@pytest.fixture(scope="module")
def random_data():
    return _random_catalogue()


@pytest.mark.parametrize("backend", ["tree", "brute"])
def test_matches_reference(random_data, tmp_path, backend):
    g, obj = _run(random_data, tmp_path, L=L_R, sep=SEP_R, nr=NR_R, backend=backend)
    DD, ED, EE, *_ = _reference(random_data, L_R, obj.r_bins)
    assert DD.sum() > 1000  # enough pairs for the comparison to mean something
    np.testing.assert_allclose(g.DD[:, 0], DD, rtol=1e-12)
    np.testing.assert_allclose(g.ED_D[:, 0], ED, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(g.EE[:, 0], EE, rtol=1e-10, atol=1e-10)


def test_tree_equals_brute(random_data, tmp_path):
    gt, _ = _run(random_data, tmp_path, L=L_R, sep=SEP_R, nr=NR_R, backend="tree")
    gb, _ = _run(random_data, tmp_path, L=L_R, sep=SEP_R, nr=NR_R, backend="brute")
    for a, b in ((gt.DD, gb.DD), (gt.ED_D, gb.ED_D), (gt.EE, gb.EE)):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-15)


def test_dd_agrees_with_r_mu_binning(random_data, tmp_path):
    """The DD of the shells equals the (r, mu_r) DD summed over mu, for the existing
    projected path on the same positions (no pair of a random catalogue lies exactly
    on the LOS axis, so rp_cut = 0 drops nothing there)."""
    g, _ = _run(random_data, tmp_path, L=L_R, sep=SEP_R, nr=NR_R)
    data2d = {k: v for k, v in random_data.items() if "Axis" not in k}
    rng = np.random.default_rng(1)
    th = rng.uniform(0, 2 * np.pi, len(data2d["Position_shape_sample"]))
    data2d.update({"Axis_Direction": np.column_stack([np.cos(th), np.sin(th)]),
                   "q": np.full(len(th), 0.5), "LOS": 2})
    obj = MeasureIABox(data2d, str(tmp_path / "rmu.hdf5"), boxsize=L_R,
                       separation_limits=SEP_R, num_bins_r=NR_R, num_bins_pi=8)
    ss = pair_kernel.prepare_box_samples(obj.data, None, obj.Num_position, obj.Num_shape,
                                         shapes=False, ellipticity="distortion", base=obj)
    g_rmu = pair_kernel.accumulate(ss, pair_kernel.BoxRMuR(obj, 0.0), base=obj, shapes=False)
    np.testing.assert_allclose(g.DD[:, 0], g_rmu.DD.sum(axis=1), rtol=1e-12)


def test_dd_only_with_boxr(random_data, tmp_path):
    """shapes=False with BoxR: the 3D gg path. Same DD as the 3D modes."""
    g3, _ = _run(random_data, tmp_path, L=L_R, sep=SEP_R, nr=NR_R)
    g0, _ = _run(random_data, tmp_path, L=L_R, sep=SEP_R, nr=NR_R, shapes=False)
    np.testing.assert_array_equal(g0.DD, g3.DD)
    assert g0.ED_D is None and g0.EE is None


# ---------------------------------------------------------------------------
# 3. Jackknife
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("backend", ["tree", "brute"])
def test_jackknife_union_deletion(random_data, tmp_path, backend):
    num_box = 8
    edges = np.linspace(0, L_R, 3)

    def patches(p):
        ix = np.clip(np.digitize(p, edges) - 1, 0, 1)
        return ix[:, 0] * 4 + ix[:, 1] * 2 + ix[:, 2]

    jk_pos = patches(random_data["Position"])
    jk_shape = patches(random_data["Position_shape_sample"])
    g, obj = _run(random_data, tmp_path, L=L_R, sep=SEP_R, nr=NR_R, backend=backend,
                  jk=True, num_box=num_box, jk_pos=jk_pos, jk_shape=jk_shape)
    _, _, _, DD_jk, ED_jk, EE_jk = _reference(random_data, L_R, obj.r_bins,
                                              jk_pos=jk_pos, jk_shape=jk_shape, num_box=num_box)
    assert g.ED_D_jk.shape == (num_box, NR_R, 1)
    np.testing.assert_allclose(g.DD_jk[:, :, 0], DD_jk, rtol=1e-12)
    np.testing.assert_allclose(g.ED_D_jk[:, :, 0], ED_jk, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(g.EE_jk[:, :, 0], EE_jk, rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------------------
# 4. Invariances
# ---------------------------------------------------------------------------

def test_axis_sign_does_not_matter(random_data, tmp_path):
    flipped = dict(random_data)
    rng = np.random.default_rng(5)
    flipped["Axis_Direction"] = random_data["Axis_Direction"] * rng.choice([-1, 1], (240, 1))
    flipped["Axis_Direction_density_sample"] = (
        random_data["Axis_Direction_density_sample"] * rng.choice([-1, 1], (260, 1)))
    g, _ = _run(random_data, tmp_path, L=L_R, sep=SEP_R, nr=NR_R)
    gf, _ = _run(flipped, tmp_path, L=L_R, sep=SEP_R, nr=NR_R)
    np.testing.assert_array_equal(g.ED_D, gf.ED_D)
    np.testing.assert_array_equal(g.EE, gf.EE)


def test_line_of_sight_is_optional_and_ignored(random_data, tmp_path):
    g, obj = _run(random_data, tmp_path, L=L_R, sep=SEP_R, nr=NR_R)
    with_los = dict(random_data, LOS=0)
    gl, _ = _run(with_los, tmp_path, L=L_R, sep=SEP_R, nr=NR_R)
    for a, b in ((g.DD, gl.DD), (g.ED_D, gl.ED_D), (g.EE, gl.EE)):
        np.testing.assert_array_equal(a, b)


def test_masks_select_the_axes(random_data, tmp_path):
    """A mask on the shape sample selects the matching 3D axes (the default for
    Axis_Direction is the shape-sample coordinate mask)."""
    obj = _obj(random_data, tmp_path, L_R, SEP_R, NR_R)
    keep = np.arange(240) % 3 != 0
    ss = pair_kernel.prepare_box_samples(
        obj.data, {"Position_shape_sample": keep}, obj.Num_position, obj.Num_shape,
        shapes="3d", ellipticity="distortion", base=obj)
    np.testing.assert_allclose(ss.axis_direction, _unit(random_data["Axis_Direction"][keep]))
    assert ss.e is None and ss.LOS_ind is None and ss.not_LOS is None


# ---------------------------------------------------------------------------
# 5. Guards
# ---------------------------------------------------------------------------

def _ss_and_obj(random_data, tmp_path, shapes="3d"):
    obj = _obj(random_data, tmp_path, L_R, SEP_R, NR_R)
    ss = pair_kernel.prepare_box_samples(obj.data, None, obj.Num_position, obj.Num_shape,
                                         shapes=shapes, ellipticity="distortion", base=obj)
    return ss, obj


def test_3d_mode_needs_boxr(random_data, tmp_path):
    ss, obj = _ss_and_obj(random_data, tmp_path)
    obj.mu_r_bins = np.linspace(-1, 1, 3)
    obj.num_bins_pi = 2
    with pytest.raises(ValueError, match="need the BoxR binning"):
        pair_kernel.accumulate(ss, pair_kernel.BoxRMuR(obj, 0.0), base=obj, shapes="3d")


@pytest.mark.parametrize("shapes", [True, "both"])
def test_boxr_refuses_projected_modes(random_data, tmp_path, shapes):
    ss, obj = _ss_and_obj(random_data, tmp_path)
    with pytest.raises(ValueError, match="BoxR binning supports"):
        pair_kernel.accumulate(ss, pair_kernel.BoxR(obj), base=obj, shapes=shapes, R_pos=0.5)


def test_per_galaxy_refused_in_3d(random_data, tmp_path):
    ss, obj = _ss_and_obj(random_data, tmp_path)
    with pytest.raises(NotImplementedError, match="per_galaxy"):
        pair_kernel.accumulate(ss, pair_kernel.BoxR(obj), base=obj, shapes="3d", per_galaxy=True)


def test_3d_modes_are_box_only(random_data, tmp_path):
    ss, obj = _ss_and_obj(random_data, tmp_path)
    with pytest.raises(NotImplementedError, match="box-only"):
        pair_kernel.accumulate(ss, pair_kernel.BoxR(obj), base=obj, shapes="3d",
                               chunk_axis="position")
    with pytest.raises(ValueError, match="box-only"):
        pair_kernel.prepare_lightcone_samples({}, None, shapes="3d", cosmology=None,
                                              over_h=True, base=obj, responsivity_correction=True)


def test_mode_helpers():
    assert pair_kernel.mode_3d("3d") == (True, False)
    assert pair_kernel.mode_3d("3d_both") == (True, True)
    for s in (True, False, "both"):
        assert pair_kernel.mode_3d(s) == (False, False)
    assert pair_kernel.shape_mode("3d") == (False, False)
    with pytest.raises(ValueError, match="'3d' / '3d_both'"):
        pair_kernel.shape_mode("3D")
