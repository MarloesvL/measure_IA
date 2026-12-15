"""
test_triplet_kernel.py
======================
Milestone 1 of the projected 3PCF (plans/3PCF_PLAN.md): the triplet-accumulation kernel
``measureia.triplet_kernel.accumulate_triplets``, tested directly. Nothing above the kernel uses
it yet, so these tests are its only cover.

Sections
--------
  1. Sign convention, on hand-built triangles (locks plans/3PCF_PLAN.md §2)
  2. Against the independent brute-force triplet reference (tests/triplet_reference.py)
  3. Backends, chunking and symmetries
  4. The two-point by-products against the existing pair kernel
  5. Input validation
"""

import numpy as np
import pytest

from measureia import MeasureIABox, pair_kernel
from measureia.pair_kernel import SampleSet
from measureia.triplet_kernel import accumulate_triplets, TripletGrids

import triplet_reference as ref

_L = 60.0
_RBINS = np.geomspace(0.5, 8.0, 5)
_PIMAX = 6.0
_SEED = 20261214


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sample(pos, w, pos_s=None, w_s=None, axis=None, e=None, los=2):
    not_los = np.array([a for a in range(3) if a != los])
    return SampleSet(pos=pos, pos_shape=pos if pos_s is None else pos_s,
                     weight=w, weight_shape=w if w_s is None else w_s,
                     axis_direction=axis, e=e, LOS_ind=los, not_LOS=not_los)


def _clustered(n, rng, L=_L, n_sat=6, sigma=1.2):
    """Centrals plus Gaussian satellites, wrapped into the box."""
    nc = n // (1 + n_sat) + 1
    cen = rng.uniform(0, L, (nc, 3))
    sat = np.repeat(cen, n_sat, 0) + rng.normal(0, sigma, (nc * n_sat, 3))
    return (np.concatenate([cen, sat]) % L)[:n]


def _shapes(n, rng):
    th = rng.uniform(0, 2 * np.pi, n)
    return np.column_stack([np.cos(th), np.sin(th)]), rng.uniform(0.05, 0.6, n)


def _ns(n_max):
    return np.arange(-n_max, n_max + 1)


# ---------------------------------------------------------------------------
# 1. Sign convention
# ---------------------------------------------------------------------------

def _one_triangle(axis_angle, leg_angles, radii=(1.3, 2.6), e=0.4, los=2):
    """A shape vertex at the box centre and two legs, all in one plane perpendicular to LOS."""
    not_los = [a for a in range(3) if a != los]
    centre = np.full(3, _L / 2)
    legs = []
    for r, ang in zip(radii, leg_angles):
        p = centre.copy()
        p[not_los[0]] += r * np.cos(ang)
        p[not_los[1]] += r * np.sin(ang)
        legs.append(p)
    pos = np.array(legs)
    axis = np.array([[np.cos(axis_angle), np.sin(axis_angle)]])
    ss = _sample(pos, np.ones(2), pos_s=centre[None, :], w_s=np.ones(1),
                 axis=axis, e=np.array([e]), los=los)
    return accumulate_triplets(ss, r_bins=_RBINS, pi_max=_PIMAX, n_max=2, boxsize=_L,
                               stats="gg+")


@pytest.mark.parametrize("los", [0, 1, 2])
def test_radial_alignment_is_positive(los):
    """Major axis along the bisector of the two legs: Re Gamma > 0 (radial positive), Im = 0."""
    legs = (0.3, 1.1)
    g = _one_triangle(axis_angle=np.mean(legs), leg_angles=legs, los=los)
    ib1, ib2 = np.searchsorted(_RBINS, [1.3, 2.6], side="right") - 1
    z = g.SDD[2, ib1, ib2]                                    # n = 0
    assert z.real == pytest.approx(0.4, abs=1e-12)
    assert z.imag == pytest.approx(0.0, abs=1e-12)


def test_tangential_alignment_is_negative():
    legs = (0.3, 1.1)
    g = _one_triangle(axis_angle=np.mean(legs) + np.pi / 2, leg_angles=legs)
    ib1, ib2 = np.searchsorted(_RBINS, [1.3, 2.6], side="right") - 1
    assert g.SDD[2, ib1, ib2].real == pytest.approx(-0.4, abs=1e-12)


def test_cross_component_sign_is_treecorr():
    """Axis along x, legs at 0 and 90 degrees: bisector at 45 degrees, so e_+ = 0 and the
    2-point e_x = e sin 2(zeta - beta) = +e. TreeCorr's convention carries e_+ - i e_x, so
    Im = -e: opposite to the package's w_gx sign (plans/3PCF_PLAN.md §2)."""
    g = _one_triangle(axis_angle=0.0, leg_angles=(0.0, np.pi / 2))
    ib1, ib2 = np.searchsorted(_RBINS, [1.3, 2.6], side="right") - 1
    z = g.SDD[2, ib1, ib2]
    assert z.real == pytest.approx(0.0, abs=1e-12)
    assert z.imag == pytest.approx(-0.4, abs=1e-12)
    # the same pair through the 2-point definition, about the 45-degree direction
    e_plus, e_cross = MeasureIABox.get_ellipticity_from_direction(0.4, np.cos(np.pi / 4),
                                                                  np.sin(np.pi / 4))
    assert (z.real, z.imag) == pytest.approx((e_plus, -e_cross), abs=1e-12)


def test_hand_built_multipoles_and_ordering():
    """Both orderings of the two legs, with their theta = +-(phi_k - phi_j) phases."""
    phi1, phi2, beta, e = 0.2, 1.4, 0.5, 0.3
    g = _one_triangle(axis_angle=beta, leg_angles=(phi1, phi2), e=e)
    ib1, ib2 = np.searchsorted(_RBINS, [1.3, 2.6], side="right") - 1
    shape = e * np.exp(-2j * (0.5 * (phi1 + phi2) - beta))      # e_+ - i e_x
    for t, n in enumerate(_ns(2)):
        assert g.SDD[t, ib1, ib2] == pytest.approx(shape * np.exp(-1j * n * (phi2 - phi1)), abs=1e-12)
        assert g.SDD[t, ib2, ib1] == pytest.approx(shape * np.exp(-1j * n * (phi1 - phi2)), abs=1e-12)
    others = np.ones((len(_RBINS) - 1,) * 2, bool)
    others[ib1, ib2] = others[ib2, ib1] = False
    # diagonal bins hold the j = k term added in the W product and subtracted again: zero to rounding
    np.testing.assert_allclose(g.SDD[:, others], 0, atol=1e-14)


def test_equals_treecorr_convention():
    """SDD_n is TreeCorr's GNN multipole with g = eps: eps e^{-2 i zeta} e^{-i n theta}."""
    phi1, phi2, beta, e = 0.2, 1.4, 0.5, 0.3
    g = _one_triangle(axis_angle=beta, leg_angles=(phi1, phi2), e=e)
    ib1, ib2 = np.searchsorted(_RBINS, [1.3, 2.6], side="right") - 1
    eps = e * np.exp(2j * beta)
    tc = eps * np.exp(-1j * (phi1 + phi2)) * np.exp(-1j * _ns(2) * (phi2 - phi1))
    assert g.SDD[:, ib1, ib2] == pytest.approx(tc, abs=1e-12)


def test_matches_treecorr_gnn_multipoles():
    """TreeCorr GNNCorrelation (LogMultipole, g1 + i g2 = eps) on a thin slab, unwrapped: equal
    to SDD_n with no conjugation or sign change, j = k excluded in both. TreeCorr's periodic
    metric is not used (in 5.1.3 its LogMultipole output looked broken, plans/3PCF_M0_DERIVATION.md),
    so the catalogue sits well inside a large box and never wraps."""
    treecorr = pytest.importorskip("treecorr")
    rng = np.random.default_rng(_SEED + 5)
    big = 1000.0
    pos = _clustered(600, rng, L=50.0) + 100.0
    pos[:, 2] = 100.0 + rng.uniform(0, 4.0, len(pos))       # every |Pi| < 4 < pi_max
    axis, e = _shapes(len(pos), rng)
    w = rng.uniform(0.5, 1.5, len(pos))
    w_s = rng.uniform(0.5, 1.5, len(pos))
    eps = e * (axis[:, 0] + 1j * axis[:, 1]) ** 2
    g = accumulate_triplets(_sample(pos, w, w_s=w_s, axis=axis, e=e), r_bins=_RBINS,
                            pi_max=_PIMAX, n_max=4, boxsize=big, stats="gg+")
    cg = treecorr.Catalog(x=pos[:, 0], y=pos[:, 1], g1=eps.real, g2=eps.imag, w=w_s)
    cn = treecorr.Catalog(x=pos[:, 0], y=pos[:, 1], w=w)
    gnn = treecorr.GNNCorrelation(min_sep=_RBINS[0], max_sep=_RBINS[-1], nbins=len(_RBINS) - 1,
                                  bin_type="LogMultipole", max_n=4, bin_slop=0, angle_slop=0)
    gnn.process(cg, cn)
    tc = np.moveaxis(gnn.raw_zeta, 2, 0)                     # (n, r1, r2)
    np.testing.assert_allclose(g.SDD, tc, rtol=0, atol=1e-6 * np.abs(tc).max())


# ---------------------------------------------------------------------------
# 2. Against the brute-force reference
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("los", [0, 1, 2])
@pytest.mark.parametrize("separate_shapes", [False, True])
def test_gplus_matches_reference(los, separate_shapes):
    rng = np.random.default_rng(_SEED + los)
    pos = _clustered(260, rng)
    w = rng.uniform(0.5, 1.5, len(pos))
    pos_s = _clustered(150, rng) if separate_shapes else pos
    axis, e = _shapes(len(pos_s), rng)
    w_s = rng.uniform(0.5, 1.5, len(pos_s))
    ss = _sample(pos, w, pos_s=pos_s, w_s=w_s, axis=axis, e=e, los=los)
    g = accumulate_triplets(ss, r_bins=_RBINS, pi_max=_PIMAX, n_max=4, boxsize=_L, stats="gg+")
    Z = ref.triplets(pos_s, pos, w, L=_L, r_bins=_RBINS, pi_max=_PIMAX, n_max=4, los=los,
                     vertex_weight=w_s, axis=axis, e=e)
    assert np.abs(Z).max() > 0
    np.testing.assert_allclose(g.SDD, Z, rtol=0, atol=1e-13 * np.abs(Z).max())
    SD = ref.two_point(pos_s, pos, w, L=_L, r_bins=_RBINS, pi_max=_PIMAX, los=los,
                       vertex_weight=w_s, axis=axis, e=e)
    np.testing.assert_allclose(g.SD, SD, rtol=0, atol=1e-13 * np.abs(SD).max())


@pytest.mark.parametrize("los", [0, 2])
def test_ggg_matches_reference(los):
    rng = np.random.default_rng(_SEED + 10 + los)
    pos = _clustered(260, rng)
    w = rng.uniform(0.5, 1.5, len(pos))
    g = accumulate_triplets(_sample(pos, w, los=los), r_bins=_RBINS, pi_max=_PIMAX, n_max=4,
                            boxsize=_L, stats="ggg")
    Z = ref.triplets(pos, pos, w, L=_L, r_bins=_RBINS, pi_max=_PIMAX, n_max=4, los=los,
                     vertex_weight=w)
    np.testing.assert_allclose(g.DDD, Z, rtol=0, atol=1e-13 * np.abs(Z).max())
    DD = ref.two_point(pos, pos, w, L=_L, r_bins=_RBINS, pi_max=_PIMAX, los=los, vertex_weight=w)
    np.testing.assert_allclose(g.DD, DD.real, rtol=1e-13)
    assert g.SDD is None and g.SD is None


def test_both_equals_separate_runs():
    rng = np.random.default_rng(_SEED + 20)
    pos = _clustered(200, rng)
    axis, e = _shapes(len(pos), rng)
    w = rng.uniform(0.5, 1.5, len(pos))
    ss = _sample(pos, w, axis=axis, e=e)
    kw = dict(r_bins=_RBINS, pi_max=_PIMAX, n_max=3, boxsize=_L)
    both = accumulate_triplets(ss, stats="both", **kw)
    gp = accumulate_triplets(ss, stats="gg+", **kw)
    gg = accumulate_triplets(ss, stats="ggg", **kw)
    np.testing.assert_array_equal(both.SDD, gp.SDD)
    np.testing.assert_array_equal(both.DDD, gg.DDD)
    np.testing.assert_array_equal(both.SD, gp.SD)
    np.testing.assert_array_equal(both.DD, gg.DD)


def test_wraps_across_the_box_edge():
    """A cluster straddling the corner of the box: the same result as the shifted catalogue."""
    rng = np.random.default_rng(_SEED + 30)
    pos = _clustered(200, rng)
    axis, e = _shapes(len(pos), rng)
    w = rng.uniform(0.5, 1.5, len(pos))
    shift = np.array([_L / 2 - 0.7, _L / 2 - 0.3, _L / 2 - 0.5])
    kw = dict(r_bins=_RBINS, pi_max=_PIMAX, n_max=3, boxsize=_L, stats="both")
    a = accumulate_triplets(_sample(pos, w, axis=axis, e=e), **kw)
    b = accumulate_triplets(_sample((pos + shift) % _L, w, axis=axis, e=e), **kw)
    for f in ("SDD", "DDD", "SD", "DD"):
        np.testing.assert_allclose(getattr(b, f), getattr(a, f), rtol=1e-11, atol=1e-11)


def test_linear_binning_matches_reference():
    rng = np.random.default_rng(_SEED + 40)
    pos = _clustered(220, rng)
    axis, e = _shapes(len(pos), rng)
    w = np.ones(len(pos))
    r_bins = np.linspace(0.5, 8.0, 5)
    g = accumulate_triplets(_sample(pos, w, axis=axis, e=e), r_bins=r_bins, pi_max=_PIMAX,
                            n_max=3, boxsize=_L, stats="gg+", binning="linear")
    Z = ref.triplets(pos, pos, w, L=_L, r_bins=r_bins, pi_max=_PIMAX, n_max=3, los=2,
                     vertex_weight=w, axis=axis, e=e)
    np.testing.assert_allclose(g.SDD, Z, rtol=0, atol=1e-13 * np.abs(Z).max())


# ---------------------------------------------------------------------------
# 3. Backends, chunking and symmetries
# ---------------------------------------------------------------------------

def test_tree_brute_and_chunking_agree():
    rng = np.random.default_rng(_SEED + 50)
    pos = _clustered(300, rng)
    axis, e = _shapes(len(pos), rng)
    w = rng.uniform(0.5, 1.5, len(pos))
    ss = _sample(pos, w, axis=axis, e=e)
    kw = dict(r_bins=_RBINS, pi_max=_PIMAX, n_max=4, boxsize=_L, stats="both")
    tree = accumulate_triplets(ss, backend="tree", chunk_size=1000, **kw)
    for other in (accumulate_triplets(ss, backend="brute", chunk_size=37, **kw),
                  accumulate_triplets(ss, backend="tree", chunk_size=1, **kw)):
        for f in ("SDD", "DDD", "SD", "DD"):
            np.testing.assert_allclose(getattr(other, f), getattr(tree, f), rtol=1e-12, atol=1e-12)


def test_pair_symmetry():
    """Swapping the two legs: Z_n(r1, r2) = Z_{-n}(r2, r1); for ggg also Z_{-n} = conj(Z_n)."""
    rng = np.random.default_rng(_SEED + 60)
    pos = _clustered(300, rng)
    axis, e = _shapes(len(pos), rng)
    g = accumulate_triplets(_sample(pos, np.ones(len(pos)), axis=axis, e=e), r_bins=_RBINS,
                            pi_max=_PIMAX, n_max=4, boxsize=_L, stats="both")
    for Z in (g.SDD, g.DDD):
        np.testing.assert_allclose(Z, np.swapaxes(Z[::-1], 1, 2), rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(g.DDD[::-1], np.conj(g.DDD), rtol=1e-12, atol=1e-10)


def test_self_terms_are_excluded():
    """One vertex and a single leg: no triplet exists (j != k), so every multipole is zero."""
    centre = np.full(3, _L / 2)
    leg = centre + np.array([1.0, 0.5, 0.2])
    ss = _sample(leg[None, :], np.array([2.0]), pos_s=centre[None, :], w_s=np.ones(1),
                 axis=np.array([[1.0, 0.0]]), e=np.array([0.5]))
    g = accumulate_triplets(ss, r_bins=_RBINS, pi_max=_PIMAX, n_max=3, boxsize=_L, stats="gg+")
    np.testing.assert_allclose(g.SDD, 0, atol=1e-14)
    assert np.abs(g.SD).max() > 0                            # the pair itself is there


def test_pi_window_is_half_open_and_per_leg():
    """Pi = vertex - leg in [-pi_max, pi_max), as in the 2-point code: a leg at Pi = -pi_max is
    kept, one at +pi_max dropped. The j-k side is unconstrained: two kept legs 1.9 pi_max apart
    along the line of sight still form a triplet."""
    centre = np.full(3, _L / 2)
    kept_low = centre + [1.0, 0.0, _PIMAX]            # Pi = -pi_max: kept
    kept_far = centre + [0.0, 2.0, -0.9 * _PIMAX]     # Pi = +0.9 pi_max: kept, 1.9 pi_max from kept_low
    dropped = centre + [0.0, -1.5, -_PIMAX]           # Pi = +pi_max: dropped
    for legs, n_triplets in (([kept_low, kept_far], 2), ([kept_low, dropped], 0),
                             ([kept_low, kept_far, dropped], 2)):
        legs = np.array(legs)
        ss = _sample(legs, np.ones(len(legs)), pos_s=centre[None, :], w_s=np.ones(1),
                     axis=np.array([[1.0, 0.0]]), e=np.array([1.0]))
        g = accumulate_triplets(ss, r_bins=_RBINS, pi_max=_PIMAX, n_max=1, boxsize=_L, stats="gg+")
        Z = ref.triplets(centre[None, :], legs, np.ones(len(legs)), L=_L, r_bins=_RBINS,
                         pi_max=_PIMAX, n_max=1, los=2, vertex_weight=np.ones(1),
                         axis=np.array([[1.0, 0.0]]), e=np.array([1.0]))
        np.testing.assert_allclose(g.SDD, Z, atol=1e-13)
        # |e| = 1 and unit weights: each ordered triplet contributes a unit-modulus term at n = 0
        count = ref.triplets(centre[None, :], legs, np.ones(len(legs)), L=_L, r_bins=_RBINS,
                             pi_max=_PIMAX, n_max=0, los=2, vertex_weight=np.ones(1))
        assert count[0].real.sum() == pytest.approx(n_triplets)
        assert (np.abs(g.SDD[1]) > 0).sum() == min(n_triplets, 2)


# ---------------------------------------------------------------------------
# 4. The two-point by-products against the existing pair kernel
# ---------------------------------------------------------------------------

def test_two_point_sums_match_pair_kernel(tmp_path):
    """SD = (S+D - i SxD) and DD of the existing kernel, summed over its Pi bins (R = 1/2)."""
    rng = np.random.default_rng(_SEED + 70)
    L = 205.0
    pos = _clustered(900, rng, L=L, sigma=2.0)
    axis, q = _shapes(len(pos), rng)
    q = 1 - q                                                # axis ratios in (0.4, 0.95)
    w = rng.uniform(0.5, 1.5, len(pos))
    data = {"Position": pos, "Position_shape_sample": pos, "Axis_Direction": axis, "q": q,
            "weight": w, "weight_shape_sample": w, "LOS": 2}
    obj = MeasureIABox(data, str(tmp_path / "t.hdf5"), simulation="TNG300", snapshot=99,
                       separation_limits=[0.5, 15.0], num_bins_r=6, num_bins_pi=8, pi_max=10.0)
    ss = pair_kernel.prepare_box_samples(data, None, len(pos), len(pos), shapes=True,
                                         ellipticity="distortion", base=obj)
    grids = pair_kernel.accumulate(ss, pair_kernel.BoxRpPi(obj), base=obj, R=0.5, shapes=True,
                                   chunk_axis="shape", backend="tree")
    t = accumulate_triplets(ss, r_bins=obj.r_bins, pi_max=10.0, n_max=1, boxsize=L, stats="both")
    sd = grids.Splus_D.sum(1) - 1j * grids.Scross_D.sum(1)
    np.testing.assert_allclose(t.SD, sd, rtol=1e-11, atol=1e-11 * np.abs(sd).max())
    np.testing.assert_allclose(t.DD, grids.DD.sum(1), rtol=1e-12)


# ---------------------------------------------------------------------------
# 5. Input validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kwargs, match", [
    (dict(stats="g+"), "stats"),
    (dict(backend="mp"), "backend"),
    (dict(r_bins=[0.0, 1.0, 2.0]), "smallest"),
    (dict(r_bins=[1.0, 0.5]), "increasing"),
    (dict(n_max=-1), "n_max"),
    (dict(n_max=1.5), "n_max"),
    (dict(pi_max=0.0), "pi_max"),
    (dict(r_bins=[0.5, 40.0]), "half the box"),
    (dict(pi_max=31.0), "half the box"),
])
def test_invalid_input(kwargs, match):
    rng = np.random.default_rng(1)
    pos = rng.uniform(0, _L, (20, 3))
    axis, e = _shapes(20, rng)
    args = dict(r_bins=_RBINS, pi_max=_PIMAX, n_max=2, boxsize=_L, stats="gg+")
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        accumulate_triplets(_sample(pos, np.ones(20), axis=axis, e=e), **args)


def test_gplus_needs_shapes():
    pos = np.random.default_rng(2).uniform(0, _L, (20, 3))
    with pytest.raises(ValueError, match="axis_direction"):
        accumulate_triplets(_sample(pos, np.ones(20)), r_bins=_RBINS, pi_max=_PIMAX, n_max=2,
                            boxsize=_L, stats="gg+")


def test_returns_triplet_grids():
    pos = np.random.default_rng(3).uniform(0, _L, (30, 3))
    g = accumulate_triplets(_sample(pos, np.ones(30)), r_bins=_RBINS, pi_max=_PIMAX, n_max=2,
                            boxsize=_L, stats="ggg")
    assert isinstance(g, TripletGrids)
    np.testing.assert_array_equal(g.n, _ns(2))
    assert g.DDD.shape == (5, 4, 4) and g.DD.shape == (4,)


# ---------------------------------------------------------------------------
# 6. M2 kernel options: vertex ranges, the shared 'both' search, the RDD histogram
# ---------------------------------------------------------------------------

def _m2_sample(rng, n_pos=400, n_shape=300, same=True):
    pos = _clustered(n_pos, rng, L=_L, sigma=1.5)
    pos_s = pos if same else _clustered(n_shape, rng, L=_L, sigma=1.5)
    axis, e = _shapes(len(pos_s), rng)
    w = rng.uniform(0.5, 1.5, len(pos))
    ws = w if same else rng.uniform(0.5, 1.5, len(pos_s))
    return SampleSet(pos=pos, pos_shape=pos_s, weight=w, weight_shape=ws, axis_direction=axis, e=e,
                     LOS_ind=2, not_LOS=np.array([0, 1]))


@pytest.mark.parametrize("same", [True, False])
def test_vertex_ranges_partition_the_sums(same):
    """Accumulating disjoint vertex ranges and adding them gives the full result (the mp workers)."""
    rng = np.random.default_rng(_SEED + 80)
    ss = _m2_sample(rng, same=same)
    kw = dict(r_bins=_RBINS, pi_max=_PIMAX, n_max=3, boxsize=_L, stats="both", rdd_s_grid=np.linspace(0, 8, 41))
    full = accumulate_triplets(ss, **kw)
    parts = [accumulate_triplets(ss, vertex_range=(i, i + 70), chunk_size=25, **kw) for i in range(0, 400, 70)]
    for name in ("SDD", "SD", "DDD", "DD", "RDD_H"):
        tot = sum(getattr(p, name) for p in parts)
        ref = getattr(full, name)
        np.testing.assert_allclose(tot, ref, rtol=1e-11, atol=1e-12 * np.abs(ref).max())


def test_shared_search_equals_separate_runs():
    """'both' on one sample (one shared neighbour search) == the gg+ and ggg runs apart."""
    rng = np.random.default_rng(_SEED + 81)
    ss = _m2_sample(rng)
    kw = dict(r_bins=_RBINS, pi_max=_PIMAX, n_max=4, boxsize=_L)
    both = accumulate_triplets(ss, stats="both", **kw)
    gp = accumulate_triplets(ss, stats="gg+", **kw)
    gg = accumulate_triplets(ss, stats="ggg", **kw)
    np.testing.assert_allclose(both.SDD, gp.SDD, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(both.SD, gp.SD, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(both.DDD, gg.DDD, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(both.DD, gg.DD, rtol=1e-12)


@pytest.mark.parametrize("backend", ["tree", "brute"])
def test_rdd_histogram_matches_pair_sum(backend):
    """H[s node] = sum_{j != k} w_j w_k (2 pi_max - |dz|)_+ with linear weights to the nodes."""
    rng = np.random.default_rng(_SEED + 82)
    ss = _m2_sample(rng, n_pos=250)
    grid = np.concatenate([np.linspace(0, 0.5, 6)[:-1], np.geomspace(0.5, 8, 30)])
    t = accumulate_triplets(ss, r_bins=_RBINS, pi_max=_PIMAX, n_max=0, boxsize=_L, stats="ggg",
                            backend=backend, rdd_s_grid=grid, chunk_size=60)
    pos, w = ss.pos, ss.weight
    d = pos[None, :, :] - pos[:, None, :]
    d -= _L * np.round(d / _L)
    s = np.hypot(d[..., 0], d[..., 1])
    T = 2 * _PIMAX - np.abs(d[..., 2])
    keep = (s < grid[-1]) & (T > 0) & ~np.eye(len(pos), dtype=bool)
    ww = (w[:, None] * w[None, :] * T)[keep]
    s = s[keep]
    H = np.zeros(len(grid))
    for x, v in zip(s, ww):
        i = min(np.searchsorted(grid, x, side="right") - 1, len(grid) - 2)
        f = (x - grid[i]) / (grid[i + 1] - grid[i])
        H[i] += v * (1 - f)
        H[i + 1] += v * f
    np.testing.assert_allclose(t.RDD_H, H, rtol=1e-11, atol=1e-11 * H.max())


@pytest.mark.parametrize("kwargs, match", [
    (dict(stats="gg+", rdd_s_grid=np.linspace(0, 8, 9)), "only used"),
    (dict(stats="ggg", rdd_s_grid=np.linspace(0.1, 8, 9)), "start at 0"),
    (dict(stats="ggg", rdd_s_grid=np.linspace(0, 31, 9)), "half the box"),
])
def test_invalid_rdd_grid(kwargs, match):
    rng = np.random.default_rng(2)
    ss = _m2_sample(rng, n_pos=20)
    with pytest.raises(ValueError, match=match):
        accumulate_triplets(ss, r_bins=_RBINS, pi_max=_PIMAX, n_max=1, boxsize=_L, **kwargs)


# ---------------------------------------------------------------------------
# 7. Jackknife (M3a): union deletion
# ---------------------------------------------------------------------------

def _labels(pos, n_side):
    cell = np.floor(pos / (_L / n_side)).astype(int) % n_side
    return (cell[:, 0] * n_side + cell[:, 1]) * n_side + cell[:, 2]


def _drop(ss, keep_pos, keep_shape):
    return SampleSet(pos=ss.pos[keep_pos], pos_shape=ss.pos_shape[keep_shape], weight=ss.weight[keep_pos],
                     weight_shape=ss.weight_shape[keep_shape], axis_direction=ss.axis_direction[keep_shape],
                     e=ss.e[keep_shape], LOS_ind=ss.LOS_ind, not_LOS=ss.not_LOS)


@pytest.mark.parametrize("same", [True, False])
@pytest.mark.parametrize("backend", ["tree", "brute"])
def test_jackknife_union_deletion(same, backend):
    """Realisation k (full - X_jk[k]) == the sums of a run without the galaxies of sub-box k."""
    rng = np.random.default_rng(_SEED + 90)
    ss = _m2_sample(rng, n_pos=500, n_shape=400, same=same)
    n_side = 3
    jp, js = _labels(ss.pos, n_side), _labels(ss.pos_shape, n_side)
    grid = np.linspace(0, 16, 33)
    kw = dict(r_bins=_RBINS, pi_max=_PIMAX, n_max=3, boxsize=_L, stats="both", rdd_s_grid=grid,
              backend=backend, chunk_size=70)
    full = accumulate_triplets(ss, jk_pos=jp, jk_shape=js, num_box=n_side ** 3, **kw)
    for k in (0, 4, 13, 26):
        cut = accumulate_triplets(_drop(ss, jp != k, js != k), **kw)
        for name in ("SDD", "SD", "DDD", "DD", "RDD_H"):
            got = getattr(full, name) - getattr(full, name + "_jk")[k]
            ref_k = getattr(cut, name)
            np.testing.assert_allclose(got, ref_k, rtol=1e-9, atol=1e-10 * np.abs(getattr(full, name)).max(),
                                       err_msg=f"{name} k={k}")


def test_jackknife_vertex_ranges_and_full_sums():
    """With labels the full sums are unchanged, and vertex ranges still partition every grid."""
    rng = np.random.default_rng(_SEED + 91)
    ss = _m2_sample(rng, n_pos=400)
    jp = _labels(ss.pos, 2)
    kw = dict(r_bins=_RBINS, pi_max=_PIMAX, n_max=2, boxsize=_L, stats="both",
              rdd_s_grid=np.linspace(0, 16, 17))
    plain = accumulate_triplets(ss, **kw)
    kw.update(jk_pos=jp, jk_shape=jp, num_box=8)
    full = accumulate_triplets(ss, **kw)
    parts = [accumulate_triplets(ss, vertex_range=(i, i + 90), chunk_size=40, **kw) for i in range(0, 400, 90)]
    for name in ("SDD", "SD", "DDD", "DD", "RDD_H", "SDD_jk", "SD_jk", "DDD_jk", "DD_jk", "RDD_H_jk"):
        ref_ = getattr(full, name)
        np.testing.assert_allclose(sum(getattr(p, name) for p in parts), ref_, rtol=1e-11,
                                   atol=1e-12 * np.abs(ref_).max(), err_msg=name)
        if not name.endswith("_jk"):
            np.testing.assert_allclose(ref_, getattr(plain, name), rtol=1e-11, atol=1e-12 * np.abs(ref_).max())
