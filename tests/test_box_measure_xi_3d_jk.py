"""
test_box_measure_xi_3d_jk.py
============================
Milestone 3 of the 3D alignment work (plans/3D_ALIGNMENT_PLAN.md): the jackknife of
``MeasureIABox.measure_xi_3d``.

  1. Union deletion: realisation k equals a full-sample measurement of the catalogue
     with sub-box k's galaxies removed from both samples (DD, S_ED, S_EE, ED, EE)
  2. Uncorrected RR (jk_edge_correction=False): the shell count in V (1 - 1/N_jk) with
     the retained weight sums
  3. Edge correction: exact union RR for gg / g+ / ++, the gg DR and RD terms against the
     independent reference in box_jk_reference, the g+ shape-random term S_ED R (M4) against
     an explicit random catalogue, the pair means untouched
  4. Backends brute == tree == multiprocessing; 'gg' == the gg of 'all'; the full-sample
     datasets equal the num_jk = 0 measurement
  5. Covariance: mean, errors and covariance written for every group, as the realisations give
"""

import numpy as np
import pytest
import h5py

from measureia import MeasureIABox
from measureia import box_jk_analytic
from measureia.measure_IA_base import PRODUCTS_3D

import box_jk_reference as ref

L, SEP, NR = 60.0, [0.5, 15.0], 5
NUM_JK, L_SUB = 8, 2
R_BINS = np.logspace(np.log10(SEP[0]), np.log10(SEP[1]), NR + 1)


def _catalogue(n_pos=320, n_shape=260, seed=20261213):
    rng = np.random.default_rng(seed)
    return {
        "Position": rng.uniform(0, L, (n_pos, 3)),
        "Position_shape_sample": rng.uniform(0, L, (n_shape, 3)),
        "Axis_Direction": rng.normal(size=(n_shape, 3)),
        "Axis_Direction_density_sample": rng.normal(size=(n_pos, 3)),
        "weight": rng.uniform(0.5, 1.5, n_pos),
        "weight_shape_sample": rng.uniform(0.5, 1.5, n_shape),
    }


def _labels(p):
    ix = np.floor(p / (L / L_SUB)).astype(int)
    return ix[:, 0] * L_SUB ** 2 + ix[:, 1] * L_SUB + ix[:, 2]


def _obj(cat, path, num_nodes=1):
    return MeasureIABox(cat, str(path), boxsize=L, separation_limits=SEP, num_bins_r=NR, num_nodes=num_nodes)


def _read(path):
    out = {}
    with h5py.File(path, "r") as f:
        f.visititems(lambda n, o: out.__setitem__(n, o[()]) if isinstance(o, h5py.Dataset) else None)
    return out


def _run(cat, path, corr_type="all", temp=None, num_nodes=1, **kw):
    _obj(cat, path, num_nodes).measure_xi_3d("d", corr_type, num_jk=NUM_JK,
                                             temp_file_path=str(path.parent) if temp is None else temp, **kw)
    return _read(path)


@pytest.fixture(scope="module")
def cat():
    return _catalogue()


@pytest.fixture(scope="module")
def corrected(cat, tmp_path_factory):
    return _run(cat, tmp_path_factory.mktemp("c") / "o.hdf5")


@pytest.fixture(scope="module")
def uncorrected(cat, tmp_path_factory):
    return _run(cat, tmp_path_factory.mktemp("u") / "o.hdf5", jk_edge_correction=False)


def jk(group, k, suffix=""):
    return f"{group}/d_jk{NUM_JK}/d_{k}{suffix}"


# ---------------------------------------------------------------------------
# 1. Union deletion
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k", [0, 3, 7])
def test_realisation_is_the_catalogue_without_the_subbox(cat, uncorrected, tmp_path, k):
    keep_p = _labels(cat["Position"]) != k
    keep_s = _labels(cat["Position_shape_sample"]) != k
    sub = {"Position": cat["Position"][keep_p], "Position_shape_sample": cat["Position_shape_sample"][keep_s],
           "Axis_Direction": cat["Axis_Direction"][keep_s],
           "Axis_Direction_density_sample": cat["Axis_Direction_density_sample"][keep_p],
           "weight": cat["weight"][keep_p], "weight_shape_sample": cat["weight_shape_sample"][keep_s]}
    p = tmp_path / "sub.hdf5"
    _obj(sub, p).measure_xi_3d("d", "all", temp_file_path=str(tmp_path))
    s = _read(p)
    o = uncorrected
    np.testing.assert_allclose(o[jk("3d/xi_gg", k, "_DD")], s["3d/xi_gg/d_DD"], rtol=1e-12)
    np.testing.assert_allclose(o[jk("3d/ED", k, "_SD")], s["3d/ED/d_SD"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(o[jk("3d/EE", k, "_SS")], s["3d/EE/d_SS"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(o[jk("3d/ED", k)], s["3d/ED/d"], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(o[jk("3d/EE", k)], s["3d/EE/d"], rtol=1e-10, atol=1e-12)


# ---------------------------------------------------------------------------
# 2. Uncorrected RR
# ---------------------------------------------------------------------------

def test_uncorrected_rr(cat, uncorrected):
    lp, ls = _labels(cat["Position"]), _labels(cat["Position_shape_sample"])
    for k in range(NUM_JK):
        Wp = cat["weight"][lp != k].sum()
        Ws = cat["weight_shape_sample"][ls != k].sum()
        want = 4 * np.pi / 3 * np.diff(R_BINS ** 3) * Wp * Ws / (L ** 3 * (1 - 1 / NUM_JK))
        np.testing.assert_allclose(uncorrected[jk("3d/xi_gg", k, "_RR")], want, rtol=1e-12)
        DD = uncorrected[jk("3d/xi_gg", k, "_DD")]
        np.testing.assert_allclose(uncorrected[jk("3d/xi_gg", k)], DD / want - 1, rtol=1e-12)
        np.testing.assert_allclose(uncorrected[jk("3d/xi_g_plus", k)],
                                   uncorrected[jk("3d/xi_g_plus", k, "_SD")] / want, rtol=1e-12)


# ---------------------------------------------------------------------------
# 3. Edge correction
# ---------------------------------------------------------------------------

def test_corrected_rr_is_the_exact_union_rr(cat, corrected):
    lp, ls = _labels(cat["Position"]), _labels(cat["Position_shape_sample"])
    rr = box_jk_analytic.exact_union_rr(L_SUB, boxsize=L, r_bins=R_BINS, bins2=np.array([-1.0, 1.0]),
                                        binning="rmu")[:, 0]
    for k in range(NUM_JK):
        n_pairs = cat["weight"][lp != k].sum() * cat["weight_shape_sample"][ls != k].sum()
        for g in ("3d/xi_gg", "3d/xi_g_plus", "3d/xi_plus_plus"):
            np.testing.assert_allclose(corrected[jk(g, k, "_RR")], n_pairs * rr, rtol=1e-12, err_msg=g)
        np.testing.assert_allclose(corrected[jk("3d/xi_plus_plus", k)],
                                   corrected[jk("3d/xi_plus_plus", k, "_SS")] / (n_pairs * rr), rtol=1e-12)


def test_gg_random_terms_against_the_reference(cat, corrected):
    lp, ls = _labels(cat["Position"]), _labels(cat["Position_shape_sample"])
    zeros = np.zeros(len(ls))
    DR, RD, _ = ref.dr_terms(cat["Position"], cat["Position_shape_sample"], zeros, zeros, lp, ls, NUM_JK,
                             boxsize=L, r_bins=R_BINS, bins2=np.array([-1.0, 1.0]), binning="rmu",
                             w=cat["weight"], w_shape=cat["weight_shape_sample"])
    per_pair = 4 * np.pi / 3 * np.diff(R_BINS ** 3) / (L ** 3 * (1 - 1 / NUM_JK))
    for k in range(NUM_JK):
        n_pairs = cat["weight"][lp != k].sum() * cat["weight_shape_sample"][ls != k].sum()
        # quadrature tolerance of the r-mu overlaps, as in test_box_jk_analytic_geometry
        np.testing.assert_allclose(corrected[jk("3d/xi_gg", k, "_RD")] / n_pairs, DR[k, :, 0],
                                   rtol=0, atol=1e-2 * per_pair.max())
        np.testing.assert_allclose(corrected[jk("3d/xi_gg", k, "_SR")] / n_pairs, RD[k, :, 0],
                                   rtol=0, atol=1e-2 * per_pair.max())
        DD = corrected[jk("3d/xi_gg", k, "_DD")]
        RR = corrected[jk("3d/xi_gg", k, "_RR")]
        RD_k, SR_k = corrected[jk("3d/xi_gg", k, "_RD")], corrected[jk("3d/xi_gg", k, "_SR")]
        np.testing.assert_allclose(corrected[jk("3d/xi_gg", k)], (DD - RD_k - SR_k + RR) / RR, rtol=1e-12)


def test_g_plus_shape_random_term(cat, corrected, uncorrected):
    """xi_ED,k = (S_ED D_k - S_ED R_k) / RR_k with S_ED R_k = N_k x analytic_ed_terms (M4); without the
    correction there is no random term."""
    lp, ls = _labels(cat["Position"]), _labels(cat["Position_shape_sample"])
    EDR = box_jk_analytic.analytic_ed_terms(cat["Position_shape_sample"], cat["Axis_Direction"], ls, L_SUB,
                                            weight_shape=cat["weight_shape_sample"], boxsize=L, r_bins=R_BINS)
    assert np.abs(EDR).max() > 0
    for k in range(NUM_JK):
        n_pairs = cat["weight"][lp != k].sum() * cat["weight_shape_sample"][ls != k].sum()
        SR = corrected[jk("3d/xi_g_plus", k, "_SR")]
        np.testing.assert_allclose(SR, n_pairs * EDR[k], rtol=1e-12)
        SD, RR = corrected[jk("3d/xi_g_plus", k, "_SD")], corrected[jk("3d/xi_g_plus", k, "_RR")]
        np.testing.assert_allclose(corrected[jk("3d/xi_g_plus", k)], (SD - SR) / RR, rtol=1e-12)
        np.testing.assert_array_equal(SD, uncorrected[jk("3d/xi_g_plus", k, "_SD")])
        assert jk("3d/xi_g_plus", k, "_SR") not in uncorrected


def test_g_plus_shape_random_term_matches_explicit_randoms(tmp_path):
    """The analytic S_ED R_k against an explicit uniform random catalogue counted with the package's own
    union-deletion jackknife (positions = randoms): per retained pair, (S_ED R_k counted) / (N_R,k W_S,k).
    The randoms' own shot noise (each shell's sum fluctuates around zero) sets the tolerance; in the outer
    bins the term itself is many sigma, so a zero term would fail."""
    rng = np.random.default_rng(5)
    box, sep, nr, n_s, n_ran = 60.0, [2.0, 30.0], 4, 150, 150_000
    shape = rng.uniform(0, box, (n_s, 3))
    axis = rng.normal(size=(n_s, 3))
    ws = rng.uniform(0.5, 1.5, n_s)
    ran = rng.uniform(0, box, (n_ran, 3))
    p = tmp_path / "ran.hdf5"
    MeasureIABox({"Position": ran, "Position_shape_sample": shape, "Axis_Direction": axis,
                  "weight": np.ones(n_ran), "weight_shape_sample": ws}, str(p), boxsize=box, separation_limits=sep,
                 num_bins_r=nr).measure_xi_3d("r", "g+", num_jk=NUM_JK, temp_file_path=str(tmp_path),
                                              jk_edge_correction=False)
    out = _read(p)
    r_bins = np.logspace(np.log10(sep[0]), np.log10(sep[1]), nr + 1)
    lab = lambda x: (np.floor(x / (box / L_SUB)).astype(int) @ [L_SUB ** 2, L_SUB, 1])
    ls, lr = lab(shape), lab(ran)
    n_ran_k = n_ran - np.bincount(lr, minlength=NUM_JK)
    w_s_k = ws.sum() - np.bincount(ls, weights=ws, minlength=NUM_JK)
    counted = np.array([out[f"3d/xi_g_plus/r_jk{NUM_JK}/r_{k}_SD"] for k in range(NUM_JK)])
    counted /= (n_ran_k * w_s_k)[:, None]
    analytic = box_jk_analytic.analytic_ed_terms(shape, axis, ls, L_SUB, weight_shape=ws, boxsize=box, r_bins=r_bins)
    # shot noise of the counted sum: var ~ sum_j w_j^2 n_R V_b <((a.s^)^2 - 1/3)^2> = ... x 4/45
    V_b = 4 * np.pi / 3 * np.diff(r_bins ** 3)
    w2 = np.array([(ws[ls != k] ** 2).sum() for k in range(NUM_JK)])
    sigma = np.sqrt(w2[:, None] * (n_ran_k / box ** 3)[:, None] * V_b[None] * 4 / 45) / (n_ran_k * w_s_k)[:, None]
    z = (counted - analytic) / sigma
    assert np.all(np.abs(z) < 4) and np.sqrt(np.mean(z ** 2)) < 2
    # the term changes sign between realisations; over them it is far above the noise in the outer bin
    assert np.sqrt(np.mean((analytic[:, -1] / sigma[:, -1]) ** 2)) > 5


def test_pair_means_are_not_corrected(corrected, uncorrected):
    for g in ("3d/ED", "3d/EE"):
        for k in range(NUM_JK):
            np.testing.assert_array_equal(corrected[jk(g, k)], uncorrected[jk(g, k)])


def test_full_sample_is_untouched_by_the_jackknife(cat, corrected, tmp_path):
    p = tmp_path / "nojk.hdf5"
    _obj(cat, p).measure_xi_3d("d", "all", temp_file_path=str(tmp_path))
    plain = _read(p)
    for name, arr in plain.items():
        np.testing.assert_allclose(corrected[name], arr, rtol=1e-12, atol=1e-14, err_msg=name)


def test_ed_only_needs_no_half_box(cat, tmp_path):
    """r_max beyond half the box is fine for the pair means, which are not edge-corrected."""
    p = tmp_path / "far.hdf5"
    MeasureIABox(cat, str(p), boxsize=L, separation_limits=[0.5, 40.0], num_bins_r=NR).measure_xi_3d(
        "d", "ED", num_jk=NUM_JK, temp_file_path=False)
    assert f"3d/ED/d_jackknife_{NUM_JK}" in _read(p)


# ---------------------------------------------------------------------------
# 4. Backends
# ---------------------------------------------------------------------------

def test_brute_tree_multiprocessing_agree(cat, corrected, tmp_path):
    brute = _run(cat, tmp_path / "b.hdf5", temp=False)
    mp = _run(cat, tmp_path / "m.hdf5", num_nodes=2, chunk_size=70)
    assert set(brute) == set(corrected) == set(mp)
    for name in corrected:
        np.testing.assert_allclose(brute[name], corrected[name], rtol=1e-11, atol=1e-13, err_msg=name)
        np.testing.assert_allclose(mp[name], corrected[name], rtol=1e-11, atol=1e-13, err_msg=name)


@pytest.mark.parametrize("temp", ["tree", "brute", "mp"])
def test_gg_path_matches_all(cat, corrected, tmp_path, temp):
    o = _run(cat, tmp_path / "gg.hdf5", corr_type="gg", temp=False if temp == "brute" else None,
             num_nodes=2 if temp == "mp" else 1)
    for name in o:
        np.testing.assert_allclose(o[name], corrected[name], rtol=1e-11, atol=1e-13, err_msg=name)


def test_masks(cat, tmp_path):
    """Masks select both the pairs and the jackknife labels (a full mask dictionary, as the other
    box jackknife backends require)."""
    keep_p = np.arange(320) % 5 != 0
    keep_s = np.arange(260) % 4 != 0
    masks = {"Position": keep_p, "Position_shape_sample": keep_s, "Axis_Direction": keep_s,
             "weight": keep_p, "weight_shape_sample": keep_s}
    a = _run(cat, tmp_path / "masked.hdf5", corr_type="ED", masks=masks)
    sub = {"Position": cat["Position"][keep_p], "Position_shape_sample": cat["Position_shape_sample"][keep_s],
           "Axis_Direction": cat["Axis_Direction"][keep_s],
           "weight": cat["weight"][keep_p], "weight_shape_sample": cat["weight_shape_sample"][keep_s]}
    b = _run(sub, tmp_path / "sub.hdf5", corr_type="ED")
    assert set(a) == set(b)
    for name in b:
        np.testing.assert_allclose(a[name], b[name], rtol=1e-11, atol=1e-13, err_msg=name)


# ---------------------------------------------------------------------------
# 5. Covariance
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("group", PRODUCTS_3D["all"])
def test_covariance(corrected, group):
    real = np.array([corrected[jk(group, k)] for k in range(NUM_JK)])
    mean = real.mean(axis=0)
    cov = (NUM_JK - 1) / NUM_JK * (real - mean).T @ (real - mean)
    np.testing.assert_allclose(corrected[f"{group}/d_mean_{NUM_JK}"], mean, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(corrected[f"{group}/d_jackknife_cov_{NUM_JK}"], cov, rtol=1e-10, atol=1e-18)
    np.testing.assert_allclose(corrected[f"{group}/d_jackknife_{NUM_JK}"], np.sqrt(np.diag(cov)),
                               rtol=1e-10, atol=1e-15)
