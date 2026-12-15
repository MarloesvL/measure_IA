"""
test_box_measure_3pcf.py
========================
Milestone 2 of the projected 3PCF work (plans/3PCF_PLAN.md): the full-sample (no jackknife)
``MeasureIABox.measure_3pcf`` -- analytic random terms, estimators, backends and output.

  1. Output layout: which groups and datasets each corr_type writes
  2. Reductions against an independent brute-force triplet sum and the plan's formulas
  3. Analytic random terms against explicit random catalogues (small boxes; the extensive
     tests at realistic densities are milestone M3b)
  4. Null tests: Gamma_gg+ and zeta_ggg consistent with zero without a 3-point signal
  5. Backends: brute == tree == multiprocessing; 'both' == the separate runs
  6. theta binning, responsivity, masks and input validation
"""

import numpy as np
import pytest
import h5py

from measureia import MeasureIABox
from measureia import threept_analytic as ta
from measureia.measure_IA_base import PRODUCTS_3PCF

import triplet_reference as ref

L, SEP, NR, PI_MAX, NPI = 60.0, [0.5, 8.0], 4, 6.0, 4
SEED = 20261214


def _clustered(n, rng, n_sat=6, sigma=1.2):
	n_c = n // n_sat
	centres = rng.uniform(0, L, (n_c, 3))
	pos = np.repeat(centres, n_sat, axis=0) + rng.normal(scale=sigma, size=(n_c * n_sat, 3))
	return np.vstack([pos, rng.uniform(0, L, (n - len(pos), 3))]) % L


def _catalogue(rng, n_pos=600, n_shape=None, clustered=True, weights=True, eps=None):
	"""Shapes from complex ellipticities ``eps`` (distortion; random if not given)."""
	pos = _clustered(n_pos, rng) if clustered else rng.uniform(0, L, (n_pos, 3))
	pos_s = pos if n_shape is None else (_clustered(n_shape, rng) if clustered else rng.uniform(0, L, (n_shape, 3)))
	if eps is None:
		eps = 0.3 * rng.uniform(0, 1, len(pos_s)) * np.exp(1j * rng.uniform(0, 2 * np.pi, len(pos_s)))
	e = np.minimum(np.abs(eps), 0.95)
	beta = 0.5 * np.angle(eps)
	cat = {"Position": pos, "Position_shape_sample": pos_s,
		   "Axis_Direction": np.column_stack([np.cos(beta), np.sin(beta)]),
		   "q": np.sqrt((1 - e) / (1 + e)), "LOS": 2}
	if weights:
		cat["weight"] = rng.uniform(0.5, 1.5, len(pos))
		cat["weight_shape_sample"] = (cat["weight"] if n_shape is None else rng.uniform(0.5, 1.5, len(pos_s)))
	return cat


def _obj(cat, path, num_nodes=1, **kw):
	return MeasureIABox(cat, str(path), boxsize=L, separation_limits=SEP, num_bins_r=NR, num_bins_pi=NPI,
						pi_max=PI_MAX, num_nodes=num_nodes, **kw)


def _read(path):
	out = {}
	with h5py.File(path, "r") as f:
		def visit(name, obj):
			if isinstance(obj, h5py.Dataset):
				out[name] = obj[()]
		f.visititems(visit)
	return out


def _measure(cat, path, corr_type, backend="tree", num_nodes=1, **kw):
	tmp = False if backend == "brute" else str(path.parent)
	_obj(cat, path, num_nodes=num_nodes).measure_3pcf("d", corr_type, temp_file_path=tmp, **kw)
	return _read(path)


# ---------------------------------------------------------------------------
# 1. Output layout
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("corr_type", ["gg+", "ggg", "both"])
def test_output_layout(corr_type, tmp_path):
	rng = np.random.default_rng(SEED)
	out = _measure(_catalogue(rng, 300), tmp_path / "o.hdf5", corr_type, n_max=3)
	expect = {
		"3pcf/gg_plus": ["", "_SDD", "_SRD", "_SDR", "_RRR", "_SD", "_n", "_r"],
		"3pcf/ggg": ["", "_DDD", "_RDD", "_DDR", "_DRD", "_RRR", "_DD", "_n", "_r"],
	}
	keys = set()
	for group in PRODUCTS_3PCF[corr_type]:
		keys |= {f"{group}/d{s}" for s in expect[group]}
	assert set(out) == keys
	for group in PRODUCTS_3PCF[corr_type]:
		assert out[f"{group}/d"].shape == (7, NR, NR)
		assert np.iscomplexobj(out[f"{group}/d"])
		np.testing.assert_array_equal(out[f"{group}/d_n"], np.arange(-3, 4))
		assert out[f"{group}/d_r"].shape == (NR,)


def test_snapshot_group(tmp_path):
	rng = np.random.default_rng(SEED)
	p = tmp_path / "s.hdf5"
	MeasureIABox(_catalogue(rng, 200), str(p), simulation="TNG300", snapshot=99, separation_limits=SEP,
				 num_bins_r=NR, num_bins_pi=NPI, pi_max=PI_MAX).measure_3pcf("d", "ggg", n_max=1,
																			  temp_file_path=False)
	assert "Snapshot_99/3pcf/ggg/d" in _read(p)


# ---------------------------------------------------------------------------
# 2. Reductions against a brute-force triplet sum
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("same", [True, False])
def test_gplus_against_brute_force(same, tmp_path):
	"""Gamma_n = (SDD - SRD - SDR)_n / RRR_0, every term recomputed from brute-force sums and the
	plan's formulas (SRD at n = +1, SDR at n = -1, shapes divided by 2R)."""
	rng = np.random.default_rng(SEED + 1)
	cat = _catalogue(rng, 500, n_shape=None if same else 350)
	n_max = 3
	out = _measure(cat, tmp_path / "g.hdf5", "gg+", n_max=n_max)
	obj = _obj(cat, tmp_path / "x.hdf5")
	q = cat["q"]
	e = (1 - q ** 2) / (1 + q ** 2)
	ws, w = cat["weight_shape_sample"], cat["weight"]
	R = np.sum(ws * (1 - e ** 2 / 2)) / np.sum(ws)
	geo = dict(L=L, r_bins=obj.r_bins, pi_max=PI_MAX, los=2)
	SDD = ref.triplets(cat["Position_shape_sample"], cat["Position"], w, n_max=n_max, vertex_weight=ws,
					   axis=cat["Axis_Direction"], e=e, **geo) / (2 * R)
	SD = ref.two_point(cat["Position_shape_sample"], cat["Position"], w, vertex_weight=ws,
					   axis=cat["Axis_Direction"], e=e, **geo) / (2 * R)
	V = np.pi * np.diff(obj.r_bins ** 2) * 2 * PI_MAX
	nbar = w.sum() / L ** 3
	SRD = nbar * V[:, None] * SD[None, :]
	SDR = nbar * SD[:, None] * V[None, :]
	RRR = ws.sum() * nbar ** 2 * np.outer(V, V)
	G = SDD.copy()
	G[n_max + 1] -= SRD
	G[n_max - 1] -= SDR
	G /= RRR
	g = "3pcf/gg_plus/d"
	tol = dict(rtol=1e-10, atol=1e-12)
	np.testing.assert_allclose(out[g + "_SDD"], SDD, rtol=1e-10, atol=1e-12 * np.abs(SDD).max())
	np.testing.assert_allclose(out[g + "_SD"], SD, rtol=1e-10, atol=1e-12 * np.abs(SD).max())
	np.testing.assert_allclose(out[g + "_SRD"], SRD, **tol)
	np.testing.assert_allclose(out[g + "_SDR"], SDR, **tol)
	np.testing.assert_allclose(out[g + "_RRR"], RRR, **tol)
	np.testing.assert_allclose(out[g], G, rtol=1e-9, atol=1e-10 * np.abs(G).max())


def test_ggg_against_brute_force(tmp_path):
	"""zeta_n = [DDD - RDD - delta_n0 (DDR + DRD - 2Q)] / Q with brute-force DDD and DD; RDD is the
	analytic term, checked separately (section 3)."""
	rng = np.random.default_rng(SEED + 2)
	cat = _catalogue(rng, 500)
	n_max = 2
	out = _measure(cat, tmp_path / "g.hdf5", "ggg", n_max=n_max)
	obj = _obj(cat, tmp_path / "x.hdf5")
	w = cat["weight"]
	geo = dict(L=L, r_bins=obj.r_bins, pi_max=PI_MAX, los=2)
	DDD = ref.triplets(cat["Position"], cat["Position"], w, n_max=n_max, vertex_weight=w, **geo)
	DD = ref.two_point(cat["Position"], cat["Position"], w, vertex_weight=w, **geo).real
	V = np.pi * np.diff(obj.r_bins ** 2) * 2 * PI_MAX
	nbar = w.sum() / L ** 3
	Q = w.sum() * nbar ** 2 * np.outer(V, V)
	g = "3pcf/ggg/d"
	np.testing.assert_allclose(out[g + "_DDD"], DDD, rtol=1e-10, atol=1e-12 * np.abs(DDD).max())
	np.testing.assert_allclose(out[g + "_DD"], DD, rtol=1e-12)
	np.testing.assert_allclose(out[g + "_DDR"], nbar * DD[:, None] * V[None, :], rtol=1e-12)
	np.testing.assert_allclose(out[g + "_DRD"], nbar * V[:, None] * DD[None, :], rtol=1e-12)
	np.testing.assert_allclose(out[g + "_RRR"], Q, rtol=1e-12)
	zeta = DDD - out[g + "_RDD"]
	zeta[n_max] -= out[g + "_DDR"] + out[g + "_DRD"] - 2 * Q
	np.testing.assert_allclose(out[g], zeta / Q, rtol=1e-9, atol=1e-10 * np.abs(zeta / Q).max())
	# the analytic RDD is real and even in n (K_n = K_-n)
	RDD = out[g + "_RDD"]
	assert np.all(RDD.imag == 0)
	np.testing.assert_array_equal(RDD, RDD[::-1])


# ---------------------------------------------------------------------------
# 3. Analytic random terms against explicit randoms
# ---------------------------------------------------------------------------

def test_gplus_random_terms_against_explicit_randoms(tmp_path):
	"""SRD (n = +1), SDR (n = -1), RRR (n = 0) from 30x random legs, rescaled to the data's density.
	The explicit sums scatter; the tolerance is a few times their measured spread."""
	rng = np.random.default_rng(SEED + 3)
	cat = _catalogue(rng, 1500)
	obj = _obj(cat, tmp_path / "x.hdf5")
	n_max = 2
	out = _measure(cat, tmp_path / "g.hdf5", "gg+", n_max=n_max, responsivity=False)
	g = "3pcf/gg_plus/d"
	ps, ws = cat["Position_shape_sample"], cat["weight_shape_sample"]
	e = (1 - cat["q"] ** 2) / (1 + cat["q"] ** 2)
	beta = np.arctan2(cat["Axis_Direction"][:, 1], cat["Axis_Direction"][:, 0])
	vf = ws * e * np.exp(2j * beta)
	geo = dict(L=L, r_bins=obj.r_bins, pi_max=PI_MAX, n_max=n_max, los=2, vertex_factor=vf, spin2=True)
	nbar = cat["weight"].sum() / L ** 3
	ests = []
	for k in range(3):
		nR = 30 * len(cat["Position"])
		ran = rng.uniform(0, L, (nR, 3))
		scale = nbar * L ** 3 / nR
		# RD: random first leg, data second leg = sum_i vf W^R_{n-1} W^D_{-n-1}; with one
		# catalogue of both (data first, randoms appended) the cross terms are pulled apart below
		ZRR = ref.multipoles_factorised(ps, ran, np.ones(nR), **geo) * scale ** 2
		both = np.vstack([cat["Position"], ran])
		wb = np.concatenate([cat["weight"], np.full(nR, scale)])
		Zall = ref.multipoles_factorised(ps, both, wb, **geo)
		ZDD = out[g + "_SDD"]
		cross = Zall - ZDD - ZRR                                    # SRD + SDR
		ests.append((cross, ZRR))
	cross = np.mean([c for c, _ in ests], axis=0)
	ZRR = np.mean([r for _, r in ests], axis=0)
	spread = np.std([c for c, _ in ests], axis=0).max()
	# n = +1 is SRD, n = -1 is SDR, the other modes vanish
	np.testing.assert_allclose(cross[n_max + 1], out[g + "_SRD"], atol=5 * spread)
	np.testing.assert_allclose(cross[n_max - 1], out[g + "_SDR"], atol=5 * spread)
	for t in (0, 1, 2 * n_max - 1, 2 * n_max):
		if t not in (n_max - 1, n_max + 1):
			assert np.abs(cross[t]).max() < 5 * spread
	# SRR vanishes in expectation and is tiny next to RRR
	assert np.abs(ZRR).max() < 0.02 * out[g + "_RRR"].max()
	assert np.abs(out[g + "_SRD"]).max() > 10 * spread            # the test has power


def test_ggg_rdd_against_explicit_random_vertices(tmp_path):
	"""The analytic RDD (pair histogram x tabulated kernel) against 40x explicit random vertices on
	clustered data; also far from the Poisson value it replaces."""
	rng = np.random.default_rng(SEED + 4)
	cat = _catalogue(rng, 2000, weights=False)
	obj = _obj(cat, tmp_path / "x.hdf5")
	n_max = 2
	out = _measure(cat, tmp_path / "g.hdf5", "ggg", n_max=n_max)
	RDD = out["3pcf/ggg/d_RDD"]
	nR = 40 * len(cat["Position"])
	ran = rng.uniform(0, L, (nR, 3))
	w = np.ones(len(cat["Position"]))
	explicit = ref.multipoles_factorised(ran, cat["Position"], w, L=L, r_bins=obj.r_bins, pi_max=PI_MAX,
										 n_max=n_max, los=2, vertex_factor=np.full(nR, w.sum() / nR))
	np.testing.assert_allclose(explicit[n_max].real, RDD[n_max].real, rtol=0.03)
	np.testing.assert_allclose(explicit[n_max + 1].real, RDD[n_max + 1].real, atol=0.03 * RDD[n_max].real.max())
	Q = out["3pcf/ggg/d_RRR"]
	poisson = Q * (len(w) - 1) / len(w)
	assert np.abs(RDD[n_max].real / poisson - 1).max() > 0.2       # clustering matters here


# ---------------------------------------------------------------------------
# 4. Null tests
# ---------------------------------------------------------------------------

def _zscores(stack):
	m = stack.mean(0)
	with np.errstate(invalid="ignore", divide="ignore"):          # exact zeros (Im of the n = 0 ggg)
		return (m.real / (stack.real.std(0, ddof=1) / np.sqrt(len(stack))),
				m.imag / (stack.imag.std(0, ddof=1) / np.sqrt(len(stack))))


def test_gplus_null_with_two_point_alignment(tmp_path):
	"""Shapes linearly aligned with their neighbours (a 2-point signal, no connected 3-point one):
	the raw SDD/RRR is detected, the connected Gamma is consistent with zero."""
	from scipy.spatial import cKDTree
	n_real, n_max, N = 10, 2, 4000
	G, raw = [], []
	for k in range(n_real):
		rng = np.random.default_rng(SEED + 100 + k)
		pos = rng.uniform(0, L, (N, 3))
		tree = cKDTree(pos, boxsize=L)
		pairs = tree.query_pairs(np.hypot(3, 3), output_type="ndarray")
		d = pos[pairs[:, 1]] - pos[pairs[:, 0]]
		d -= L * np.round(d / L)
		ok = (np.hypot(d[:, 0], d[:, 1]) < 3) & (np.abs(d[:, 2]) < 3)
		ph = np.exp(2j * np.arctan2(d[ok, 1], d[ok, 0]))
		lin = np.zeros(N, complex)
		np.add.at(lin, pairs[ok, 0], ph)
		np.add.at(lin, pairs[ok, 1], ph)
		eps = 0.2 * (rng.normal(size=N) + 1j * rng.normal(size=N)) / np.sqrt(2) + 0.03 * lin
		cat = _catalogue(rng, N, clustered=False, weights=False, eps=eps)
		cat["Position"] = cat["Position_shape_sample"] = pos
		out = _measure(cat, tmp_path / f"n{k}.hdf5", "gg+", n_max=n_max)
		G.append(out["3pcf/gg_plus/d"])
		raw.append(out["3pcf/gg_plus/d_SDD"] / out["3pcf/gg_plus/d_RRR"])
	zr, zi = _zscores(np.array(G))
	assert np.abs(zr).max() < 4.5 and np.abs(zi).max() < 4.5
	assert 0.5 < np.sqrt(np.mean(zr ** 2)) < 1.6
	rr, _ = _zscores(np.array(raw))
	assert np.abs(rr[n_max + 1]).max() > 8                         # the raw sum is biased


def test_ggg_null_poisson(tmp_path):
	"""Uniform random positions: zeta_n consistent with zero."""
	n_real, n_max = 10, 2
	Z = []
	for k in range(n_real):
		rng = np.random.default_rng(SEED + 200 + k)
		cat = _catalogue(rng, 3000, clustered=False, weights=False)
		Z.append(_measure(cat, tmp_path / f"p{k}.hdf5", "ggg", n_max=n_max)["3pcf/ggg/d"])
	zr, zi = _zscores(np.array(Z))
	zi = zi[np.isfinite(zi)]                                        # Im zeta_0 = 0 exactly
	assert np.abs(zr).max() < 4.5 and np.abs(zi).max() < 4.5
	assert 0.5 < np.sqrt(np.mean(zr ** 2)) < 1.6


# ---------------------------------------------------------------------------
# 5. Backends
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("same", [True, False])
def test_backends_agree(same, tmp_path):
	rng = np.random.default_rng(SEED + 5)
	cat = _catalogue(rng, 500, n_shape=None if same else 400)
	kw = dict(n_max=3, num_bins_theta=6)
	brute = _measure(cat, tmp_path / "b.hdf5", "both", backend="brute", **kw)
	tree = _measure(cat, tmp_path / "t.hdf5", "both", **kw)
	mp = _measure(cat, tmp_path / "m.hdf5", "both", num_nodes=2, chunk_size=90, **kw)
	assert set(brute) == set(tree) == set(mp)
	for k in brute:
		scale = np.abs(brute[k]).max() if brute[k].size else 1.0
		np.testing.assert_allclose(tree[k], brute[k], rtol=1e-10, atol=1e-12 * scale, err_msg=k)
		np.testing.assert_allclose(mp[k], brute[k], rtol=1e-10, atol=1e-12 * scale, err_msg=k)


def test_both_equals_separate_runs(tmp_path):
	rng = np.random.default_rng(SEED + 6)
	cat = _catalogue(rng, 500)
	both = _measure(cat, tmp_path / "b.hdf5", "both", n_max=2)
	sep = {**_measure(cat, tmp_path / "g.hdf5", "gg+", n_max=2), **_measure(cat, tmp_path / "z.hdf5", "ggg", n_max=2)}
	assert set(both) == set(sep)
	for k in both:
		np.testing.assert_allclose(both[k], sep[k], rtol=1e-12, atol=1e-14, err_msg=k)


def test_multiprocessing_restores_data(tmp_path):
	rng = np.random.default_rng(SEED + 7)
	cat = _catalogue(rng, 300)
	obj = _obj(cat, tmp_path / "m.hdf5", num_nodes=2)
	masks = {"Position": np.arange(300) % 3 != 0, "Position_shape_sample": np.arange(300) % 4 != 0}
	before = {k: np.copy(v) for k, v in obj.data.items()}
	obj.measure_3pcf("d", "both", n_max=1, temp_file_path=str(tmp_path), masks=masks, chunk_size=50)
	assert set(obj.data) == set(before)
	for k in before:
		np.testing.assert_array_equal(obj.data[k], before[k])
	assert not list(tmp_path.glob("3pcf_*temp_data*"))


# ---------------------------------------------------------------------------
# 6. theta bins, responsivity, masks, validation
# ---------------------------------------------------------------------------

def test_multipoles_to_theta():
	"""Bin averages of sum_n X_n e^{i n theta} against direct quadrature; a pure monopole is flat."""
	rng = np.random.default_rng(SEED + 8)
	ns = np.arange(-4, 5)
	X = rng.normal(size=(9, 2, 2)) + 1j * rng.normal(size=(9, 2, 2))
	centres, binned = ta.multipoles_to_theta(X, ns, 5)
	edges = np.linspace(0, 2 * np.pi, 6)
	for b in range(5):
		th = np.linspace(edges[b], edges[b + 1], 20001)
		f = np.einsum("nab,nt->abt", X, np.exp(1j * ns[:, None] * th[None, :]))
		np.testing.assert_allclose(binned[..., b], np.trapezoid(f, th, axis=-1) / (th[-1] - th[0]), rtol=1e-6)
	np.testing.assert_allclose(centres, 0.5 * (edges[1:] + edges[:-1]))
	mono = np.zeros_like(X)
	mono[4] = 2.5
	np.testing.assert_allclose(ta.multipoles_to_theta(mono, ns, 7)[1], 2.5)


def test_theta_output(tmp_path):
	rng = np.random.default_rng(SEED + 9)
	out = _measure(_catalogue(rng, 300), tmp_path / "t.hdf5", "both", n_max=4, num_bins_theta=8)
	for g in ("3pcf/gg_plus/d", "3pcf/ggg/d"):
		assert out[g + "_binned"].shape == (NR, NR, 8)
		np.testing.assert_allclose(out[g + "_binned"], ta.multipoles_to_theta(out[g], out[g + "_n"], 8)[1])
		np.testing.assert_allclose(out[g + "_theta"], np.pi / 8 * (2 * np.arange(8) + 1))


def test_kernel_table_normalisation_and_symmetry():
	"""int K_0^{ab}(s) d^2 s = A_a A_b, int K_{n>0} d^2s = 0, and K^{ab} = K^{ba}."""
	rb = np.geomspace(0.5, 8, 4)
	grid = ta.rdd_s_grid(rb)
	K = ta.rdd_kernel_table(rb, grid, 3)
	A = np.pi * np.diff(rb ** 2)
	integ = np.trapezoid(K * 2 * np.pi * grid, grid, axis=-1)
	np.testing.assert_allclose(integ[0], np.outer(A, A), rtol=5e-3)
	assert np.abs(integ[1:]).max() < 1e-4 * np.outer(A, A).max()
	np.testing.assert_array_equal(K, K.transpose(0, 2, 1, 3))


def test_responsivity(tmp_path):
	"""The gg+ sums are divided by 2R; responsivity=False leaves them as e; ggg is unaffected."""
	rng = np.random.default_rng(SEED + 10)
	cat = _catalogue(rng, 400)
	on = _measure(cat, tmp_path / "a.hdf5", "both", n_max=2)
	off = _measure(cat, tmp_path / "b.hdf5", "both", n_max=2, responsivity=False)
	e = (1 - cat["q"] ** 2) / (1 + cat["q"] ** 2)
	ws = cat["weight_shape_sample"]
	R = np.sum(ws * (1 - e ** 2 / 2)) / np.sum(ws)
	for s in ("", "_SDD", "_SRD", "_SDR", "_SD"):
		np.testing.assert_allclose(on["3pcf/gg_plus/d" + s] * 2 * R, off["3pcf/gg_plus/d" + s], rtol=1e-12)
	for k in on:
		if k.startswith("3pcf/ggg"):
			np.testing.assert_array_equal(on[k], off[k])


def test_masks_equal_cut_catalogue(tmp_path):
	rng = np.random.default_rng(SEED + 11)
	cat = _catalogue(rng, 400, n_shape=300)
	mp = np.arange(400) % 3 != 0
	ms = np.arange(300) % 4 != 0
	cut = {k: v for k, v in cat.items()}
	for k in ("Position", "weight"):
		cut[k] = cat[k][mp]
	for k in ("Position_shape_sample", "weight_shape_sample", "Axis_Direction", "q"):
		cut[k] = cat[k][ms]
	p = tmp_path / "m.hdf5"
	_obj(cat, p).measure_3pcf("d", "both", n_max=2, temp_file_path=False,
							  masks={"Position": mp, "weight": mp, "Position_shape_sample": ms,
									 "weight_shape_sample": ms, "Axis_Direction": ms, "q": ms})
	masked = _read(p)
	whole = _measure(cut, tmp_path / "c.hdf5", "both", backend="brute", n_max=2)
	for k in whole:
		np.testing.assert_allclose(masked[k], whole[k], rtol=1e-12, atol=1e-14, err_msg=k)


@pytest.mark.parametrize("kwargs, err, match", [
	(dict(corr_type="g+"), ValueError, "corr_type"),
	(dict(n_max=-1), ValueError, "n_max"),
	(dict(n_max=2.0), ValueError, "n_max"),
	(dict(num_bins_theta=0), ValueError, "num_bins_theta"),
	(dict(num_jk=4), ValueError, "x\\^3"),
	(dict(n_cov=-1), ValueError, "n_cov"),
	(dict(responsivity="yes"), TypeError, "responsivity"),
])
def test_invalid_options(kwargs, err, match, tmp_path):
	rng = np.random.default_rng(1)
	obj = _obj(_catalogue(rng, 50), tmp_path / "v.hdf5")
	kw = dict(corr_type="gg+", temp_file_path=False)
	kw.update(kwargs)
	with pytest.raises(err, match=match):
		obj.measure_3pcf("d", **kw)


def test_ggg_needs_quarter_box(tmp_path):
	rng = np.random.default_rng(1)
	cat = _catalogue(rng, 50)
	obj = MeasureIABox(cat, str(tmp_path / "q.hdf5"), boxsize=L, separation_limits=[0.5, 20.0], num_bins_r=3,
					   num_bins_pi=4, pi_max=6.0)
	obj.measure_3pcf("d", "gg+", n_max=1, temp_file_path=False)    # gg+: half the box is enough
	with pytest.raises(ValueError, match="quarter"):
		obj.measure_3pcf("d", "ggg", n_max=1, temp_file_path=False)


def test_catalogue_with_3d_axes(tmp_path):
	"""A catalogue built with 3D axes (as for measure_xi_3d) has no line of sight: ggg asks for one,
	gg+ refuses the 3D axes."""
	rng = np.random.default_rng(1)
	cat = {"Position": rng.uniform(0, L, (50, 3)), "Position_shape_sample": rng.uniform(0, L, (50, 3)),
		   "Axis_Direction": rng.normal(size=(50, 3))}
	with pytest.raises(ValueError, match="line of sight"):
		_obj(cat, tmp_path / "l.hdf5").measure_3pcf("d", "ggg", temp_file_path=False)
	with pytest.raises(ValueError, match="projected"):
		_obj(cat, tmp_path / "l.hdf5").measure_3pcf("d", "gg+", temp_file_path=False)
	cat["LOS"] = 2
	_obj(cat, tmp_path / "l.hdf5").measure_3pcf("d", "ggg", n_max=1, temp_file_path=False)


# ---------------------------------------------------------------------------
# 7. Jackknife (M3a): union deletion, no edge correction
# ---------------------------------------------------------------------------

def _labels(pos, n_side):
	cell = np.floor(pos / (L / n_side)).astype(int) % n_side
	return (cell[:, 0] * n_side + cell[:, 1]) * n_side + cell[:, 2]


def _cut(cat, keep_pos, keep_shape):
	out = dict(cat)
	for k in ("Position", "weight"):
		out[k] = cat[k][keep_pos]
	for k in ("Position_shape_sample", "weight_shape_sample", "Axis_Direction", "q"):
		out[k] = cat[k][keep_shape]
	return out


@pytest.mark.parametrize("same", [True, False])
def test_jackknife_realisation_equals_deleted_catalogue(same, tmp_path):
	"""Realisation k: the raw sums of the catalogue without sub-box k (all members), its responsivity and
	weight sums, and the analytic terms of the volume V (1 - 1/N): no edge correction."""
	rng = np.random.default_rng(SEED + 20)
	cat = _catalogue(rng, 500, n_shape=None if same else 400)
	n_side, N = 2, 8
	out = _measure(cat, tmp_path / "j.hdf5", "both", n_max=2, num_jk=N, n_cov=1)
	jp, js = _labels(cat["Position"], n_side), _labels(cat["Position_shape_sample"], n_side)
	V_k = L ** 3 * (N - 1) / N
	for k in (0, 5):
		cut = _cut(cat, jp != k, js != k)
		ref_k = _measure(cut, tmp_path / f"c{k}.hdf5", "both", n_max=2)
		nbar_ratio = (L ** 3) / V_k                                  # nbar_k / nbar_cut, same weight sum
		got = {s: out[f"3pcf/gg_plus/d_jk{N}/d_{k}{s}"] for s in ("", "_SDD", "_SD", "_SRD", "_SDR", "_RRR")}
		g = "3pcf/gg_plus/d"
		for s in ("_SDD", "_SD"):
			np.testing.assert_allclose(got[s], ref_k[g + s], rtol=1e-9, atol=1e-11 * np.abs(ref_k[g + s]).max())
		np.testing.assert_allclose(got["_SRD"], ref_k[g + "_SRD"] * nbar_ratio, rtol=1e-9, atol=1e-14)
		np.testing.assert_allclose(got["_SDR"], ref_k[g + "_SDR"] * nbar_ratio, rtol=1e-9, atol=1e-14)
		np.testing.assert_allclose(got["_RRR"], ref_k[g + "_RRR"] * nbar_ratio ** 2, rtol=1e-12)
		G = ta.estimator_gplus(got["_SDD"], got["_SRD"], got["_SDR"], got["_RRR"], np.arange(-2, 3))
		np.testing.assert_allclose(got[""], G, rtol=1e-12, atol=1e-14)
		z = "3pcf/ggg/d"
		gz = {s: out[f"3pcf/ggg/d_jk{N}/d_{k}{s}"] for s in ("", "_DDD", "_DD", "_RDD", "_DDR", "_DRD", "_RRR")}
		for s in ("_DDD", "_DD"):
			np.testing.assert_allclose(gz[s], ref_k[z + s], rtol=1e-9, atol=1e-11 * np.abs(ref_k[z + s]).max())
		np.testing.assert_allclose(gz["_RDD"], ref_k[z + "_RDD"] * nbar_ratio, rtol=1e-9,
								   atol=1e-11 * np.abs(ref_k[z + "_RDD"]).max())
		np.testing.assert_allclose(gz["_RRR"], ref_k[z + "_RRR"] * nbar_ratio ** 2, rtol=1e-12)
		zeta = ta.estimator_ggg(gz["_DDD"], gz["_RDD"], gz["_DDR"], gz["_DRD"], gz["_RRR"], np.arange(-2, 3))
		np.testing.assert_allclose(gz[""], zeta, rtol=1e-12, atol=1e-14)


def test_jackknife_combination(tmp_path):
	"""Mean, std (real and imaginary separately, (N-1)/N) and the covariance of the |n| <= n_cov modes."""
	rng = np.random.default_rng(SEED + 21)
	N, n_max, n_cov = 8, 3, 1
	out = _measure(_catalogue(rng, 500), tmp_path / "j.hdf5", "both", n_max=n_max, num_jk=N, n_cov=n_cov,
				   num_bins_theta=5)
	for group in ("3pcf/gg_plus", "3pcf/ggg"):
		g = f"{group}/d"
		X = np.array([out[f"{group}/d_jk{N}/d_{k}"] for k in range(N)])
		mean = X.mean(0)
		np.testing.assert_allclose(out[f"{g}_mean_{N}"], mean, rtol=1e-12, atol=1e-15)
		std = out[f"{g}_jackknife_{N}"]
		np.testing.assert_allclose(std.real, np.sqrt((N - 1) / N * ((X.real - mean.real) ** 2).sum(0)), rtol=1e-12)
		np.testing.assert_allclose(std.imag, np.sqrt((N - 1) / N * ((X.imag - mean.imag) ** 2).sum(0)), rtol=1e-12)
		cov = out[f"{g}_jackknife_cov_{N}"]
		modes = out[f"{g}_jackknife_cov_n_{N}"]
		np.testing.assert_array_equal(modes, np.arange(-n_cov, n_cov + 1))
		m = (2 * n_cov + 1) * NR * NR
		assert cov.shape == (2 * m, 2 * m)
		sel = slice(n_max - n_cov, n_max + n_cov + 1)
		np.testing.assert_allclose(np.sqrt(np.diag(cov)[:m]), std[sel].real.ravel(), rtol=1e-10, atol=1e-15)
		np.testing.assert_allclose(np.sqrt(np.diag(cov)[m:]), std[sel].imag.ravel(), rtol=1e-10, atol=1e-15)
		np.testing.assert_allclose(cov, cov.T)
		B = np.array([out[f"{group}/d_jk{N}/d_{k}_binned"] for k in range(N)])
		np.testing.assert_allclose(out[f"{g}_binned_mean_{N}"], B.mean(0), rtol=1e-12, atol=1e-15)
		assert out[f"{g}_binned_jackknife_{N}"].shape == (NR, NR, 5)


def test_jackknife_full_sample_unchanged_and_no_cov(tmp_path):
	"""The full-sample datasets with a jackknife equal those without; n_cov=None writes no covariance."""
	rng = np.random.default_rng(SEED + 22)
	cat = _catalogue(rng, 400)
	plain = _measure(cat, tmp_path / "p.hdf5", "both", n_max=2)
	jk = _measure(cat, tmp_path / "j.hdf5", "both", n_max=2, num_jk=8, n_cov=None)
	for k in plain:
		np.testing.assert_allclose(jk[k], plain[k], rtol=1e-11, atol=1e-13 * max(np.abs(plain[k]).max(), 1e-300),
								   err_msg=k)
	assert not any("_cov" in k for k in jk)
	assert sum(k.startswith("3pcf/gg_plus/d_jk8/d_") and k.endswith("_SDD") for k in jk) == 8


@pytest.mark.parametrize("same", [True, False])
def test_jackknife_backends_agree(same, tmp_path):
	rng = np.random.default_rng(SEED + 23)
	cat = _catalogue(rng, 500, n_shape=None if same else 400)
	kw = dict(n_max=2, num_jk=8, n_cov=1)
	brute = _measure(cat, tmp_path / "b.hdf5", "both", backend="brute", **kw)
	tree = _measure(cat, tmp_path / "t.hdf5", "both", **kw)
	mp = _measure(cat, tmp_path / "m.hdf5", "both", num_nodes=2, chunk_size=90, **kw)
	assert set(brute) == set(tree) == set(mp)
	for k in brute:
		scale = np.abs(brute[k]).max() if brute[k].size else 1.0
		np.testing.assert_allclose(tree[k], brute[k], rtol=1e-9, atol=1e-11 * scale, err_msg=k)
		np.testing.assert_allclose(mp[k], brute[k], rtol=1e-9, atol=1e-11 * scale, err_msg=k)


def test_jackknife_responsivity_per_realisation(tmp_path):
	"""Each realisation divides by 2 R_k of its retained shapes, as the 2-point jackknife does."""
	rng = np.random.default_rng(SEED + 24)
	cat = _catalogue(rng, 400)
	on = _measure(cat, tmp_path / "a.hdf5", "gg+", n_max=1, num_jk=8)
	off = _measure(cat, tmp_path / "b.hdf5", "gg+", n_max=1, num_jk=8, responsivity=False)
	e = (1 - cat["q"] ** 2) / (1 + cat["q"] ** 2)
	ws = cat["weight_shape_sample"]
	js = _labels(cat["Position_shape_sample"], 2)
	for k in range(8):
		keep = js != k
		R_k = np.sum(ws[keep] * (1 - e[keep] ** 2 / 2)) / np.sum(ws[keep])
		np.testing.assert_allclose(on[f"3pcf/gg_plus/d_jk8/d_{k}_SDD"] * 2 * R_k,
								   off[f"3pcf/gg_plus/d_jk8/d_{k}_SDD"], rtol=1e-12)
