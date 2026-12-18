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


def _theta_histogram(pos_v, pos_l, w_l, w_v, r_bins, n_bins, axis=None, e=None):
	"""Exact triplet sums per (r1, r2, theta bin) on [0, 2 pi): the brute-force reference's values
	(``triplet_reference``), binned in theta instead of projected on modes."""
	H = np.zeros((len(r_bins) - 1, len(r_bins) - 1, n_bins), dtype=complex)
	for i in range(len(pos_v)):
		idx, rb, phi = ref._legs_of(pos_v[i], pos_l, L=L, r_bins=r_bins, pi_max=PI_MAX, los=2, not_los=[0, 1])
		for a in range(len(idx)):
			for b in range(len(idx)):
				if a == b:
					continue
				val = w_v[i] * w_l[idx[a]] * w_l[idx[b]]
				if axis is not None:
					zeta, beta = 0.5 * (phi[a] + phi[b]), np.arctan2(axis[i, 1], axis[i, 0])
					val = val * e[i] * np.exp(-2j * (zeta - beta))
				k = int(np.floor(np.mod(phi[b] - phi[a], 2 * np.pi) / (2 * np.pi / n_bins))) % n_bins
				H[rb[a], rb[b], k] += val
	return H


def test_theta_bins_converge_to_binned_triplets():
	"""The theta output (bin average of the truncated sum_n X_n e^{i n theta}) tends, as n_max
	grows, to (2 pi / bin width) x the exact triplet sum in the bin: same theta convention, bin
	edges and normalisation. Checked on the raw DDD and SDD (the conversion is linear; for the
	statistic, RRR(theta) = RRR_0 / 2 pi turns the same factor into the binned estimator)."""
	from measureia.pair_kernel import SampleSet
	from measureia.triplet_kernel import accumulate_triplets
	rng = np.random.default_rng(SEED + 31)
	pos = _clustered(250, rng)
	w = rng.uniform(0.5, 1.5, len(pos))
	eps = 0.3 * np.exp(1j * rng.uniform(0, 2 * np.pi, len(pos)))
	beta = 0.5 * np.angle(eps)
	axis, e = np.column_stack([np.cos(beta), np.sin(beta)]), np.abs(eps)
	rb = np.geomspace(0.5, 5.0, 3)
	nth = 6
	H_ggg = _theta_histogram(pos, pos, w, w, rb, nth)
	H_gp = _theta_histogram(pos, pos, w, w, rb, nth, axis=axis, e=e)
	ss = SampleSet(pos=pos, pos_shape=pos, weight=w, weight_shape=w, axis_direction=axis, e=e, LOS_ind=2,
				   not_LOS=np.array([0, 1]))
	err, err_mirror, err_shift = {}, {}, {}
	for n_max in (10, 640):
		g = accumulate_triplets(ss, r_bins=rb, pi_max=PI_MAX, n_max=n_max, boxsize=L, stats="both")
		ns = np.arange(-n_max, n_max + 1)
		for name, X, H in (("ggg", g.DDD, H_ggg), ("gg+", g.SDD, H_gp)):
			out = ta.multipoles_to_theta(X, ns, nth)[1]
			ref_ = nth * H                                    # 2 pi / bin width
			err[name, n_max] = np.abs(out - ref_).max() / np.abs(ref_).max()
			err_mirror[name, n_max] = np.abs(out[..., ::-1] - ref_).max() / np.abs(ref_).max()
			err_shift[name, n_max] = np.abs(np.roll(out, 1, -1) - ref_).max() / np.abs(ref_).max()
	for name in ("ggg", "gg+"):
		# slow (Gibbs-like) convergence for point masses near bin edges: ggg 6e-3 -> 1e-3, gg+ 6e-2 -> 2e-2
		assert err[name, 640] < 0.03 and err[name, 640] < err[name, 10]
		assert err_shift[name, 640] > 0.3                  # bins offset by one: clearly wrong
	# theta -> -theta: clearly wrong for gg+; DDD is nearly symmetric (DDD(r1, r2, theta) = DDD(r2, r1, -theta))
	assert err_mirror["gg+", 640] > 0.3


def test_theta_output(tmp_path):
	rng = np.random.default_rng(SEED + 9)
	out = _measure(_catalogue(rng, 300), tmp_path / "t.hdf5", "both", n_max=4, num_bins_theta=8)
	for g in ("3pcf/gg_plus/d", "3pcf/ggg/d"):
		assert out[g + "_binned"].shape == (NR, NR, 8)
		np.testing.assert_allclose(out[g + "_binned"], ta.multipoles_to_theta(out[g], out[g + "_n"], 8)[1])
		np.testing.assert_allclose(out[g + "_theta"], np.pi / 8 * (2 * np.arange(8) + 1))


def test_kernel_table_normalisation_and_symmetry():
	"""int K_0^{ab}(s) d^2 s = A_a A_b, int K_{n>0} d^2s = 0, and K^{ab} = K^{ba}: to the
	quadrature's accuracy for the raw table, and exactly in the histogram's own weights for the
	normalised one (the default)."""
	rb = np.geomspace(0.5, 8, 4)
	grid = ta.rdd_s_grid(rb)
	A = np.pi * np.diff(rb ** 2)
	AA = np.outer(A, A)
	raw = ta.rdd_kernel_table(rb, grid, 3, normalise=False)
	integ = np.trapezoid(raw * 2 * np.pi * grid, grid, axis=-1)
	np.testing.assert_allclose(integ[0], AA, rtol=5e-3)
	assert np.abs(integ[1:]).max() < 1e-4 * AA.max()
	K = ta.rdd_kernel_table(rb, grid, 3)
	h = ta.rdd_histogram_weights(grid)
	np.testing.assert_allclose(np.einsum("nabs,s->nab", K, h)[0], AA, rtol=1e-12)
	assert np.abs(np.einsum("nabs,s->nab", K, h)[1:]).max() < 1e-12 * AA.max()
	assert np.abs(K - raw).max() < 1e-2 * np.abs(raw).max()          # a small correction
	np.testing.assert_array_equal(K, K.transpose(0, 2, 1, 3))
	assert ta.rdd_kernel_table(rb, grid, 3) is K                     # cached, separately from the raw table


def test_histogram_weights_are_the_uniform_histogram():
	"""sum_i h_i f(s_i) integrates the linear interpolant of f over d^2 s: exact for f = 1 and f = s."""
	g = ta.rdd_s_grid(np.geomspace(0.3, 6.0, 5))
	h = ta.rdd_histogram_weights(g)
	np.testing.assert_allclose(h.sum(), np.pi * g[-1] ** 2, rtol=1e-13)
	np.testing.assert_allclose(h @ g, 2 * np.pi * g[-1] ** 3 / 3, rtol=1e-13)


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


# ---------------------------------------------------------------------------
# 8. RDD s grid and kernel table (M3b)
# ---------------------------------------------------------------------------

def test_s_grid_holds_every_kink():
	rb = np.geomspace(0.1, 20.0, 11)
	grid = ta.rdd_s_grid(rb)
	e = np.concatenate([rb, [0.0]])
	kinks = np.abs(np.concatenate([e[:, None] + e[None, :], e[:, None] - e[None, :]]).ravel())
	kinks = np.unique(kinks[kinks <= 2 * rb[-1]])
	dist = np.abs(grid[None, :] - kinks[:, None]).min(1)
	assert dist.max() < 1e-9 * 2 * rb[-1]
	assert grid[0] == 0 and grid[-1] == 2 * rb[-1] and np.all(np.diff(grid) > 0)


def test_parallel_kernel_table_equals_serial():
	rb = np.geomspace(0.5, 8.0, 4)
	grid = ta.rdd_s_grid(rb)
	serial = ta._rdd_kernel_table(rb, grid, 3)
	parallel = ta._rdd_kernel_table(rb, grid, 3, num_nodes=2)
	np.testing.assert_array_equal(serial, parallel)


def test_rdd_grid_converged_for_thin_and_wide_bins():
	"""A thin bin next to a wide one (the case a plain log grid misses): the default grid agrees with a
	4x finer one to ~1e-4 of the entry's RDD_0, every mode; with the normalised table (the default)
	the change in zeta = RDD / Q is several times smaller again."""
	from measureia.pair_kernel import SampleSet
	from measureia.triplet_kernel import accumulate_triplets
	rng = np.random.default_rng(SEED + 30)
	pos = _clustered(3000, rng)
	ss = SampleSet(pos=pos, pos_shape=pos, weight=np.ones(len(pos)), weight_shape=np.ones(len(pos)),
				   axis_direction=None, e=None, LOS_ind=2, not_LOS=np.array([0, 1]))
	rb = np.array([0.1, 0.15, 1.0, 10.0, 14.0])
	n_max = 4

	def rdd(grid, normalise):
		H = accumulate_triplets(ss, r_bins=rb, pi_max=PI_MAX, n_max=0, boxsize=L, stats="ggg", rdd_s_grid=grid).RDD_H
		return ta.rdd_from_histogram(H, ta._rdd_kernel_table(rb, grid, n_max, normalise=normalise), len(pos) / L ** 3)

	fine_grid = ta.rdd_s_grid(rb, rel_step=ta.RDD_S_REL_STEP / 4, n_sub=4 * ta.RDD_S_KINK_STEPS)
	err = {}
	for norm in (False, True):
		default, fine = rdd(ta.rdd_s_grid(rb), norm), rdd(fine_grid, norm)
		den = np.abs(fine[n_max].real)
		ok = den > 0
		assert np.max(np.abs(default - fine)[:, ok] / den[ok]) < 5e-4
		err[norm] = np.max(np.abs(default - fine)[:, ok] / den[ok])
	assert err[True] < 0.3 * err[False]


@pytest.mark.parametrize("normalise", [True, False])
@pytest.mark.parametrize("num_nodes", [1, 2])
def test_streamed_rdd_equals_table(normalise, num_nodes):
	"""Above RDD_TABLE_MAX_MB the kernel is streamed pair by pair instead of tabulated: the same RDD,
	normalisation included, for one histogram and for several at once (full sample + realisations)."""
	rng = np.random.default_rng(SEED + 31)
	rb = np.array([0.1, 0.15, 1.0, 10.0, 14.0])                     # thin next to wide: many kinks
	grid = ta.rdd_s_grid(rb)
	H = rng.uniform(0, 1, (5, len(grid))) * grid ** 2                # five arbitrary histograms
	nbar = rng.uniform(0.5, 1.5, 5)
	kw = dict(normalise=normalise, num_nodes=num_nodes)
	table = ta.rdd_terms(H, rb, grid, 4, nbar, max_table_mb=np.inf, **kw)
	streamed = ta.rdd_terms(H, rb, grid, 4, nbar, max_table_mb=0.0, **kw)
	assert table.shape == streamed.shape == (5, 9, 4, 4)
	np.testing.assert_allclose(streamed, table, rtol=0, atol=1e-12 * np.abs(table).max())
	one = ta.rdd_terms(H[2], rb, grid, 4, nbar[2], max_table_mb=0.0, **kw)
	np.testing.assert_allclose(one, streamed[2], rtol=0, atol=1e-12 * np.abs(table).max())
	# the table path is the previous rdd_from_histogram, unchanged
	np.testing.assert_array_equal(table[2], ta.rdd_from_histogram(
		H[2], ta.rdd_kernel_table(rb, grid, 4, normalise=normalise), nbar[2]))


def test_kernel_cache_is_bounded(monkeypatch):
	"""The in-memory tables together stay within RDD_TABLE_MAX_MB: the oldest are dropped first."""
	rb = np.geomspace(0.5, 8.0, 4)
	grid = ta.rdd_s_grid(rb)
	monkeypatch.setattr(ta, "_KERNEL_CACHE", {})
	monkeypatch.setattr(ta, "RDD_TABLE_MAX_MB", 2.5 * ta.rdd_table_mb(rb, grid, 3))
	first = ta.rdd_kernel_table(rb, grid, 3)
	ta.rdd_kernel_table(rb, grid, 3, normalise=False)
	assert len(ta._KERNEL_CACHE) == 2
	ta.rdd_kernel_table(rb, grid, 3, n_rho=30)                       # a third would exceed the limit
	assert len(ta._KERNEL_CACHE) == 2
	assert not any(v is first for v in ta._KERNEL_CACHE.values())
	assert sum(v.nbytes for v in ta._KERNEL_CACHE.values()) <= ta.RDD_TABLE_MAX_MB * 1e6


@pytest.mark.parametrize("num_nodes", [1, 2])
def test_measure_3pcf_streamed_kernel_equals_table(num_nodes, tmp_path, monkeypatch):
	"""measure_3pcf with the kernel streamed (as for many bins or a large n_max) writes the same ggg,
	full sample and every jackknife realisation, as with the tabulated kernel; also on the
	multiprocessing backend, where the streamed kernel runs on the measurement's pool."""
	rng = np.random.default_rng(SEED + 32)
	cat = _catalogue(rng, 400)
	table = _measure(cat, tmp_path / "t.hdf5", "ggg", n_max=2, num_jk=8)
	monkeypatch.setattr(ta, "RDD_TABLE_MAX_MB", 0.0)
	monkeypatch.setattr(ta, "_KERNEL_CACHE", {})
	streamed = _measure(cat, tmp_path / "s.hdf5", "ggg", n_max=2, num_jk=8, num_nodes=num_nodes)
	assert ta._KERNEL_CACHE == {}                                    # nothing tabulated
	assert table.keys() == streamed.keys()
	for k in table:
		scale = max(np.abs(table[k]).max(), 1e-300)
		np.testing.assert_allclose(streamed[k], table[k], rtol=0, atol=1e-11 * scale, err_msg=k)


# ---------------------------------------------------------------------------
# 9. Planted triangles: a known answer end to end (M4; validation/run_3pcf_toys.py at full size)
# ---------------------------------------------------------------------------

def _planted(rng, n_bg, n_t, r1, r2, theta0, e0, delta):
	"""Uniform background (random shapes) plus n_t planted triangles: vertex v (a shape at angle delta
	from the bisector of its two legs), legs a, b at r1, r2 with phi_b - phi_a = theta0."""
	bg = rng.uniform(0, L, (n_bg, 3))
	v = rng.uniform(0, L, (n_t, 3))
	al = rng.uniform(0, 2 * np.pi, n_t)
	dz = rng.uniform(-PI_MAX / 4, PI_MAX / 4, (n_t, 2))
	a = (v + np.column_stack([r1 * np.cos(al), r1 * np.sin(al), dz[:, 0]])) % L
	b = (v + np.column_stack([r2 * np.cos(al + theta0), r2 * np.sin(al + theta0), dz[:, 1]])) % L
	e = np.concatenate([rng.uniform(0.05, 0.6, n_bg), np.full(n_t, e0)])
	beta = np.concatenate([rng.uniform(0, np.pi, n_bg), al + theta0 / 2 + delta])
	cat = {"Position": np.vstack([bg, v, a, b]), "Position_shape_sample": np.vstack([bg, v]),
		   "Axis_Direction": np.column_stack([np.cos(beta), np.sin(beta)]), "q": np.sqrt((1 - e) / (1 + e)), "LOS": 2}
	return cat, (v, a, b), e


def test_planted_triangles_known_answer(tmp_path):
	"""Planted triangles give a known connected signal, computed here from the geometry and the stated
	convention alone. Everything else is uncorrelated with the triangles. In expectation:
	- ggg: Z_n / Q, the triplets inside each triangle (every vertex, ordered legs);
	- gg+: N_t e0 e^{2i delta} e^{-i n theta0} at (r1, r2), and e^{+i n theta0} at (r2, r1),
	  divided by 2R RRR_0 (e_+ - i e_x = e e^{2i(beta - zeta)}, radial positive).

	This checks end to end the sign of theta, the e_+ - i e_x convention, 2R, Q, RRR_0, the
	connected subtraction (DDR, DRD, RDD) and the random legs (SRD, SDR). The fitted amplitude must
	be 1 within noise, and wrong conventions must be far from 1."""
	rng = np.random.default_rng(SEED + 41)
	rb = np.geomspace(SEP[0], SEP[1], NR + 1)
	i1, i2 = 1, 2
	c = np.sqrt(rb[:-1] * rb[1:])
	theta0, e0, delta, n_max = 2.2, 0.4, 0.3, 4
	cat, (v, a, b), e = _planted(rng, 1000, 1000, c[i1], c[i2], theta0, e0, delta)
	out = _measure(cat, tmp_path / "p.hdf5", "both", n_max=n_max)
	ns = np.arange(-n_max, n_max + 1)
	W_D, W_S = len(cat["Position"]), len(cat["Position_shape_sample"])
	nbar = W_D / L ** 3
	V = np.pi * np.diff(rb ** 2) * 2 * PI_MAX
	twoR = 2 * np.mean(1 - e ** 2 / 2)
	# ggg: brute force over the three points of each triangle
	Z = np.zeros((len(ns), NR, NR), dtype=complex)
	P = (v, a, b)
	for iv in range(3):
		j, k = [x for x in range(3) if x != iv]
		legs = []
		for jj in (j, k):
			s = P[jj] - P[iv]
			s -= L * np.round(s / L)
			rp = np.hypot(s[:, 0], s[:, 1])
			ok = (rp >= rb[0]) & (rp < rb[-1]) & (np.abs(s[:, 2]) < PI_MAX)
			legs.append((np.clip(np.searchsorted(rb, rp, side="right") - 1, 0, NR - 1), np.arctan2(s[:, 1], s[:, 0]), ok))
		for (bj, pj, oj), (bk, pk, ok_) in ((legs[0], legs[1]), (legs[1], legs[0])):
			m = oj & ok_
			for t in np.flatnonzero(m):
				Z[:, bj[t], bk[t]] += np.exp(-1j * ns * (pk[t] - pj[t]))
	E_ggg = Z / (W_D * nbar ** 2 * np.outer(V, V))[None]
	S = np.zeros((len(ns), NR, NR), dtype=complex)
	amp = len(v) * e0 * np.exp(2j * delta)
	S[:, i1, i2] += amp * np.exp(-1j * ns * theta0)
	S[:, i2, i1] += amp * np.exp(+1j * ns * theta0)
	E_gp = S / (twoR * W_S * nbar ** 2 * np.outer(V, V))[None]

	def amplitude(E, X):
		m = np.abs(E) > 0
		return np.vdot(E[m], X[m]) / np.vdot(E[m], E[m])

	A_ggg = amplitude(E_ggg, out["3pcf/ggg/d"])
	A_gp = amplitude(E_gp, out["3pcf/gg_plus/d"])
	# Over 40 seeds |A - 1| reached 0.30 (ggg) and 0.17 (gg+): the triangles are dense in this small
	# box, so their mutual triplets dominate the noise. Wrong conventions sit at least 0.54 and 0.38
	# away. The full-size run (validation/run_3pcf_toys.py) pins A to about 1%.
	assert abs(A_ggg - 1) < 0.25, A_ggg
	assert abs(A_gp - 1) < 0.2, A_gp
	# wrong conventions are rejected
	assert abs(amplitude(np.conj(E_ggg), out["3pcf/ggg/d"]) - 1) > 0.5          # theta reversed
	for wrong in (np.conj(E_gp), E_gp[::-1], E_gp * twoR):                     # conjugate, theta reversed, no 2R
		assert abs(amplitude(wrong, out["3pcf/gg_plus/d"]) - 1) > 0.3
	S_x = S * np.exp(-4j * delta)                                              # e_+ + i e_x
	assert abs(amplitude(S_x / (twoR * W_S * nbar ** 2 * np.outer(V, V))[None], out["3pcf/gg_plus/d"]) - 1) > 0.3
