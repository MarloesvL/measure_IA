"""M3b: validation of the analytic random terms of the projected 3PCF at realistic densities.

plans/3PCF_PLAN.md §7a. Every analytic random term of ``measure_3pcf`` is compared with the same
term computed from explicit random catalogues, using an independent engine
(``threept_randoms_lib.explicit_multipoles``), at realistic box sizes and densities.

Stages (``python validation/run_3pcf_randoms.py <stage> [--quick]``), results in
``validation/3pcf_randoms/``:

  kernel     RDD kernel table: normalisation identities and convergence (quadrature nodes, s grid)
  legs       random-*leg* terms (SRD, SDR, SRR; DRD, DDR, DRR; RDR, RRD, RRR) on a random subsample
             of vertices, against their analytic expectation given those vertices
  rdd        the random-*vertex* term RDD against 10x / 40x / 160x explicit random vertices
  rddgrid    the rdd stage's mean residual for the raw and the normalised kernel table and a 4x finer
             s grid (the interpolation error that the largest random catalogues resolve)
  estimator  Gamma_n and zeta_n with analytic terms against the D~ = D - R estimator with
             explicit randoms
  nulls      gg+ (linear alignment, Poisson positions) and ggg (Gaussian Cox process): many
             realisations through measure_3pcf, z-scores against a Gaussian (t) control
  jackknife  per-realisation analytic terms (no edge correction) against explicit randoms per
             realisation, N_jk = 8, 27, 64: the bias the missing edge correction leaves
  limits     r_max = L/4 and pi_max = L/4 for ggg; very small bins
  timing     analytic RDD against the triplet pass and an explicit random-vertex pass

z-scores: for each entry, the residual (explicit - analytic) over the scatter between independent
random catalogues, real and imaginary parts separately; with n_cat catalogues the mean residual's z
follows a t distribution with n_cat - 1 degrees of freedom, and the summary quotes the same
statistics for draws from that distribution (the control).
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from threept_randoms_lib import explicit_multipoles, gaussian_cox_box  # noqa: E402

from measureia import MeasureIABox  # noqa: E402
from measureia import threept_analytic as ta  # noqa: E402
from measureia.mocks import radial_alignment_box_mock  # noqa: E402
from measureia.pair_kernel import SampleSet  # noqa: E402
from measureia.triplet_kernel import accumulate_triplets  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "3pcf_randoms")
WORKERS = max(1, (os.cpu_count() or 2) - 2)


# ------------------------------------------------------------------ configurations and data

def binning(name, L):
	if name == "B10":                         # 10 log bins, 0.1 - 20
		return np.geomspace(0.1, 20.0, 11)
	if name == "BL4":                         # 8 log bins up to L/4
		return np.geomspace(1.0, L / 4, 9)
	if name == "Bsmall":                      # very small bins with few pairs
		return np.geomspace(0.01, 1.0, 6)
	raise ValueError(name)


def make_data(L, nbar, seed, shapes="subset", weights="uniform"):
	"""Clustered radial-alignment mock (8 satellites per central, sigma_sat = 1 cMpc/h: strong
	small-scale clustering) at total density ~nbar. shapes: 'subset' (satellites, the mock's own),
	'same' (every galaxy, centrals randomly oriented) or 'disjoint' (satellites split in two halves:
	one carries shapes, the other is in the position sample with the centrals)."""
	n_c = max(1, int(round(nbar * L ** 3 / 9)))
	m = radial_alignment_box_mock(n_centrals=n_c, n_sat=8, boxsize=L, sigma_sat=1.0, seed=seed)
	rng = np.random.default_rng(seed + 7)
	pos, sats = m["Position"], m["Position_shape_sample"]
	axis, q = m["Axis_Direction"], m["q"]
	if shapes == "same":
		th = rng.uniform(0, np.pi, n_c)
		axis = np.vstack([np.column_stack([np.cos(th), np.sin(th)]), axis])
		q = np.concatenate([rng.uniform(0.3, 0.9, n_c), q])
		pos_s = pos
	elif shapes == "disjoint":
		half = np.arange(len(sats)) % 2 == 0
		pos = np.vstack([pos[:n_c], sats[~half]])
		pos_s, axis, q = sats[half], axis[half], q[half]
	else:
		pos_s = sats
	w = np.ones(len(pos)) if weights == "uniform" else rng.uniform(0.5, 1.5, len(pos))
	if shapes == "same":
		ws = w
	else:
		ws = np.ones(len(pos_s)) if weights == "uniform" else rng.uniform(0.5, 1.5, len(pos_s))
	e = (1 - q ** 2) / (1 + q ** 2)
	return dict(pos=pos, w=w, pos_s=pos_s, ws=ws, axis=axis, e=e, L=L)


def sample_set(d):
	return SampleSet(pos=d["pos"], pos_shape=d["pos_s"], weight=d["w"], weight_shape=d["ws"],
					 axis_direction=d["axis"], e=d["e"], LOS_ind=2, not_LOS=np.array([0, 1]))


def eps_factor(d):
	a = d["axis"]
	return d["ws"] * d["e"] * (a[:, 0] + 1j * a[:, 1]) ** 2


def randoms(L, n, rng):
	return rng.uniform(0, L, (n, 3))


# ------------------------------------------------------------------ statistics

def zstats(resid, n_control=20000, seed=0, mask=None):
	"""z of the mean residual over n_cat catalogues (real / imaginary parts separately, entries with
	zero scatter dropped), with the same statistics for t(n_cat - 1) draws as a control. ``mask``
	(broadcast to one catalogue's shape) keeps only entries with enough random counts for the
	scatter to be near-Gaussian."""
	resid = np.asarray(resid)
	n = resid.shape[0]
	keep = np.ones(resid.shape[1:], bool) if mask is None else np.broadcast_to(mask, resid.shape[1:])
	zs = []
	for part in (resid.real, resid.imag):
		sd = part.std(0, ddof=1)
		ok = (sd > 1e-12 * max(np.abs(part).max(), 1e-300)) & keep
		zs.append(part.mean(0)[ok] / (sd[ok] / np.sqrt(n)))
	z = np.concatenate(zs)
	from itertools import product
	from scipy import stats

	def zvec(r):
		out = []
		for part in (r.real, r.imag):
			sd = part.std(0, ddof=1)
			ok = (sd > 1e-12 * max(np.abs(part).max(), 1e-300)) & keep
			out.append(part.mean(0)[ok] / (sd[ok] / np.sqrt(n)))
		return np.concatenate(out)

	def ksd(v, dist):
		v = np.sort(v)
		e = np.arange(1, len(v) + 1) / len(v)
		c = dist.cdf(v)
		return float(np.max(np.maximum(np.abs(e - c), np.abs(e - 1 / len(v) - c))))

	# correlation-preserving null: flip the sign of whole catalogues (exact if the residuals are symmetric
	# about zero); p = fraction of sign patterns whose KS distance is at least the observed one
	if n <= 12:
		flips = [np.array((1,) + f) for f in product((1, -1), repeat=n - 1)][1:]
	else:   # too many patterns to list: a random sample of them (first sign fixed, all-+ excluded)
		frng = np.random.default_rng(seed + 1)
		flips = [np.concatenate([[1], frng.choice((1, -1), n - 1)]) for _ in range(4095)]
		flips = [f for f in flips if np.any(f < 0)]
	ks_obs = ksd(z, stats.t(n - 1))
	ks_flip = np.array([ksd(zvec(f.reshape((n,) + (1,) * (resid.ndim - 1)) * resid), stats.t(n - 1)) for f in flips])
	tdist = stats.t(n - 1)
	t = np.random.default_rng(seed).standard_t(n - 1, size=(n_control // max(len(z), 1) + 1, len(z)))
	zs_sorted = np.sort(z)
	ecdf = np.arange(1, len(z) + 1) / len(z)
	ks = float(np.max(np.maximum(np.abs(ecdf - tdist.cdf(zs_sorted)), np.abs(ecdf - 1 / len(z) - tdist.cdf(zs_sorted)))))
	# KS distance of t(n-1) samples of the same size, for scale (entries are correlated, so this is a guide)
	ks_ctrl = [stats.kstest(row, tdist.cdf).statistic for row in t[:200]]
	return dict(n_entries=int(len(z)), n_cat=int(n),
				ks_D_signflip_p=float(np.mean(ks_flip >= ks_obs)) if len(flips) else None,
				signflip_patterns=len(flips),
				ks_D=ks, ks_D_control_median=float(np.median(ks_ctrl)), ks_D_control_99=float(np.quantile(ks_ctrl, 0.99)),
				median_abs_z=float(np.median(np.abs(z))), median_abs_z_expected=float(tdist.ppf(0.75)),
				frac_abs_z_gt_3=float(np.mean(np.abs(z) > 3)), frac_abs_z_gt_3_expected=float(2 * tdist.sf(3)),
				max_abs_z=float(np.abs(z).max()),
				rms_z=float(np.sqrt(np.mean(z ** 2))),
				control_max_abs_z_median=float(np.median(np.abs(t).max(1))),
				control_max_abs_z_99=float(np.quantile(np.abs(t).max(1), 0.99)),
				control_rms_z=float(np.sqrt(np.mean(t ** 2))))


def save(name, summary, **arrays):
	os.makedirs(OUT, exist_ok=True)
	np.savez_compressed(os.path.join(OUT, name + ".npz"), **arrays)
	with open(os.path.join(OUT, name + ".json"), "w") as f:
		json.dump(summary, f, indent=1, default=float)
	print(name, json.dumps(summary, default=float), flush=True)


# ------------------------------------------------------------------ stage: kernel

def stage_kernel(quick):
	"""Normalisation identities of the RDD kernel table for every binning and n_max, and the change of
	zeta = RDD / Q (on clustered data) when the quadrature nodes are doubled or the s grid made 4x finer,
	for the raw table and for the normalised one that measure_3pcf uses."""
	L = 205.0
	rows = []
	d = make_data(L, 1e-2 if not quick else 1e-3, seed=11)
	nbar = d["w"].sum() / L ** 3
	for bname in ("B10", "BL4", "Bsmall"):
		rb = binning(bname, L)
		AA = np.outer(np.pi * np.diff(rb ** 2), np.pi * np.diff(rb ** 2))
		grid = ta.rdd_s_grid(rb)
		fine = ta.rdd_s_grid(rb, rel_step=ta.RDD_S_REL_STEP / 4, n_sub=4 * ta.RDD_S_KINK_STEPS, n_inner=64)
		g = accumulate_triplets(sample_set(d), r_bins=rb, pi_max=20.0, n_max=0, boxsize=L, stats="ggg", rdd_s_grid=grid)
		Q = ta.random_terms_ggg(g.DD, rb, 20.0, nbar, d["w"].sum())[2]
		Hf = accumulate_triplets(sample_set(d), r_bins=rb, pi_max=20.0, n_max=0, boxsize=L, stats="ggg",
								 rdd_s_grid=fine).RDD_H
		for n_max in ((20,) if quick else (20, 100)):
			q_rho, q_alpha = ta.kernel_quadrature(n_max)
			row = dict(binning=bname, n_max=n_max, n_s=len(grid))
			for norm in (False, True):
				t0 = time.time()
				K = ta._rdd_kernel_table(rb, grid, n_max, num_nodes=WORKERS, normalise=norm)
				t_table = time.time() - t0
				S = np.einsum("nabs,s->nab", K, ta.rdd_histogram_weights(grid))
				RDD = ta.rdd_from_histogram(g.RDD_H, K, nbar) / Q[None]
				RDD_nodes = ta.rdd_from_histogram(g.RDD_H, ta._rdd_kernel_table(
					rb, grid, n_max, n_rho=2 * q_rho, n_alpha=2 * q_alpha, num_nodes=WORKERS, normalise=norm), nbar) / Q[None]
				RDD_grid = ta.rdd_from_histogram(Hf, ta._rdd_kernel_table(rb, fine, n_max, num_nodes=WORKERS,
																			normalise=norm), nbar) / Q[None]
				key = "normalised" if norm else "raw"
				row[key] = dict(
					table_s=t_table,
					norm0_max_rel=float(np.abs(S[0] / AA - 1).max()),
					norm_n_max_rel=float(np.abs(S[1:]).max() / AA.max()),
					nodes_dzeta_max_n0=float(np.abs(RDD_nodes[n_max] - RDD[n_max]).max()),
					nodes_dzeta_max=float(np.abs(RDD_nodes - RDD).max()),
					grid_dzeta_max_n0=float(np.abs(RDD_grid[n_max] - RDD[n_max]).max()),
					grid_dzeta_max=float(np.abs(RDD_grid - RDD).max()),
					grid_dzeta_rms=float(np.sqrt(np.mean(np.abs(RDD_grid - RDD) ** 2))),
					# the same in units of the Poisson error of zeta, 1 / sqrt(Q) (a lower bound on its error)
					nodes_over_poisson_max=float(np.abs((RDD_nodes - RDD) * np.sqrt(Q)[None]).max()),
					grid_over_poisson_max=float(np.abs((RDD_grid - RDD) * np.sqrt(Q)[None]).max()))
			rows.append(row)
			print(json.dumps(row, default=float), flush=True)
	save("kernel", dict(rows=rows))


# ------------------------------------------------------------------ stage: legs

def _legs_one(d, rb, pi_max, n_max, f_rand, n_cat, n_vert, seed):
	"""Random-leg terms on a fixed random subsample of vertices: explicit (per random catalogue) and
	the analytic expectation given those vertices."""
	L = d["L"]
	rng = np.random.default_rng(seed)
	geo = dict(L=L, r_bins=rb, pi_max=pi_max, n_max=n_max, workers=1, chunk=250)
	V = ta.cylinder_volumes(rb, pi_max)
	W_D = d["w"].sum()
	nbar = W_D / L ** 3
	ns = np.arange(-n_max, n_max + 1)
	i1, i0, im1 = n_max + 1, n_max, n_max - 1
	vs = rng.choice(len(d["pos_s"]), min(n_vert, len(d["pos_s"])), replace=False)
	vd = rng.choice(len(d["pos"]), min(n_vert, len(d["pos"])), replace=False)
	f_s = eps_factor(d)[vs]
	D = (d["pos"], d["w"])
	# conditional expectations
	_, SD_sub = explicit_multipoles(d["pos_s"][vs], f_s, D, D, spin2=True, **{**geo, "n_max": 0})
	_, DD_sub = explicit_multipoles(d["pos"][vd], d["w"][vd], D, D, spin2=False, **{**geo, "n_max": 0})
	DD_sub = DD_sub.real
	res = {k: [] for k in ("SRD", "SDR", "SRR", "DRD", "DDR", "DRR", "RDR", "RRD", "RRR")}
	ana = {}
	expect = {}
	for c in range(n_cat):
		nR = int(f_rand * len(d["pos"]))
		R = (randoms(L, nR, rng), np.full(nR, W_D / nR))
		# random vertices for RDR / RRD / RRR, weighted to the data's total weight
		nRv = n_vert
		Rv = randoms(L, nRv, rng)
		sv = np.full(nRv, W_D / nRv)                               # a sample of the full random vertex set:
		# with weights W_D / nRv each, sum_i E[...] over these vertices = the analytic full-box value
		Z = {}
		Z["SRD"], _ = explicit_multipoles(d["pos_s"][vs], f_s, R, D, spin2=True, **geo)
		Z["SDR"], _ = explicit_multipoles(d["pos_s"][vs], f_s, D, R, spin2=True, **geo)
		Z["SRR"], _ = explicit_multipoles(d["pos_s"][vs], f_s, R, None, spin2=True, **geo)
		Z["DRD"], _ = explicit_multipoles(d["pos"][vd], d["w"][vd], R, D, spin2=False, **geo)
		Z["DDR"], _ = explicit_multipoles(d["pos"][vd], d["w"][vd], D, R, spin2=False, **geo)
		Z["DRR"], _ = explicit_multipoles(d["pos"][vd], d["w"][vd], R, None, spin2=False, **geo)
		Z["RDR"], RD_two = explicit_multipoles(Rv, sv, D, R, spin2=False, **geo)
		Z["RRD"], _ = explicit_multipoles(Rv, sv, R, D, spin2=False, **geo)
		Z["RRR"], _ = explicit_multipoles(Rv, sv, R, None, spin2=False, **geo)
		# conditional analytic values (given the vertices; for RDR/RRD the D-leg sum of these random
		# vertices; RD_two is sum_i s W^R_0 -> use the explicit D-leg monopole instead)
		_, RvD = explicit_multipoles(Rv, sv, D, D, spin2=False, **{**geo, "n_max": 0})
		e = {k: np.zeros((len(ns), len(V), len(V)), dtype=complex) for k in res}
		e["SRD"][i1] = nbar * V[:, None] * SD_sub[None, :]
		e["SDR"][im1] = nbar * SD_sub[:, None] * V[None, :]
		e["DRD"][i0] = nbar * V[:, None] * DD_sub[None, :]
		e["DDR"][i0] = nbar * DD_sub[:, None] * V[None, :]
		e["DRR"][i0] = nbar ** 2 * (1 - 1 / nR) * d["w"][vd].sum() * np.outer(V, V)
		e["RDR"][i0] = nbar * RvD.real[:, None] * V[None, :]
		e["RRD"][i0] = nbar * V[:, None] * RvD.real[None, :]
		e["RRR"][i0] = nbar ** 2 * (1 - 1 / nR) * sv.sum() * np.outer(V, V)
		for k in res:
			res[k].append(Z[k] - e[k])
			expect.setdefault(k, []).append(e[k])
	# score only entries where each random leg bin holds >= 30 expected random legs over the subsample
	n_leg = n_vert * (f_rand * len(d["pos"]) / L ** 3) * V
	ok1 = n_leg >= 30
	mask = (ok1[:, None] & ok1[None, :])[None]
	out = {}
	for k in res:
		r = np.array(res[k])
		scale = np.abs(np.array(expect[k])).max()
		s = zstats(r, mask=mask)
		ex_ = np.array(expect[k])
		if np.abs(ex_).max() > 0:
			b = np.array([np.vdot(ex_[c], r[c]).real / np.vdot(ex_[c], ex_[c]).real for c in range(len(r))])
			s["amplitude_bias"] = float(b.mean())
			s["amplitude_bias_err"] = float(b.std(ddof=1) / np.sqrt(len(b)))
		s["rms_resid_over_max_expect"] = float(np.sqrt(np.mean(np.abs(r) ** 2)) / scale) if scale > 0 else None
		out[k] = s
	return out, res


def stage_legs(quick):
	cfgs = [
		# (L, nbar, binning, pi_max, n_max, shapes, weights, f_rand list, n_cat, n_vert)
		(205.0, 1e-2, "B10", 20.0, 20, "subset", "uniform", (1, 4, 16), 6, 300),
		(205.0, 1e-2, "B10", 60.0, 20, "same", "random", (1, 4), 6, 300),
		(205.0, 3e-3, "BL4", 20.0, 100, "disjoint", "random", (1, 4), 6, 300),
		(205.0, 1e-3, "B10", 20.0, 100, "subset", "random", (4, 16), 6, 300),
		(450.0, 3e-3, "B10", 60.0, 20, "subset", "uniform", (1, 4), 6, 300),
	]
	if quick:
		cfgs = [(205.0, 1e-3, "B10", 20.0, 5, "subset", "uniform", (1, 4), 4, 100)]
	all_rows = []
	for L, nbar, bname, pi_max, n_max, shapes, weights, fr, n_cat, n_vert in cfgs:
		d = make_data(L, nbar, seed=21, shapes=shapes, weights=weights)
		rb = binning(bname, L)
		for f in fr:
			t0 = time.time()
			out, _ = _legs_one(d, rb, pi_max, n_max, f, n_cat, n_vert, seed=int(1000 * f + nbar * 1e4))
			row = dict(L=L, nbar=nbar, binning=bname, pi_max=pi_max, n_max=n_max, shapes=shapes, weights=weights,
					   f_rand=f, seconds=time.time() - t0, terms=out)
			all_rows.append(row)
			print(json.dumps(row, default=float), flush=True)
	save("legs", dict(rows=all_rows))


# ------------------------------------------------------------------ stage: rdd

def stage_rdd(quick):
	"""RDD (analytic, from measure_3pcf's pair histogram and kernel table) against explicit random
	vertices with data legs, at several random sizes and catalogues."""
	cfgs = [
		# (L, nbar, binning, pi_max, n_max, weights, {f_rand: n_cat})
		(205.0, 1e-2, "B10", 20.0, 20, "uniform", {10: 4, 40: 4, 160: 2}),
		(205.0, 1e-2, "B10", 20.0, 20, "random", {10: 4, 40: 3}),
		(205.0, 3e-3, "BL4", 20.0, 20, "uniform", {10: 4, 40: 4, 160: 3}),
		(205.0, 1e-3, "B10", 20.0, 100, "uniform", {10: 4, 40: 4, 160: 4}),
		(450.0, 3e-3, "B10", 60.0, 20, "uniform", {10: 4, 40: 3}),
	]
	if quick:
		cfgs = [(205.0, 1e-3, "B10", 20.0, 5, "uniform", {10: 3, 40: 3})]
	rows = []
	for L, nbar, bname, pi_max, n_max, weights, sizes in cfgs:
		d = make_data(L, nbar, seed=31, weights=weights)
		rb = binning(bname, L)
		ss = sample_set(d)
		t0 = time.time()
		H = accumulate_triplets(ss, r_bins=rb, pi_max=pi_max, n_max=0, boxsize=L, stats="ggg",
								rdd_s_grid=ta.rdd_s_grid(rb)).RDD_H
		t_hist = time.time() - t0
		t0 = time.time()
		K = ta.rdd_kernel_table(rb, ta.rdd_s_grid(rb), n_max, num_nodes=WORKERS)
		t_table = time.time() - t0
		W_D = d["w"].sum()
		RDD = ta.rdd_from_histogram(H, K, W_D / L ** 3)
		RDD_raw = ta.rdd_from_histogram(H, ta.rdd_kernel_table(rb, ta.rdd_s_grid(rb), n_max, num_nodes=WORKERS,
															   normalise=False), W_D / L ** 3)
		tag = f"rdd_L{int(L)}_n{nbar:g}_{bname}_pi{int(pi_max)}_nmax{n_max}_{weights}"
		old = os.path.join(OUT, tag + ".npz")
		saved = dict(np.load(old)) if os.path.exists(old) else {}
		if os.path.exists(old[:-4] + ".json"):
			with open(old[:-4] + ".json") as fh:
				for f_old, s_old in json.load(fh)["sizes"].items():
					saved.setdefault(f"seconds_{f_old}", s_old["seconds_per_catalogue"])
		poisson = ta.random_terms_ggg(np.zeros(len(rb) - 1), rb, pi_max, W_D / L ** 3, W_D)[2]
		rng = np.random.default_rng(int(nbar * 1e5) + int(L))
		per_size = {}
		explicit_store = {}
		for f, n_cat in sizes.items():
			ex = []
			t0 = time.time()
			nR = int(f * len(d["pos"]))
			if len(saved.get(f"explicit_{f}", ())) == n_cat:      # explicit catalogues of an earlier run
				ex = saved[f"explicit_{f}"]
				t_ex = float(saved.get(f"seconds_{f}", np.nan))
			else:
				for c in range(n_cat):
					Rv = randoms(L, nR, rng)
					Z, _ = explicit_multipoles(Rv, np.full(nR, W_D / nR), (d["pos"], d["w"]), None, L=L, r_bins=rb,
											   pi_max=pi_max, n_max=n_max, spin2=False, workers=WORKERS, chunk=2000)
					ex.append(Z)
				t_ex = (time.time() - t0) / n_cat
			ex = np.array(ex)
			resid = ex - RDD[None]
			counts = ex[:, n_max].real.mean(0) / (W_D / nR * np.mean(d["w"]) ** 2)    # triplets per entry
			s = zstats(resid, mask=(counts >= 1000)[None])
			s["entries_masked_low_counts"] = int(np.sum(counts < 1000))
			b = np.array([np.vdot(RDD, rc).real / np.vdot(RDD, RDD).real for rc in resid])
			s["amplitude_bias"] = float(b.mean())
			s["amplitude_bias_err"] = float(b.std(ddof=1) / np.sqrt(len(b)))
			s["scatter_rel_n0"] = float(np.median(ex[:, n_max].real.std(0, ddof=1) / np.abs(RDD[n_max].real)))
			okc = counts >= 1000
			s["mean_rel_resid_n0_max"] = float(np.max(np.abs(resid[:, n_max].real.mean(0))[okc] / RDD[n_max].real[okc]))
			s["seconds_per_catalogue"] = t_ex
			s["raw_table_amplitude_bias"] = float(np.mean([np.vdot(RDD, rc).real / np.vdot(RDD, RDD).real
															for rc in ex - RDD_raw[None]]))
			s["raw_table_mean_resid_rms_over_Q_scale"] = float(np.sqrt(np.mean(np.abs((ex - RDD_raw[None]).mean(0)) ** 2))
																/ np.sqrt(np.mean(RDD[n_max].real ** 2)))
			s["mean_resid_rms_over_Q_scale"] = float(np.sqrt(np.mean(np.abs(resid.mean(0)) ** 2))
													  / np.sqrt(np.mean(RDD[n_max].real ** 2)))
			per_size[str(f)] = s
			explicit_store[f"explicit_{f}"] = ex
			explicit_store[f"seconds_{f}"] = np.array(t_ex)
		row = dict(L=L, nbar=nbar, N=len(d["pos"]), binning=bname, pi_max=pi_max, n_max=n_max, weights=weights,
				   hist_s=t_hist, table_s=t_table,
				   rdd_over_poisson_n0_range=[float((RDD[n_max].real / poisson).min()),
											   float((RDD[n_max].real / poisson).max())],
				   sizes=per_size)
		rows.append(row)
		print(json.dumps(row, default=float), flush=True)
		save(tag, row, RDD=RDD, RDD_raw=RDD_raw, **explicit_store)
	save("rdd", dict(rows=rows))


def stage_rddgrid(quick):
	"""Where the explicit random vertices resolve a systematic (largest random catalogues): the mean
	residual (explicit - analytic) for the raw table, the normalised one (measure_3pcf's) and a 4x finer
	s grid with doubled quadrature nodes (normalised), and how the raw table's mean residual lines up
	with its change on the finer grid. Reads the explicit catalogues and RDDs saved by the rdd stage."""
	cfgs = [(205.0, 1e-2, "B10", 20.0, 20, "uniform"), (205.0, 3e-3, "BL4", 20.0, 20, "uniform"),
			(450.0, 3e-3, "B10", 60.0, 20, "uniform")]
	if quick:
		cfgs = cfgs[:1]
	rows = []
	for L, nbar, bname, pi_max, n_max, weights in cfgs:
		tag = f"rdd_L{int(L)}_n{nbar:g}_{bname}_pi{int(pi_max)}_nmax{n_max}_{weights}"
		z = np.load(os.path.join(OUT.replace(os.sep + "quick", ""), tag + ".npz"))
		RDD, RDD_raw = z["RDD"], z["RDD_raw"]
		d = make_data(L, nbar, seed=31, weights=weights)
		rb = binning(bname, L)
		fine = ta.rdd_s_grid(rb, rel_step=ta.RDD_S_REL_STEP / 4, n_sub=4 * ta.RDD_S_KINK_STEPS, n_inner=64)
		Hf = accumulate_triplets(sample_set(d), r_bins=rb, pi_max=pi_max, n_max=0, boxsize=L, stats="ggg",
								 rdd_s_grid=fine).RDD_H
		q = ta.kernel_quadrature(n_max)
		Kf = ta._rdd_kernel_table(rb, fine, n_max, n_rho=2 * q[0], n_alpha=2 * q[1], num_nodes=WORKERS)
		RDDf = ta.rdd_from_histogram(Hf, Kf, d["w"].sum() / L ** 3)
		ref = np.sqrt(np.mean(RDD[n_max].real ** 2))
		delta = RDDf - RDD_raw
		row = dict(L=L, nbar=nbar, binning=bname, pi_max=pi_max,
				   raw_change_rms_rel=float(np.sqrt(np.mean(np.abs(delta) ** 2)) / ref),
				   normalised_change_rms_rel=float(np.sqrt(np.mean(np.abs(RDDf - RDD) ** 2)) / ref), sizes={})
		for k in sorted([k for k in z if k.startswith("explicit_")], key=lambda s: int(s.split("_")[1])):
			ex = z[k]
			m = {name: (ex - X[None]).mean(0) for name, X in (("raw", RDD_raw), ("normalised", RDD), ("fine", RDDf))}
			noise = np.sqrt(np.mean(np.abs(ex - ex.mean(0)) ** 2) * len(ex) / (len(ex) - 1) / len(ex)) / ref
			row["sizes"][k.split("_")[1]] = dict(
				n_cat=len(ex), noise_of_mean_rms_rel=float(noise),
				**{f"mean_resid_rms_rel_{name}": float(np.sqrt(np.mean(np.abs(v) ** 2)) / ref) for name, v in m.items()},
				corr_raw_change_vs_raw_mean_resid=float(np.vdot(delta, m["raw"]).real / np.sqrt(
					np.vdot(delta, delta).real * np.vdot(m["raw"], m["raw"]).real)))
		rows.append(row)
		print(json.dumps(row, default=float), flush=True)
		save("rddgrid_" + tag[4:], row, RDD_fine=RDDf)
	save("rddgrid", dict(rows=rows))


# ------------------------------------------------------------------ stage: estimator

def _kernel_sums_parallel(ss, kw, n_vertices, workers=WORKERS):
	"""accumulate_triplets over vertex ranges in a process pool (the summed TripletGrids)."""
	from multiprocessing import get_context
	step = max(1, n_vertices // (4 * workers) + 1)
	ranges = [(i, i + step) for i in range(0, n_vertices, step)]
	with get_context("spawn").Pool(workers) as pool:
		parts = pool.starmap(_kernel_part, [(ss, kw, r) for r in ranges])
	tot = parts[0]
	for p in parts[1:]:
		for name in ("SDD", "SD", "DDD", "DD"):
			if getattr(p, name) is not None:
				setattr(tot, name, getattr(tot, name) + getattr(p, name))
	return tot


def _kernel_part(ss, kw, r):
	return accumulate_triplets(ss, vertex_range=r, **kw)


def stage_estimator(quick):
	"""Gamma_n and zeta_n of measure_3pcf (analytic terms) against S D~ D~ / RRR_0 and D~ D~ D~ / RRR_0 with
	D~ = D - R from explicit randoms: legs (and ggg vertices) from D u R, the randoms weighted -W_D / N_R.
	Both normalised by the analytic RRR_0, so the numerators are compared."""
	cfgs = [
		# (L, nbar, binning, pi_max, n_max, shapes, f_rand, n_cat, ggg)
		(205.0, 3e-3, "B10", 20.0, 20, "subset", 10, 6, True),
		(205.0, 1e-2, "B10", 20.0, 20, "same", 10, 6, False),
		(205.0, 1e-3, "BL4", 20.0, 20, "disjoint", 40, 6, True),
	]
	if quick:
		cfgs = [(205.0, 1e-3, "B10", 20.0, 5, "subset", 10, 3, True)]
	rows = []
	for L, nbar, bname, pi_max, n_max, shapes, f, n_cat, do_ggg in cfgs:
		d = make_data(L, nbar, seed=41, shapes=shapes)
		rb = binning(bname, L)
		W_D, W_S = d["w"].sum(), d["ws"].sum()
		nbar_w = W_D / L ** 3
		ns = np.arange(-n_max, n_max + 1)
		g = accumulate_triplets(sample_set(d), r_bins=rb, pi_max=pi_max, n_max=n_max, boxsize=L,
								stats="both" if do_ggg else "gg+", rdd_s_grid=ta.rdd_s_grid(rb) if do_ggg else None)
		SRD, SDR, RRR = ta.random_terms_gplus(g.SD, rb, pi_max, nbar_w, W_S)
		G_ana = ta.estimator_gplus(g.SDD, SRD, SDR, RRR, ns)
		if do_ggg:
			RDD = ta.rdd_from_histogram(g.RDD_H, ta.rdd_kernel_table(rb, ta.rdd_s_grid(rb), n_max, num_nodes=WORKERS), nbar_w)
			DDR, DRD, Q = ta.random_terms_ggg(g.DD, rb, pi_max, nbar_w, W_D)
			Z_ana = ta.estimator_ggg(g.DDD, RDD, DDR, DRD, Q, ns)
		rng = np.random.default_rng(int(nbar * 1e5) + 5)
		Gr, Zr = [], []
		t0 = time.time()
		for c in range(n_cat):
			nR = int(f * len(d["pos"]))
			R = randoms(L, nR, rng)
			pos_t = np.vstack([d["pos"], R])
			w_t = np.concatenate([d["w"], np.full(nR, -W_D / nR)])
			D_t = (pos_t, w_t)
			Zg, _ = explicit_multipoles(d["pos_s"], eps_factor(d), D_t, None, L=L, r_bins=rb, pi_max=pi_max,
										n_max=n_max, spin2=True, workers=WORKERS, chunk=500)
			Gr.append(Zg / RRR[None] - G_ana)
			if do_ggg:
				Zz, _ = explicit_multipoles(pos_t, w_t.astype(complex), D_t, None, L=L, r_bins=rb, pi_max=pi_max,
											n_max=n_max, spin2=False, workers=WORKERS, chunk=500)
				Zr.append(Zz / Q[None] - Z_ana)
		row = dict(L=L, nbar=nbar, binning=bname, pi_max=pi_max, n_max=n_max, shapes=shapes, f_rand=f,
				   n_cat=n_cat, seconds=time.time() - t0)
		arrays = dict(G_ana=G_ana, G_resid=np.array(Gr))
		for name, ana, res in (("gplus", G_ana, Gr), ("ggg", Z_ana if do_ggg else None, Zr)):
			if ana is None:
				continue
			res = np.array(res)
			st = zstats(res)
			st["rms_resid_over_rms_stat"] = float(np.sqrt(np.mean(np.abs(res.mean(0)) ** 2))
												  / np.sqrt(np.mean(np.abs(ana) ** 2)))
			b = np.array([np.vdot(ana, rc).real / np.vdot(ana, ana).real for rc in res])
			st["amplitude_bias"] = float(b.mean())
			st["amplitude_bias_err"] = float(b.std(ddof=1) / np.sqrt(len(b)))
			row[name] = st
		if do_ggg:
			arrays.update(Z_ana=Z_ana, Z_resid=np.array(Zr))
		rows.append(row)
		print(json.dumps(row, default=float), flush=True)
		save(f"estimator_L{int(L)}_n{nbar:g}_{bname}_{shapes}", row, **arrays)
	save("estimator", dict(rows=rows))


# ------------------------------------------------------------------ stage: nulls

def _alignment_null(L, nbar, rng, amp=0.03, r_al=3.0):
	"""Poisson positions; shapes linearly aligned with neighbours within r_al (projected) and |dz| < r_al:
	a 2-point signal and no connected 3-point one (plans/3PCF_M0_DERIVATION.md check C)."""
	from scipy.spatial import cKDTree
	N = rng.poisson(nbar * L ** 3)
	pos = rng.uniform(0, L, (N, 3))
	pairs = cKDTree(pos, boxsize=L).query_pairs(np.hypot(r_al, r_al), output_type="ndarray")
	dd = pos[pairs[:, 1]] - pos[pairs[:, 0]]
	dd -= L * np.round(dd / L)
	ok = (np.hypot(dd[:, 0], dd[:, 1]) < r_al) & (np.abs(dd[:, 2]) < r_al)
	ph = np.exp(2j * np.arctan2(dd[ok, 1], dd[ok, 0]))
	lin = np.zeros(N, complex)
	np.add.at(lin, pairs[ok, 0], ph)
	np.add.at(lin, pairs[ok, 1], ph)
	eps = 0.2 * (rng.normal(size=N) + 1j * rng.normal(size=N)) / np.sqrt(2) + amp * lin
	e = np.minimum(np.abs(eps), 0.95)
	beta = 0.5 * np.angle(eps)
	return {"Position": pos, "Position_shape_sample": pos, "Axis_Direction": np.column_stack([np.cos(beta), np.sin(beta)]),
			"q": np.sqrt((1 - e) / (1 + e)), "LOS": 2}


def stage_nulls(quick):
	import h5py
	n_real = 6 if quick else 40
	cfgs = [("gg+", 205.0, 3e-3), ("gg+", 205.0, 1e-2), ("ggg", 205.0, 3e-3), ("ggg", 205.0, 1e-2)]
	if quick:
		cfgs = [("gg+", 205.0, 1e-3), ("ggg", 205.0, 1e-3)]
	tmp = os.environ.get("TMPDIR", "/tmp")
	rows = []
	for corr, L, nbar in cfgs:
		stats, raws = [], []
		t0 = time.time()
		for k in range(n_real):
			cache = os.path.join(tmp, f"null_cache_{corr.replace('+', 'p')}_n{nbar:g}_{k}{'_quick' if quick else ''}.npz")
			if os.path.exists(cache):
				with np.load(cache) as c:
					stats.append(c["stat"])
					raws.append(c["raw"])
				continue
			rng = np.random.default_rng(1000 * k + int(nbar * 1e5) + (0 if corr == "gg+" else 7))
			if corr == "gg+":
				cat = _alignment_null(L, nbar, rng)
			else:
				pos = gaussian_cox_box(L, nbar, rng, n_grid=128, sigma=0.4, slope=-1.5)
				th = rng.uniform(0, np.pi, len(pos))
				cat = {"Position": pos, "Position_shape_sample": pos,
					   "Axis_Direction": np.column_stack([np.cos(th), np.sin(th)]), "q": np.full(len(pos), 0.7),
					   "LOS": 2}
			p = os.path.join(tmp, f"null_{corr.replace('+', 'p')}_{k}.hdf5")
			if os.path.exists(p):
				os.remove(p)
			obj = MeasureIABox(cat, p, boxsize=L, separation_limits=[0.1, 20.0], num_bins_r=10, num_bins_pi=8,
							   pi_max=20.0, num_nodes=WORKERS)
			obj.measure_3pcf("d", corr, n_max=20, temp_file_path=tmp, chunk_size=1000)
			grp = "3pcf/gg_plus/d" if corr == "gg+" else "3pcf/ggg/d"
			with h5py.File(p, "r") as fh:
				stats.append(fh[grp][()])
				num = fh[grp + ("_SDD" if corr == "gg+" else "_DDD")][()]
				raws.append(num / fh[grp + "_RRR"][()][None])
			os.remove(p)
			np.savez(cache, stat=stats[-1], raw=raws[-1])
		row = dict(corr=corr, L=L, nbar=nbar, n_real=n_real, seconds=time.time() - t0,
				   connected=zstats(np.array(stats)), raw=zstats(np.array(raws) - 0.0))
		rows.append(row)
		print(json.dumps(row, default=float), flush=True)
		save(f"null_{corr.replace('+', 'p')}_n{nbar:g}", row, stat=np.array(stats), raw=np.array(raws))
	save("nulls", dict(rows=rows))


# ------------------------------------------------------------------ stage: jackknife

def stage_jackknife(quick):
	"""Per realisation k: Gamma_k / zeta_k from measure_3pcf's jackknife (analytic terms of V (1 - 1/N), no
	edge correction) against the explicit-random estimator of the same realisation, S D~ D~ / RRR_k and
	D~ D~ D~ / RRR_k with D~ = D - R, the randoms deleted with sub-box k too and RRR_k counted from an
	independent random catalogue. Reported: the bias (analytic - explicit) per realisation relative to the
	jackknife std, and the ratio of the jackknife stds."""
	L, nbar, f = (205.0, 3e-3, 10) if not quick else (205.0, 1e-3, 4)
	rb = binning("B10", L)
	pi_max, n_max = 20.0, 4
	d = make_data(L, nbar, seed=51, shapes="subset")
	W_D, W_S = d["w"].sum(), d["ws"].sum()
	rng = np.random.default_rng(52)
	nR = int(f * len(d["pos"]))
	R = randoms(L, nR, rng)
	R2 = randoms(L, int(2 * len(d["pos"])), rng)
	Rb = randoms(L, nR, rng)
	rows = []
	for n_side in ((2, 3, 4) if not quick else (2,)):
		N = n_side ** 3

		def lab(p):
			c = np.floor(p / (L / n_side)).astype(int) % n_side
			return (c[:, 0] * n_side + c[:, 1]) * n_side + c[:, 2]

		# analytic: the package's own jackknife reduction
		ss = sample_set(d)
		kw = dict(r_bins=rb, pi_max=pi_max, n_max=n_max, boxsize=L, stats="both", rdd_s_grid=ta.rdd_s_grid(rb),
				  jk_pos=lab(d["pos"]), jk_shape=lab(d["pos_s"]), num_box=N)
		g = accumulate_triplets(ss, **kw)
		V_k = L ** 3 * (N - 1) / N
		K = ta.rdd_kernel_table(rb, ta.rdd_s_grid(rb), n_max, num_nodes=WORKERS)
		ns = np.arange(-n_max, n_max + 1)
		W_Dk = W_D - np.bincount(lab(d["pos"]), d["w"], N)
		W_Sk = W_S - np.bincount(lab(d["pos_s"]), d["ws"], N)
		G_ana, Z_ana = [], []
		for k in range(N):
			nb = W_Dk[k] / V_k
			SD = g.SD - g.SD_jk[k]
			SRD, SDR, RRR = ta.random_terms_gplus(SD, rb, pi_max, nb, W_Sk[k])
			G_ana.append(ta.estimator_gplus(g.SDD - g.SDD_jk[k], SRD, SDR, RRR, ns))
			DD = g.DD - g.DD_jk[k]
			RDD = ta.rdd_from_histogram(g.RDD_H - g.RDD_H_jk[k], K, nb)
			DDR, DRD, Q = ta.random_terms_ggg(DD, rb, pi_max, nb, W_Dk[k])
			Z_ana.append(ta.estimator_ggg(g.DDD - g.DDD_jk[k], RDD, DDR, DRD, Q, ns))
		# RRR_k: union-deleted triplet count of an independent random catalogue, weighted per realisation
		gr = accumulate_triplets(SampleSet(pos=R2, pos_shape=R2, weight=np.ones(len(R2)),
										   weight_shape=np.ones(len(R2)), axis_direction=None, e=None, LOS_ind=2,
										   not_LOS=np.array([0, 1])),
								 r_bins=rb, pi_max=pi_max, n_max=0, boxsize=L, stats="ggg", jk_pos=lab(R2),
								 num_box=N)
		n2k = len(R2) - np.bincount(lab(R2), minlength=N)
		lab_s = lab(d["pos_s"])
		lams = np.array([0.0, 1.0, -1.0, 2.0])
		inv = np.linalg.inv(np.vander(lams, 4, increasing=True))          # values -> coefficients c_0..c_3

		def explicit(R):
			"""explicit-random estimator per realisation: the numerators with D~ = D - lambda R are
			polynomials in lambda (degree 2 for gg+, 3 for ggg); the kernel (union deletion on D u R) is run
			at lambda = 0, 1, -1, 2 and each realisation is evaluated at its own lambda_k = -W_D,k / W_R,k,
			so its randoms carry its retained data weight"""
			pos_t = np.vstack([d["pos"], R])
			lab_t = lab(pos_t)
			W_Rk = len(R) - np.bincount(lab(R), minlength=N)
			evals = []
			for lam in lams:
				ss_t = SampleSet(pos=pos_t, pos_shape=d["pos_s"], weight=np.concatenate([d["w"], np.full(len(R), lam)]),
								 weight_shape=d["ws"], axis_direction=d["axis"], e=d["e"], LOS_ind=2,
								 not_LOS=np.array([0, 1]))
				ge = accumulate_triplets(ss_t, r_bins=rb, pi_max=pi_max, n_max=n_max, boxsize=L, stats="both",
										 jk_pos=lab_t, jk_shape=lab_s, num_box=N)
				evals.append((ge.SDD[None] - ge.SDD_jk, ge.DDD[None] - ge.DDD_jk))   # (N, modes, nr, nr)
			coef_g = np.einsum("ml,l...->m...", inv, np.array([e[0] for e in evals]))
			coef_z = np.einsum("ml,l...->m...", inv, np.array([e[1] for e in evals]))
			powk = (-W_Dk / W_Rk)[None, :] ** np.arange(4)[:, None]       # (4, N)
			num_g = np.einsum("mk,mk...->k...", powk, coef_g)
			num_z = np.einsum("mk,mk...->k...", powk, coef_z)
			G_ex, Z_ex = [], []
			for k in range(N):
				RRR3 = (gr.DDD[0] - gr.DDD_jk[k][0]).real                 # unit-weight triplet count
				G_ex.append(num_g[k] / (RRR3 * (W_Sk[k] / n2k[k]) * (W_Dk[k] / n2k[k]) ** 2)[None])
				Z_ex.append(num_z[k] / (RRR3 * (W_Dk[k] / n2k[k]) ** 3)[None])
			cubic = float(np.abs(coef_g[3]).max() / np.abs(coef_g[0]).max())
			return np.array(G_ex), np.array(Z_ex), cubic

		G_ex, Z_ex, cubic = explicit(R)
		G_ex2, Z_ex2, _ = explicit(Rb)                                      # independent randoms: noise floor
		G_ana, Z_ana = np.array(G_ana), np.array(Z_ana)

		def jkstd(X):
			dev = X - X.mean(0)
			return np.sqrt((N - 1) / N * (dev.real ** 2).sum(0)), np.sqrt((N - 1) / N * (dev.imag ** 2).sum(0))

		row = dict(N_jk=N, cubic_coefficient_gplus_rel=cubic)
		for name, A, E, E2 in (("gg+", G_ana, G_ex, G_ex2), ("ggg", Z_ana, Z_ex, Z_ex2)):
			sa, se, se2 = jkstd(A)[0], jkstd(E)[0], jkstd(E2)[0]
			bias = (A - 0.5 * (E + E2)).real.mean(0)                         # in the mean of the realisations
			bias_noise = 0.5 * (E - E2).real.mean(0)                         # same, from random noise alone
			sm = 0.5 * (se + se2)
			ok = (se > 0) & (se2 > 0) & np.isfinite(bias) & np.isfinite(sa)
			rel = np.where(ok, np.abs(bias) / np.where(ok, sm, 1.0), 0.0)
			imax = np.unravel_index(np.argmax(rel), rel.shape)
			full = np.where(ok, A.mean(0).real / np.where(ok, sm, 1.0), 0.0)               # the statistic itself, in jk sigma
			row[name] = dict(
				median_std_ratio_real=float(np.median(sa[ok] / sm[ok])),
				range_std_ratio_real=[float(np.quantile(sa[ok] / sm[ok], 0.05)), float(np.quantile(sa[ok] / sm[ok], 0.95))],
				noise_floor_std_ratio_explicit=[float(np.quantile(se[ok] / se2[ok], 0.05)), float(np.quantile(se[ok] / se2[ok], 0.95))],
				median_abs_mean_bias_over_std=float(np.median(rel[ok])),
				max_abs_mean_bias_over_std=float(rel[imax]),
				max_bias_at_n_r1_r2=[int(imax[0]) - n_max, int(imax[1]), int(imax[2])],
				statistic_over_std_at_max=float(full[imax]),
				frac_abs_bias_gt_1_std=float(np.mean(rel[ok] > 1)),
				noise_floor_abs_bias_over_std=[float(np.median(np.abs(bias_noise[ok]) / sm[ok])),
											   float(np.max(np.abs(bias_noise[ok]) / sm[ok]))],
			)
		rows.append(row)
		print(json.dumps(row, default=float), flush=True)
		save(f"jackknife_N{N}", row, G_ana=G_ana, Z_ana=Z_ana, G_ex=G_ex, Z_ex=Z_ex, G_ex2=G_ex2, Z_ex2=Z_ex2)
	save("jackknife", dict(rows=rows))


# ------------------------------------------------------------------ stage: limits

def stage_limits(quick):
	"""ggg at the edge of validity (r_max = L/4, pi_max = L/4) and with very small bins: analytic RDD
	against explicit random vertices."""
	cfgs = [(100.0, 3e-3, np.geomspace(2.0, 25.0, 6), 25.0), (205.0, 1e-2, binning("Bsmall", 205.0), 20.0)]
	if quick:
		cfgs = [(100.0, 1e-3, np.geomspace(2.0, 25.0, 4), 25.0)]
	rows = []
	for L, nbar, rb, pi_max in cfgs:
		d = make_data(L, nbar, seed=61)
		W_D = d["w"].sum()
		n_max = 6
		H = accumulate_triplets(sample_set(d), r_bins=rb, pi_max=pi_max, n_max=0, boxsize=L, stats="ggg",
								rdd_s_grid=ta.rdd_s_grid(rb)).RDD_H
		RDD = ta.rdd_from_histogram(H, ta.rdd_kernel_table(rb, ta.rdd_s_grid(rb), n_max, num_nodes=WORKERS), W_D / L ** 3)
		rng = np.random.default_rng(62)
		ex = []
		for c in range(4):
			nR = int(40 * len(d["pos"]))
			Z, _ = explicit_multipoles(randoms(L, nR, rng), np.full(nR, W_D / nR), (d["pos"], d["w"]), None, L=L,
									   r_bins=rb, pi_max=pi_max, n_max=n_max, spin2=False, workers=WORKERS)
			ex.append(Z - RDD)
		row = dict(L=L, nbar=nbar, r_bins=list(map(float, rb)), pi_max=pi_max, z=zstats(np.array(ex)),
				   min_RDD_n0=float(RDD[n_max].real.min()))
		rows.append(row)
		print(json.dumps(row, default=float), flush=True)
	save("limits", dict(rows=rows))


# ------------------------------------------------------------------ stage: timing

def stage_timing(quick):
	L, nbar = (205.0, 1e-2) if not quick else (205.0, 1e-3)
	d = make_data(L, nbar, seed=71)
	rb = binning("B10", L)
	rows = []
	for pi_max, n_max in ((20.0, 20), (20.0, 100), (50.0, 20)):
		ss = sample_set(d)
		t0 = time.time()
		accumulate_triplets(ss, r_bins=rb, pi_max=pi_max, n_max=n_max, boxsize=L, stats="ggg")
		t_pass = time.time() - t0
		t0 = time.time()
		accumulate_triplets(ss, r_bins=rb, pi_max=pi_max, n_max=0, boxsize=L, stats="ggg",
							rdd_s_grid=ta.rdd_s_grid(rb))
		t_hist = time.time() - t0
		t0 = time.time()
		ta._rdd_kernel_table(rb, ta.rdd_s_grid(rb), n_max)
		t_table = time.time() - t0
		t0 = time.time()
		nR = len(d["pos"])
		explicit_multipoles(randoms(L, nR, np.random.default_rng(0)), np.ones(nR), (d["pos"], d["w"]), None, L=L,
							r_bins=rb, pi_max=pi_max, n_max=n_max, spin2=False, workers=1)
		t_ex1 = time.time() - t0
		row = dict(N=len(d["pos"]), pi_max=pi_max, n_max=n_max, triplet_pass_s=t_pass, rdd_histogram_s=t_hist,
				   kernel_table_s=t_table, explicit_1x_random_vertices_single_core_s=t_ex1,
				   explicit_40x_estimate_core_s=40 * t_ex1)
		rows.append(row)
		print(json.dumps(row, default=float), flush=True)
	save("timing", dict(rows=rows))


STAGES = dict(kernel=stage_kernel, legs=stage_legs, rdd=stage_rdd, rddgrid=stage_rddgrid,
			  estimator=stage_estimator, nulls=stage_nulls, jackknife=stage_jackknife, limits=stage_limits,
			  timing=stage_timing)

if __name__ == "__main__":
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("stage", choices=list(STAGES) + ["all"])
	ap.add_argument("--quick", action="store_true", help="small configurations (minutes), for checking the script")
	a = ap.parse_args()
	if a.quick:
		OUT = os.path.join(OUT, "quick")
	for name in (STAGES if a.stage == "all" else [a.stage]):
		STAGES[name](a.quick)
