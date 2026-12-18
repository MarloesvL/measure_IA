"""M4: measure_3pcf against TreeCorr (plans/3PCF_M4_DESIGN.md §3).

TreeCorr's three-point ``LogMultipole`` binning gives the same multipoles as ``measure_3pcf``'s raw
sums, and with ``metric='Rperp'`` and ``min_rpar = -pi_max, max_rpar = pi_max`` it cuts exactly the
two vertex-leg pairs on the line-of-sight separation, as ``measure_3pcf`` does (the third side is
free). To use that, the box is placed at distance D = 1e9 cMpc/h on the sky: box (x, y, z) -> sky
(D + z, -x, y), so box z is the line of sight, box x points west (-ra) and box y north; there
TreeCorr's g1 + i g2 equals measureia's eps = e (a_x + i a_y)^2 with no sign change. Periodicity
comes from padding the leg catalogue with the box's images (TreeCorr's periodic metric does not
combine with Rperp). Vertices are the original galaxies only (a cross correlation: the first
catalogue is the vertex).

Stages (``python validation/run_3pcf_treecorr.py <stage> [--quick] [--threads N]``), results in
``validation/3pcf_treecorr/``:

  raw      SDD_n (gg+) and DDD_n (ggg) of measure_3pcf (responsivity off, so the raw sums) against
           TreeCorr GNN / NNN, for several densities, Pi_max, n_max, weights and shape samples
  rdd      the analytic RDD_n against TreeCorr NNN with explicit random vertices (10x, 40x)
  theta    measure_3pcf's theta bins against TreeCorr's conversion of the same multipoles
  timing   measure_3pcf ('both', analytic random terms included) against TreeCorr GNN + NNN (raw
           sums only), same catalogue and thread count
"""

import argparse
import json
import os
import sys
import time

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_3pcf_randoms import binning, make_data  # noqa: E402

from measureia import MeasureIABox  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "3pcf_treecorr")
D_SKY = 1e9
THREADS = max(1, (os.cpu_count() or 2) - 2)


# ------------------------------------------------------------------ geometry

def to_sky(pos, L):
	"""Box positions -> (ra, dec, r) at distance D_SKY with box z along the line of sight and box x
	pointing west, so that TreeCorr's shear frame is measureia's (eps unchanged)."""
	p = np.column_stack([D_SKY + pos[:, 2], -(pos[:, 0] - L / 2), pos[:, 1] - L / 2])
	r = np.linalg.norm(p, axis=1)
	return np.arctan2(p[:, 1], p[:, 0]), np.arcsin(p[:, 2] / r), r


def pad(pos, w, L, r_max, pi_max):
	"""The catalogue plus every periodic image within r_max of the box in x, y and pi_max in z
	(the images a vertex in the box can reach; with r_max, pi_max < L / 2 at most one per galaxy)."""
	out_p, out_w = [pos], [w]
	m = np.array([r_max, r_max, pi_max]) * (1 + 1e-9)
	for dx in (-L, 0.0, L):
		for dy in (-L, 0.0, L):
			for dz in (-L, 0.0, L):
				if dx == dy == dz == 0.0:
					continue
				q = pos + np.array([dx, dy, dz])
				ok = np.all((q > -m) & (q < L + m), axis=1)
				out_p.append(q[ok])
				out_w.append(w[ok])
	return np.vstack(out_p), np.concatenate(out_w)


def edge_tie_galaxies(A, B, L, rb, pi_max, delta=1e-5, chunk=20000):
	"""Rows of A and B in a vertex-leg pair (A vertex, B leg, nearest periodic image) whose projected
	separation lies within ``delta`` of a bin edge (with |dz| < pi_max + delta) or whose |dz| lies
	within ``delta`` of pi_max (with r_p in the binned range). The sky placement moves separations by
	~1e-6, so such a pair can fall on different sides of an edge in the two codes; removing its
	galaxies makes the comparison exact."""
	from scipy.spatial import cKDTree
	tb = cKDTree(B, boxsize=L)
	reach = max(rb[-1], pi_max) + 2 * delta
	bad_a, bad_b = set(), set()
	for c in range(0, len(A), chunk):
		ta = cKDTree(A[c:c + chunk], boxsize=L)
		m = ta.sparse_distance_matrix(tb, reach, p=np.inf, output_type="ndarray")
		i, j = m["i"] + c, m["j"]
		dd = B[j] - A[i]
		dd -= L * np.round(dd / L)
		rp, dz = np.hypot(dd[:, 0], dd[:, 1]), np.abs(dd[:, 2])
		near_r = (np.abs(rp[:, None] - rb[None, :]) < delta).any(1) & (dz < pi_max + delta)
		near_z = (np.abs(dz - pi_max) < delta) & (rp > rb[0] - delta) & (rp < rb[-1] + delta)
		ok = (near_r | near_z) & ((rp > 0) | (dz > 0))
		bad_a.update(i[ok].tolist())
		bad_b.update(j[ok].tolist())
	return bad_a, bad_b


def drop_edge_ties(d, rb, pi_max):
	"""Remove from both samples every galaxy in an edge-tie pair (gg+: shape vertex - position leg;
	ggg: position - position), matching galaxies across the samples by their coordinates."""
	L = d["L"]
	flagged = set()
	for A, B in ((d["pos_s"], d["pos"]), (d["pos"], d["pos"])):
		ba, bb = edge_tie_galaxies(A, B, L, rb, pi_max)
		flagged.update(map(tuple, A[sorted(ba)]))
		flagged.update(map(tuple, B[sorted(bb)]))
	keep_p = np.array([tuple(p) not in flagged for p in d["pos"]])
	keep_s = np.array([tuple(p) not in flagged for p in d["pos_s"]])
	out = dict(d, pos=d["pos"][keep_p], w=d["w"][keep_p], pos_s=d["pos_s"][keep_s], ws=d["ws"][keep_s],
			   axis=d["axis"][keep_s], e=d["e"][keep_s])
	return out, int((~keep_p).sum()), int((~keep_s).sum())


def _tc():
	"""TreeCorr, imported only where it is used: tests/test_validation_references.py imports this
	module for the reference catalogue without needing TreeCorr."""
	import treecorr
	return treecorr


def tc_catalog(pos, w, L, g=None):
	ra, dec, r = to_sky(pos, L)
	kw = dict(ra=ra, dec=dec, r=r, ra_units="rad", dec_units="rad", w=w)
	if g is not None:
		kw.update(g1=g.real, g2=g.imag)
	return _tc().Catalog(**kw)


def tc_kwargs(rb, pi_max, n_max):
	return dict(min_sep=rb[0], max_sep=rb[-1], nbins=len(rb) - 1, bin_type="LogMultipole", max_n=n_max,
				metric="Rperp", min_rpar=-pi_max, max_rpar=pi_max, bin_slop=0, angle_slop=0)


def eps_of(d):
	a = d["axis"]
	return d["e"] * (a[:, 0] + 1j * a[:, 1]) ** 2


# ------------------------------------------------------------------ the two sides

def measureia_raw(d, rb, pi_max, n_max, corr="both", threads=THREADS, num_bins_theta=None, responsivity=False):
	"""measure_3pcf's raw sums and statistic; the responsivity is off (2R = 1) unless asked for."""
	L = d["L"]
	q = np.sqrt((1 - d["e"]) / (1 + d["e"]))
	cat = {"Position": d["pos"], "Position_shape_sample": d["pos_s"], "Axis_Direction": d["axis"], "q": q,
		   "weight": d["w"], "weight_shape_sample": d["ws"], "LOS": 2}
	path = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"m4_tc_{os.getpid()}.hdf5")
	if os.path.exists(path):
		os.remove(path)
	obj = MeasureIABox(cat, path, boxsize=L, separation_limits=[rb[0], rb[-1]], num_bins_r=len(rb) - 1,
					   num_bins_pi=8, pi_max=pi_max, num_nodes=threads)
	t0 = time.time()
	obj.measure_3pcf("d", corr, n_max=n_max, responsivity=responsivity, num_bins_theta=num_bins_theta,
					 temp_file_path=os.environ.get("TMPDIR", "/tmp"))
	seconds = time.time() - t0
	out = {}
	with h5py.File(path, "r") as fh:
		def grab(name, obj_):
			if isinstance(obj_, h5py.Dataset):
				out[name.split("/", 1)[1] if "/" in name else name] = obj_[()]
		fh.visititems(grab)
	os.remove(path)
	return out, seconds


def treecorr_raw(d, rb, pi_max, n_max, which=("gg+", "ggg"), threads=THREADS):
	"""TreeCorr's raw multipoles, (2 n_max + 1, nr, nr) with n = -n_max..n_max."""
	L = d["L"]
	lp, lw = pad(d["pos"], d["w"], L, rb[-1], pi_max)
	legs = tc_catalog(lp, lw, L)
	res, secs = {}, {}
	if "gg+" in which:
		t0 = time.time()
		gnn = _tc().GNNCorrelation(**tc_kwargs(rb, pi_max, n_max))
		gnn.process(tc_catalog(d["pos_s"], d["ws"], L, g=eps_of(d)), legs, num_threads=threads)
		res["SDD"] = np.moveaxis(np.asarray(gnn.raw_zeta), 2, 0)
		secs["gg+"] = time.time() - t0
	if "ggg" in which:
		t0 = time.time()
		nnn = _tc().NNNCorrelation(**tc_kwargs(rb, pi_max, n_max))
		nnn.process(tc_catalog(d["pos"], d["w"], L), legs, num_threads=threads)
		res["DDD"] = np.moveaxis(np.asarray(nnn.weight), 2, 0)
		secs["ggg"] = time.time() - t0
	return res, secs


def compare(ours, tc):
	"""Largest difference per mode over that mode's largest value, and overall."""
	per_n = np.abs(ours - tc).max(axis=(1, 2)) / np.maximum(np.abs(tc).max(axis=(1, 2)), 1e-300)
	return dict(max_rel_overall=float(np.abs(ours - tc).max() / np.abs(tc).max()),
				max_rel_per_mode=float(per_n.max()), max_abs_tc=float(np.abs(tc).max()))


def save(name, summary, **arrays):
	os.makedirs(OUT, exist_ok=True)
	if arrays:
		np.savez_compressed(os.path.join(OUT, name + ".npz"), **arrays)
	with open(os.path.join(OUT, name + ".json"), "w") as f:
		json.dump(summary, f, indent=1, default=float)
	print(name, json.dumps(summary, default=float), flush=True)


# ------------------------------------------------------------------ stage: raw

def stage_raw(quick, threads):
	cfgs = [
		# (L, nbar, binning, pi_max, n_max, shapes, weights)
		(205.0, 3e-3, "B10", 20.0, 20, "subset", "uniform"),
		(205.0, 3e-3, "B10", 60.0, 20, "disjoint", "random"),
		(205.0, 1e-2, "B10", 20.0, 20, "same", "random"),
		(205.0, 3e-3, "B10", 20.0, 100, "subset", "random"),
	]
	if quick:
		cfgs = [(205.0, 1e-3, "B10", 20.0, 4, "subset", "random")]
	rows = []
	for L, nbar, bname, pi_max, n_max, shapes, weights in cfgs:
		rb = binning(bname, L)
		d, n_drop, n_drop_s = drop_edge_ties(make_data(L, nbar, seed=81, shapes=shapes, weights=weights), rb, pi_max)
		do_ggg = max(rb[-1], pi_max) <= L / 4          # measure_3pcf's limit for the ggg
		ours, t_ours = measureia_raw(d, rb, pi_max, n_max, corr="both" if do_ggg else "gg+", threads=threads)
		tc, t_tc = treecorr_raw(d, rb, pi_max, n_max, which=("gg+", "ggg") if do_ggg else ("gg+",), threads=threads)
		row = dict(L=L, nbar=nbar, N=len(d["pos"]), N_shape=len(d["pos_s"]), binning=bname, pi_max=pi_max,
				   n_max=n_max, shapes=shapes, weights=weights, dropped_edge_ties=[n_drop, n_drop_s],
				   seconds_measureia=t_ours, seconds_treecorr=t_tc,
				   gplus=compare(ours["gg_plus/d_SDD"], tc["SDD"]))
		arrays = dict(SDD_measureia=ours["gg_plus/d_SDD"], SDD_treecorr=tc["SDD"])
		if do_ggg:
			row["ggg"] = compare(ours["ggg/d_DDD"], tc["DDD"])
			arrays.update(DDD_measureia=ours["ggg/d_DDD"], DDD_treecorr=tc["DDD"])
		rows.append(row)
		print(json.dumps(row, default=float), flush=True)
		tag = f"raw_L{int(L)}_n{nbar:g}_{bname}_pi{int(pi_max)}_nmax{n_max}_{shapes}_{weights}"
		save(tag, row, **arrays)
	save("raw", dict(rows=rows, treecorr=_tc().__version__))


# ------------------------------------------------------------------ stage: rdd

def stage_rdd(quick, threads):
	"""The analytic RDD_n (measure_3pcf, normalised kernel table) against TreeCorr NNN with explicit
	random vertices (weight W_D / N_R each, uniform in the box) and the padded data as legs: a third
	engine for the term (independent of measureia's kernel and of M3b's explicit engine)."""
	from run_3pcf_randoms import zstats
	L, nbar, bname, pi_max, n_max, sizes = 205.0, 1e-2, "B10", 20.0, 20, {10: 4, 40: 4}
	if quick:
		nbar, n_max, sizes = 1e-3, 4, {4: 3}
	d = make_data(L, nbar, seed=31)
	rb = binning(bname, L)
	ours, _ = measureia_raw(d, rb, pi_max, n_max, corr="ggg", threads=threads)
	RDD = ours["ggg/d_RDD"]
	W_D = d["w"].sum()
	lp, lw = pad(d["pos"], d["w"], L, rb[-1], pi_max)
	legs = tc_catalog(lp, lw, L)
	rng = np.random.default_rng(91)
	row = dict(L=L, nbar=nbar, N=len(d["pos"]), binning=bname, pi_max=pi_max, n_max=n_max, sizes={})
	arrays = dict(RDD=RDD)
	for f, n_cat in sizes.items():
		ex, t0 = [], time.time()
		for c in range(n_cat):
			nR = int(f * len(d["pos"]))
			R = rng.uniform(0, L, (nR, 3))
			nnn = _tc().NNNCorrelation(**tc_kwargs(rb, pi_max, n_max))
			nnn.process(tc_catalog(R, np.full(nR, W_D / nR), L), legs, num_threads=threads)
			ex.append(np.moveaxis(np.asarray(nnn.weight), 2, 0))
			print(f"  f={f} catalogue {c}: {time.time() - t0:.0f} s", flush=True)
		ex = np.array(ex)
		resid = ex - RDD[None]
		counts = ex[:, n_max].real.mean(0) / (W_D / nR * np.mean(d["w"]) ** 2)
		st = zstats(resid, mask=(counts >= 1000)[None])
		b = np.array([np.vdot(RDD, rc).real / np.vdot(RDD, RDD).real for rc in resid])
		st.update(amplitude_bias=float(b.mean()), amplitude_bias_err=float(b.std(ddof=1) / np.sqrt(len(b))),
				  scatter_rel_n0=float(np.median(ex[:, n_max].real.std(0, ddof=1) / np.abs(RDD[n_max].real))),
				  seconds_per_catalogue=(time.time() - t0) / n_cat)
		row["sizes"][str(f)] = st
		arrays[f"treecorr_{f}"] = ex
		print(json.dumps(row["sizes"][str(f)], default=float), flush=True)
	save("rdd", row, **arrays)


# ------------------------------------------------------------------ stage: timing

def our_kernel_seconds(d, rb, pi_max, n_max, stats):
	"""Single-core time of measureia's triplet kernel alone (raw multipoles, no random terms)."""
	from measureia.pair_kernel import SampleSet
	from measureia.triplet_kernel import accumulate_triplets
	ss = SampleSet(pos=d["pos"], pos_shape=d["pos_s"], weight=d["w"], weight_shape=d["ws"],
				   axis_direction=d["axis"], e=d["e"], LOS_ind=2, not_LOS=np.array([0, 1]))
	t0 = time.time()
	accumulate_triplets(ss, r_bins=rb, pi_max=pi_max, n_max=n_max, boxsize=d["L"], stats=stats)
	return time.time() - t0


def stage_timing(quick, threads):
	"""Raw triplet counting, single core on both sides: measureia's kernel on the box against TreeCorr
	(5.1.4 macOS wheel: no OpenMP, so one thread) on the padded legs. Also the full measure_3pcf
	(analytic random terms, RDD table, both statistics) on ``threads`` cores."""
	cfgs = [(205.0, 3e-3, "B10", 20.0, 20), (205.0, 1e-2, "B10", 20.0, 20), (205.0, 3e-3, "B10", 20.0, 100),
			(205.0, 3e-3, "B10", 50.0, 20)]
	if quick:
		cfgs = [(205.0, 1e-3, "B10", 20.0, 4)]
	rows = []
	for L, nbar, bname, pi_max, n_max in cfgs:
		rb = binning(bname, L)
		d = make_data(L, nbar, seed=91, shapes="same", weights="random")
		row = dict(L=L, nbar=nbar, N=len(d["pos"]), binning=bname, pi_max=pi_max, n_max=n_max,
				   n_legs_padded_over_N=len(pad(d["pos"], d["w"], L, rb[-1], pi_max)[0]) / len(d["pos"]))
		for stats in ("gg+", "ggg"):
			row[f"measureia_kernel_1core_{stats}"] = our_kernel_seconds(d, rb, pi_max, n_max, stats)
			row[f"treecorr_1core_{stats}"] = treecorr_raw(d, rb, pi_max, n_max, which=(stats,), threads=1)[1][stats]
		if max(rb[-1], pi_max) <= L / 4:
			row["measure_3pcf_both_cores"] = threads
			row["measure_3pcf_both_seconds"] = measureia_raw(d, rb, pi_max, n_max, corr="both", threads=threads)[1]
		rows.append(row)
		print(json.dumps(row, default=float), flush=True)
	save("timing", dict(rows=rows, treecorr=_tc().__version__, threads=threads, cpu_count=os.cpu_count()))


def stage_fullcost(quick, threads):
	"""Single-core cost of the *full* estimator, for an estimate at other box sizes:
	- TreeCorr, as one would run it on a box without periodic mode (V26-like): gg+ as S D~D~ in one
	  pass (legs D u R, randoms weighted -W_D/N_R), ggg as D~D~D~ (vertices and legs D u R), and the
	  normalisation RRR (random vertices and legs). For f = N_R/N_D = 3 and 10, at bin_slop 0
	  (exact) and at TreeCorr's default.
	- measure_3pcf('both') on one core, cold (kernel table built in the call) and warm (cached)."""
	L, bname, pi_max, n_max = 205.0, "B10", 20.0, 20
	nbars, fs, slops = (3e-3, 1e-2), (3, 10), (0.0, None)
	if quick:
		nbars, fs, slops, n_max = (1e-3,), (3,), (0.0,), 4
	rb = binning(bname, L)
	rows = []
	for nbar in nbars:
		d = make_data(L, nbar, seed=91, shapes="same", weights="random")
		N, W_D = len(d["pos"]), d["w"].sum()
		row = dict(L=L, nbar=nbar, N=N, binning=bname, pi_max=pi_max, n_max=n_max)
		ta_mod = sys.modules.get("measureia.threept_analytic")
		if ta_mod is not None:
			ta_mod._KERNEL_CACHE.clear()
		row["measureia_full_1core_cold"] = measureia_raw(d, rb, pi_max, n_max, corr="both", threads=1)[1]
		row["measureia_full_1core_warm"] = measureia_raw(d, rb, pi_max, n_max, corr="both", threads=1)[1]
		rng = np.random.default_rng(7)
		for f in fs:
			nR = f * N
			pR = rng.uniform(0, L, (nR, 3))
			legs_p = np.vstack([d["pos"], pR])
			legs_w = np.concatenate([d["w"], np.full(nR, -(1 - 1e-6) * W_D / nR)])  # TreeCorr refuses sum w == 0; timing only
			for slop in slops:
				kw = tc_kwargs(rb, pi_max, n_max)
				if slop is None:
					kw.pop("bin_slop"), kw.pop("angle_slop")
				tag = f"f{f}_slop{'default' if slop is None else 0}"
				legs = tc_catalog(legs_p, legs_w, L)
				t0 = time.time()
				_tc().GNNCorrelation(**kw).process(tc_catalog(d["pos_s"], d["ws"], L, g=eps_of(d)), legs,
												   num_threads=threads)
				row[f"treecorr_{tag}_SDtDt"] = time.time() - t0
				t0 = time.time()
				_tc().NNNCorrelation(**kw).process(legs, legs, num_threads=threads)
				row[f"treecorr_{tag}_DtDtDt"] = time.time() - t0
				rcat = tc_catalog(pR, np.ones(nR), L)
				t0 = time.time()
				_tc().NNNCorrelation(**kw).process(rcat, rcat, num_threads=threads)
				row[f"treecorr_{tag}_RRR"] = time.time() - t0
				print(json.dumps(row, default=float), flush=True)
		rows.append(row)
	save("fullcost", dict(rows=rows, treecorr=_tc().__version__, threads=threads))


# ------------------------------------------------------------------ stage: reference

REFERENCE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference_outputs",
							  "box_3pcf_treecorr.hdf5")
REF = dict(L=100.0, nbar=3e-3, pi_max=20.0, n_max=8, shapes="subset", weights="random", seed=71)


def reference_r_bins():
	return np.geomspace(0.5, 20.0, 9)


def reference_data():
	"""The reference catalogue (deterministic): the radial-alignment mock with random weights and
	the edge-tie galaxies dropped."""
	rb = reference_r_bins()
	d = make_data(REF["L"], REF["nbar"], seed=REF["seed"], shapes=REF["shapes"], weights=REF["weights"])
	return drop_edge_ties(d, rb, REF["pi_max"])[0]


def run_measureia_reference(threads=1):
	"""measureia's raw SDD_n and DDD_n (n = -n_max..n_max) on the reference catalogue."""
	out, _ = measureia_raw(reference_data(), reference_r_bins(), REF["pi_max"], REF["n_max"], threads=threads)
	return dict(SDD=out["gg_plus/d_SDD"], DDD=out["ggg/d_DDD"])


def stage_reference(quick, threads):
	"""TreeCorr's raw multipoles on the reference catalogue, for tests/test_validation_references.py."""
	d = reference_data()
	tc, _ = treecorr_raw(d, reference_r_bins(), REF["pi_max"], REF["n_max"], threads=threads)
	ours = run_measureia_reference(threads=threads)
	os.makedirs(os.path.dirname(REFERENCE_FILE), exist_ok=True)
	with h5py.File(REFERENCE_FILE, "w") as f:
		f["r_bins"] = reference_r_bins()
		f["SDD"] = tc["SDD"]
		f["DDD"] = tc["DDD"]
		f.attrs["treecorr_version"] = _tc().__version__
		f.attrs["N"] = len(d["pos"])
		f.attrs["N_shape"] = len(d["pos_s"])
		for k, v in REF.items():
			f.attrs[k] = v
	print(json.dumps(dict(N=len(d["pos"]), N_shape=len(d["pos_s"]), gplus=compare(ours["SDD"], tc["SDD"]),
						  ggg=compare(ours["DDD"], tc["DDD"])), default=float))


STAGES = dict(raw=stage_raw, rdd=stage_rdd, timing=stage_timing, fullcost=stage_fullcost, reference=stage_reference)

if __name__ == "__main__":
	ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument("stage", choices=list(STAGES) + ["all"])
	ap.add_argument("--quick", action="store_true", help="a small configuration, for checking the script")
	ap.add_argument("--threads", type=int, default=THREADS)
	a = ap.parse_args()
	if a.quick:
		OUT = os.path.join(OUT, "quick")
	for name in (STAGES if a.stage == "all" else [a.stage]):
		STAGES[name](a.quick, a.threads)
