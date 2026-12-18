"""M4: measure_3pcf against Orpheus (plans/3PCF_M4_DESIGN.md §5).

Orpheus (orpheus-npcf, Porth et al.) has a '3dbox' geometry for GNN: per-leg |dz| < Pi around the
shape vertex, exactly measureia's window, with explicit randoms for the projected estimator
S (D - R)^2 / (f_S f^2 RRR). Its raw SDD is measureia's SDD times -1 (its tangential basis,
gamma_t + i gamma_x = -gamma e^{-2 i phi}); its n = 0..n_max are ours. It does not wrap, so the leg
and random catalogues are padded with the box's periodic images (vertices: the original galaxies).
Orpheus's NNN has no 3dbox mode and is an auto-correlation, so ggg is compared in flat 2D on an
unwrapped sub-region of a thin slab (see stage_ggg).

Stages (``python validation/run_3pcf_orpheus.py <stage> [--quick] [--threads N]``), results in
``validation/3pcf_orpheus/``:

  gplus    SDD_n against Orpheus's raw SDD (exact), and Gamma_n with measureia's analytic random
           terms against Orpheus's explicit random terms SDR, SRD, SRR (several random catalogues;
           z-scores as in M3b), each term and the full numerator, with f = W_D / W_R of the unpadded
           randoms. Both use the analytic RRR_0 (exact in a periodic box, checked in M3b): Orpheus
           takes its RRR vertices from the random catalogue, so with padded randoms the images
           would count as vertices with cut-off neighbourhoods
  ggg      DDD_n on a thin unwrapped slab against Orpheus's NNN raw triplet multipoles (flat 2D,
           exact mode tree_resos=[0])
"""

import argparse
import json
import os
import sys
import time

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TMPDIR", "/tmp"), "mpl"))
import orpheus  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_3pcf_randoms import binning, make_data, zstats  # noqa: E402
from run_3pcf_treecorr import compare, drop_edge_ties, eps_of, measureia_raw, pad  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "3pcf_orpheus")
THREADS = max(1, (os.cpu_count() or 2) - 2)


def save(name, summary, **arrays):
	os.makedirs(OUT, exist_ok=True)
	if arrays:
		np.savez_compressed(os.path.join(OUT, name + ".npz"), **arrays)
	with open(os.path.join(OUT, name + ".json"), "w") as f:
		json.dump(summary, f, indent=1, default=float)
	print(name, json.dumps(summary, default=float), flush=True)


def orpheus_gnn_3dbox(d, R, rb, pi_max, n_max, threads):
	"""Orpheus's raw GNN terms (n = 0..n_max, (n, nr, nr)) in measureia's sign, with padded legs
	and randoms; returns SDD, SDR, SRD, SRR, RRR."""
	L = d["L"]
	lp, lw = pad(d["pos"], d["w"], L, rb[-1], pi_max)
	rp, rw = pad(R, np.ones(len(R)), L, rb[-1], pi_max)
	eps = eps_of(d)
	src = orpheus.SpinTracerCatalog(2, d["pos_s"][:, 0], d["pos_s"][:, 1], eps.real, eps.imag,
									pos3=d["pos_s"][:, 2], weight=d["ws"], geometry="3dbox")
	lens = orpheus.ScalarTracerCatalog(lp[:, 0], lp[:, 1], np.ones(len(lp)), pos3=lp[:, 2], weight=lw, geometry="3dbox")
	rand = orpheus.ScalarTracerCatalog(rp[:, 0], rp[:, 1], np.ones(len(rp)), pos3=rp[:, 2], weight=rw, geometry="3dbox")
	gnn = orpheus.GNNCorrelation(min_sep=rb[0], max_sep=rb[-1], nbinsr=len(rb) - 1, nmaxs=n_max, method="Discrete",
								 nthreads=threads)
	gnn.process(src, lens, cat_random=rand, Pi=pi_max)
	take = lambda x: np.asarray(x)[:, 0]                                   # noqa: E731  (n, z-combination 0, r1, r2)
	return dict(SDD=-take(gnn._SDD), SDR=-take(gnn._SDR), SRD=-take(gnn._SRD), SRR=-take(gnn._SRR),
				RRR=take(gnn._RRR))


# ------------------------------------------------------------------ stage: gplus

def stage_gplus(quick, threads):
	cfgs = [
		# (L, nbar, binning, pi_max, n_max, shapes, weights, f_rand, n_cat)
		(205.0, 3e-3, "B10", 20.0, 20, "subset", "uniform", 10, 6),
		(205.0, 3e-3, "B10", 20.0, 20, "disjoint", "random", 10, 6),
	]
	if quick:
		cfgs = [(205.0, 1e-3, "B10", 20.0, 4, "subset", "random", 4, 3)]
	rows = []
	for L, nbar, bname, pi_max, n_max, shapes, weights, f_rand, n_cat in cfgs:
		rb = binning(bname, L)
		d, n_drop, n_drop_s = drop_edge_ties(make_data(L, nbar, seed=101, shapes=shapes, weights=weights), rb, pi_max)
		ours, t_ours = measureia_raw(d, rb, pi_max, n_max, corr="gg+", threads=threads)
		G_ana, SDD = ours["gg_plus/d"], ours["gg_plus/d_SDD"]
		W_D = d["w"].sum()
		RRR0 = ours["gg_plus/d_RRR"]                                       # analytic, exact in a periodic box
		an = dict(SRD=np.zeros_like(SDD[n_max:]), SDR=np.zeros_like(SDD[n_max:]), SRR=np.zeros_like(SDD[n_max:]))
		an["SRD"][1] = ours["gg_plus/d_SRD"]                               # random first leg: n = +1 only
		# random second leg: n = -1 only, outside Orpheus's n >= 0, so zero here
		rng = np.random.default_rng(102)
		raw_cmp, G_orph, term_resid, RRR_orph = None, [], {k: [] for k in an}, []
		for c in range(n_cat):
			nR = int(f_rand * len(d["pos"]))
			R = rng.uniform(0, L, (nR, 3))
			o = orpheus_gnn_3dbox(d, R, rb, pi_max, n_max, threads)
			if raw_cmp is None:
				raw_cmp = compare(SDD[n_max:], o["SDD"])                 # n = 0..n_max
			f = W_D / nR
			ex = dict(SRD=f * o["SRD"], SDR=f * o["SDR"], SRR=f * f * o["SRR"])
			for k in an:
				term_resid[k].append((ex[k] - an[k]) / RRR0[None])
			G_orph.append((o["SDD"] - ex["SDR"] - ex["SRD"] + ex["SRR"]) / RRR0[None])
			RRR_orph.append(o["RRR"][0].real * (d["ws"].sum() / nR) * f * f / RRR0)
			print(f"  catalogue {c} done", flush=True)
		G_orph = np.array(G_orph)
		resid = G_orph - G_ana[None, n_max:]
		st = zstats(resid)
		b = np.array([np.vdot(G_ana[n_max:], rc).real / np.vdot(G_ana[n_max:], G_ana[n_max:]).real for rc in resid])
		st.update(amplitude_bias=float(b.mean()), amplitude_bias_err=float(b.std(ddof=1) / np.sqrt(len(b))),
				  rms_resid_over_rms_Gamma=float(np.sqrt(np.mean(np.abs(resid.mean(0)) ** 2))
												 / np.sqrt(np.mean(np.abs(G_ana[n_max:]) ** 2))))
		terms = {}
		for k, v in term_resid.items():
			v = np.array(v)
			terms[k] = dict(zstats(v), mean_abs_over_rms_Gamma=float(np.abs(v.mean(0)).mean()
																		 / np.sqrt(np.mean(np.abs(G_ana[n_max:]) ** 2))))
		row = dict(L=L, nbar=nbar, N=len(d["pos"]), N_shape=len(d["pos_s"]), binning=bname, pi_max=pi_max,
				   n_max=n_max, shapes=shapes, weights=weights, f_rand=f_rand, n_cat=n_cat,
				   dropped_edge_ties=[n_drop, n_drop_s], raw_SDD=raw_cmp, estimator=st, terms=terms,
				   # Orpheus's RRR takes the (padded) random catalogue as vertices, so the images count as
				   # vertices with cut-off neighbourhoods: not usable here, reported only
				   RRR0_orpheus_padded_over_analytic_median=float(np.median(np.array(RRR_orph))),
				   seconds_measureia=t_ours)
		rows.append(row)
		print(json.dumps(row, default=float), flush=True)
		save(f"gplus_n{nbar:g}_{shapes}_{weights}", row, G_measureia=G_ana, G_orpheus=G_orph, SDD_measureia=SDD,
			 **{f"resid_{k}": np.array(v) for k, v in term_resid.items()})
	save("gplus", dict(rows=rows, orpheus=orpheus.__version__ if hasattr(orpheus, "__version__") else "?"))


# ------------------------------------------------------------------ stage: ggg

def stage_ggg(quick, threads):
	"""DDD_n against Orpheus's flat-2D NNN raw multipoles (its exact mode, tree_resos=[0]).
	NNN has no 3dbox mode and is an auto-correlation, so padded images would also act as vertices.
	Instead the galaxies sit in x, y < L - 2 r_max (no pair wraps the periodic edge) and in a slab
	z < t with t < pi_max (every leg passes the Pi cut, and no pair wraps in z since L - t > pi_max).
	The two codes then count the same flat catalogue."""
	L, nbar, bname, pi_max, n_max, t = 205.0, 1e-2, "B10", 20.0, 20, 15.0
	if quick:
		nbar, n_max = 3e-3, 4
	rb = binning(bname, L)
	d0 = make_data(L, nbar, seed=111, weights="random")
	keep = (d0["pos"][:, 2] < t) & (d0["pos"][:, 0] < L - 2 * rb[-1]) & (d0["pos"][:, 1] < L - 2 * rb[-1])
	d = dict(d0, pos=d0["pos"][keep], w=d0["w"][keep])
	d, n_drop, _ = drop_edge_ties(d, rb, pi_max)
	ours, t_ours = measureia_raw(d, rb, pi_max, n_max, corr="ggg", threads=threads)
	DDD = ours["ggg/d_DDD"]                                                 # (2 n_max + 1, nr, nr), n = -n_max..n_max
	p = d["pos"]
	cat = orpheus.ScalarTracerCatalog(p[:, 0], p[:, 1], np.ones(len(p)), weight=d["w"])
	nnn = orpheus.NNNCorrelation(min_sep=rb[0], max_sep=rb[-1], nbinsr=len(rb) - 1, nmaxs=n_max, tree_resos=[0],
								 nthreads=threads)
	t0 = time.time()
	nnn.process(cat)
	t_orph = time.time() - t0
	raw = np.squeeze(np.asarray(nnn.npcf_multipoles))
	# find the mode mapping (Orpheus may store n >= 0 only, or -n_max..n_max; possibly conjugated)
	cands = {}
	if raw.shape[0] == 2 * n_max + 1:
		cands = {"same": raw, "conj": np.conj(raw), "n -> -n": raw[::-1]}
		ref = DDD
	elif raw.shape[0] == n_max + 1:
		cands = {"same": raw, "conj": np.conj(raw)}
		ref = DDD[n_max:]
	best = min(((compare(ref, v)["max_rel_overall"], k) for k, v in cands.items()), default=(np.nan, "?"))
	row = dict(L=L, nbar=nbar, slab=t, xy_max=L - 2 * rb[-1], N=len(d["pos"]), dropped_edge_ties=n_drop, n_max=n_max,
			   orpheus_shape=list(raw.shape), mapping=best[1],
			   DDD=compare(ref, cands[best[1]]) if best[1] in cands else None,
			   seconds_measureia=t_ours, seconds_orpheus=t_orph, threads=threads)
	print(json.dumps(row, default=float), flush=True)
	save("ggg", row, DDD_measureia=DDD, orpheus_raw=raw)


STAGES = dict(gplus=stage_gplus, ggg=stage_ggg)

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
