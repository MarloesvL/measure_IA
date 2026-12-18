"""M4: known-answer toy catalogues for measure_3pcf (plans/3PCF_M4_DESIGN.md §4).

Planted triangles. A uniform Poisson background, plus N_t planted triangles. Each triangle has:
- a vertex v at a uniform position;
- legs a and b at projected distances r1, r2 (bin centres) and opening angle theta0 = phi_b - phi_a
  (counter-clockwise);
- a uniform random rotation about the line of sight, and every |dz| < pi_max / 2.

The background, v, a and b form the position sample. The shape sample is the background, with
random orientations, plus the vertices v. Each v has distortion e0, and its major axis sits at an
angle delta from the bisector of its own two legs.

Everything outside a triangle is uncorrelated with it: other triangles, the background, the
background shapes. In expectation, the connected estimators therefore keep exactly the triplets
inside each triangle. The planted pairs carry a two-point signal; for ggg it is removed by DDR, DRD
and RDD, and for gg+ by SRD and SDR.

  ggg:  E[zeta_n] = Z_n / Q,
        Z_n = sum over triangles, vertices and ordered leg pairs (in bins, |dz| < pi_max) of
        w_v w_j w_k e^{-i n theta}, and Q = W_D nbar^2 V_cyl(r1) V_cyl(r2).
  gg+:  E[Gamma_n] = S_n / (2R RRR_0),
        S_n = sum over triangles of w_v w_a w_b e0 e^{2 i delta} [e^{-i n theta0} at (r1, r2)
        + e^{+i n theta0} at (r2, r1)].

The factor e0 e^{2 i delta} is e_+ - i e_x about the bisector, written straight from the convention
(plans/3PCF_M0_DERIVATION.md §1a: e_+ = e cos 2(zeta - beta) is radial positive, and
e_+ - i e_x = e e^{2 i (beta - zeta)}). Also R = <w (1 - e^2/2)> / <w> over the shape sample, and
RRR_0 = W_S nbar^2 V1 V2.

The expectations are computed here from the planted geometry alone. They do not use the package's
kernel or the test reference. So the sign of theta, the e_+ - i e_x convention, 2R, the
normalisations and the connected subtraction are all tested end to end.

Per realisation (a new background and new triangles), the stage reports:
- the fitted complex amplitude A = <E, X> / <E, E> over every entry with E != 0 (expect 1);
- the same fit for wrong conventions: conjugate, theta reversed, sign flipped, 2R left out;
- the residual X - E over all entries, scored with the M3b statistics (z, sign-flip p).

Stage ``radial``: a qualitative example, Gamma_n of the radial-alignment mock with jackknife errors.

``python validation/run_3pcf_toys.py <planted|radial> [--quick] [--threads N]`` -> ``validation/3pcf_toys/``
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_3pcf_randoms import binning, zstats  # noqa: E402
from run_3pcf_treecorr import measureia_raw  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "3pcf_toys")
THREADS = max(1, (os.cpu_count() or 2) - 2)


def save(name, summary, **arrays):
	os.makedirs(OUT, exist_ok=True)
	if arrays:
		np.savez_compressed(os.path.join(OUT, name + ".npz"), **arrays)
	with open(os.path.join(OUT, name + ".json"), "w") as f:
		json.dump(summary, f, indent=1, default=float)
	print(name, json.dumps(summary, default=float), flush=True)


def cylinder_volumes(rb, pi_max):
	return np.pi * np.diff(rb ** 2) * 2 * pi_max


def planted_catalogue(L, nbar_bg, n_t, rb, i1, i2, theta0, pi_max, e0, delta, seed, weights="uniform"):
	"""Background + planted triangles; returns the measure_3pcf input dict and the triangles."""
	rng = np.random.default_rng(seed)
	n_bg = rng.poisson(nbar_bg * L ** 3)
	bg = rng.uniform(0, L, (n_bg, 3))
	c = np.sqrt(rb[:-1] * rb[1:])
	r1, r2 = c[i1], c[i2]
	v = rng.uniform(0, L, (n_t, 3))
	alpha = rng.uniform(0, 2 * np.pi, n_t)
	dz = rng.uniform(-pi_max / 4, pi_max / 4, (n_t, 2))                 # |dz| < pi_max / 2 between any two
	a = v + np.column_stack([r1 * np.cos(alpha), r1 * np.sin(alpha), dz[:, 0]])
	b = v + np.column_stack([r2 * np.cos(alpha + theta0), r2 * np.sin(alpha + theta0), dz[:, 1]])
	a, b = a % L, b % L
	# shapes: background random, vertices at delta from their own bisector
	e_bg = rng.uniform(0.05, 0.6, n_bg)
	beta_bg = rng.uniform(0, np.pi, n_bg)
	beta_v = alpha + theta0 / 2 + delta
	pos = np.vstack([bg, v, a, b])
	pos_s = np.vstack([bg, v])
	e = np.concatenate([e_bg, np.full(n_t, e0)])
	beta = np.concatenate([beta_bg, beta_v])
	if weights == "uniform":
		w, ws = np.ones(len(pos)), np.ones(len(pos_s))
	else:
		w = rng.uniform(0.5, 1.5, len(pos))
		ws = np.concatenate([w[:n_bg], w[n_bg:n_bg + n_t]])              # the same galaxies carry the same weight
	d = dict(pos=pos, w=w, pos_s=pos_s, ws=ws, axis=np.column_stack([np.cos(beta), np.sin(beta)]), e=e, L=L)
	tri = dict(v=v, a=a, b=b, wv=w[n_bg:n_bg + n_t], wa=w[n_bg + n_t:n_bg + 2 * n_t], wb=w[n_bg + 2 * n_t:])
	return d, tri


def expected_ggg(tri, L, rb, pi_max, n_max):
	"""Z_n of the triplets inside each planted triangle (every vertex, ordered leg pairs)."""
	ns = np.arange(-n_max, n_max + 1)
	nr = len(rb) - 1
	Z = np.zeros((len(ns), nr, nr), dtype=complex)
	P = [tri["v"], tri["a"], tri["b"]]
	W = [tri["wv"], tri["wa"], tri["wb"]]
	for iv in range(3):
		j, k = [x for x in range(3) if x != iv]
		legs = []
		for jj in (j, k):
			s = P[jj] - P[iv]
			s -= L * np.round(s / L)
			rp = np.hypot(s[:, 0], s[:, 1])
			ok = (rp >= rb[0]) & (rp < rb[-1]) & (np.abs(s[:, 2]) < pi_max)
			legs.append((np.clip(np.searchsorted(rb, rp, side="right") - 1, 0, nr - 1), np.arctan2(s[:, 1], s[:, 0]), ok))
		for (bj, phj, okj, wj), (bk, phk, okk, wk) in (((*legs[0], W[j]), (*legs[1], W[k])),
													   ((*legs[1], W[k]), (*legs[0], W[j]))):
			m = okj & okk
			val = (W[iv] * wj * wk)[m][None, :] * np.exp(-1j * ns[:, None] * (phk - phj)[m][None, :])
			for n_i in range(len(ns)):
				np.add.at(Z[n_i], (bj[m], bk[m]), val[n_i])
	return Z


def expected_gplus_numerator(tri, i1, i2, theta0, e0, delta, n_max, nr):
	ns = np.arange(-n_max, n_max + 1)
	S = np.zeros((len(ns), nr, nr), dtype=complex)
	amp = (tri["wv"] * tri["wa"] * tri["wb"]).sum() * e0 * np.exp(2j * delta)
	S[:, i1, i2] += amp * np.exp(-1j * ns * theta0)
	S[:, i2, i1] += amp * np.exp(+1j * ns * theta0)
	return S


def fit_amplitude(E, X):
	m = np.abs(E) > 0
	return complex(np.vdot(E[m], X[m]) / np.vdot(E[m], E[m]))


def stage_planted(quick, threads):
	L, nbar_bg, pi_max, n_max = 205.0, 3e-3, 20.0, 20
	rb = binning("B10", L)
	i1, i2, theta0, e0, delta = 5, 6, 2.2, 0.4, 0.3
	n_t, n_real = 2000, 40
	if quick:
		L, nbar_bg, n_t, n_real, n_max = 100.0, 3e-3, 300, 3, 6
		rb = np.geomspace(0.5, 8.0, 7)
		i1, i2 = 3, 4
	rows = {}
	for iw, weights in enumerate(("uniform", "random")):
		A = {"ggg": [], "gg+": []}
		wrong = {"ggg": {"conj (theta reversed)": [], "sign": []},
				 "gg+": {"conj": [], "theta reversed": [], "sign": [], "no 2R": [], "x sign (e+ + i ex)": []}}
		res = {"ggg": [], "gg+": []}
		for k in range(n_real):
			d, tri = planted_catalogue(L, nbar_bg, n_t, rb, i1, i2, theta0, pi_max, e0, delta, seed=500 + 1000 * iw + k,
									   weights=weights)
			out, secs = measureia_raw(d, rb, pi_max, n_max, corr="both", threads=threads, responsivity=True)
			W_D, W_S = d["w"].sum(), d["ws"].sum()
			nbar = W_D / L ** 3
			V = cylinder_volumes(rb, pi_max)
			Q = W_D * nbar ** 2 * np.outer(V, V)
			RRR0 = W_S * nbar ** 2 * np.outer(V, V)
			twoR = 2 * np.sum(d["ws"] * (1 - d["e"] ** 2 / 2)) / W_S
			E_ggg = expected_ggg(tri, L, rb, pi_max, n_max) / Q[None]
			S = expected_gplus_numerator(tri, i1, i2, theta0, e0, delta, n_max, len(rb) - 1)
			E_gp = S / (twoR * RRR0[None])
			ns = np.arange(-n_max, n_max + 1)
			X = {"ggg": out["ggg/d"], "gg+": out["gg_plus/d"]}
			for stat, E in (("ggg", E_ggg), ("gg+", E_gp)):
				A[stat].append(fit_amplitude(E, X[stat]))
				res[stat].append(X[stat] - E)
			wrong["ggg"]["conj (theta reversed)"].append(fit_amplitude(np.conj(E_ggg), X["ggg"]))
			wrong["ggg"]["sign"].append(fit_amplitude(-E_ggg, X["ggg"]))
			wrong["gg+"]["conj"].append(fit_amplitude(np.conj(E_gp), X["gg+"]))
			wrong["gg+"]["theta reversed"].append(fit_amplitude(E_gp[::-1], X["gg+"]))
			wrong["gg+"]["sign"].append(fit_amplitude(-E_gp, X["gg+"]))
			wrong["gg+"]["no 2R"].append(fit_amplitude(E_gp * twoR, X["gg+"]))
			Sx = expected_gplus_numerator(tri, i1, i2, theta0, e0, -delta, n_max, len(rb) - 1)
			wrong["gg+"]["x sign (e+ + i ex)"].append(fit_amplitude(Sx / (twoR * RRR0[None]), X["gg+"]))
			print(f"  {weights} realisation {k}: A_ggg {A['ggg'][-1]:.4f}  A_gg+ {A['gg+'][-1]:.4f}  ({secs:.0f} s)",
				  flush=True)
		row = dict(n_real=n_real, N_bg=len(d["pos"]) - 3 * n_t, n_t=n_t, r_bins=list(rb), legs=[i1, i2], theta0=theta0,
				   e0=e0, delta=delta, pi_max=pi_max, n_max=n_max, L=L)
		for stat in ("ggg", "gg+"):
			a = np.array(A[stat])
			row[stat] = dict(
				A_mean=[float(a.real.mean()), float(a.imag.mean())],
				A_err=[float(a.real.std(ddof=1) / np.sqrt(n_real)), float(a.imag.std(ddof=1) / np.sqrt(n_real))],
				A_per_realisation=[[float(x.real), float(x.imag)] for x in a],
				wrong_conventions={kk: [float(np.mean(v).real), float(np.mean(v).imag)] for kk, v in wrong[stat].items()},
				residual=zstats(np.array(res[stat])))
		rows[weights] = row
		save(f"planted_{weights}", row, **{f"resid_{s.replace('+', 'p')}": np.array(r) for s, r in res.items()})
	save("planted", rows)


def stage_radial(quick, threads):
	"""Qualitative example: Gamma_n of the radial-alignment mock with jackknife errors (27 sub-boxes).
	Satellites point at their central, and the other satellites sit around that central too, so the
	bisector of a satellite's two legs usually lies near the radial direction: Re Gamma_0 > 0
	(radial positive) at satellite scales. Reported per r1 = r2 bin, with the full-sample value as
	the estimate and the jackknife std as its error."""
	import h5py
	from measureia import MeasureIABox
	from run_3pcf_randoms import make_data
	L, nbar, pi_max, n_max, num_jk = 205.0, 3e-3, 20.0, 8, 27
	if quick:
		nbar, n_max = 1e-3, 4
	rb = binning("B10", L)
	d = make_data(L, nbar, seed=131, shapes="subset", weights="uniform")
	q = np.sqrt((1 - d["e"]) / (1 + d["e"]))
	cat = {"Position": d["pos"], "Position_shape_sample": d["pos_s"], "Axis_Direction": d["axis"], "q": q, "LOS": 2}
	path = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"m4_radial_{os.getpid()}.hdf5")
	if os.path.exists(path):
		os.remove(path)
	obj = MeasureIABox(cat, path, boxsize=L, separation_limits=[rb[0], rb[-1]], num_bins_r=len(rb) - 1,
					   num_bins_pi=8, pi_max=pi_max, num_nodes=threads)
	obj.measure_3pcf("d", "gg+", n_max=n_max, num_jk=num_jk, temp_file_path=os.environ.get("TMPDIR", "/tmp"))
	out = {}
	with h5py.File(path, "r") as f:
		f.visititems(lambda name, o: out.__setitem__(name, o[()]) if isinstance(o, h5py.Dataset) else None)
	os.remove(path)
	G = out["3pcf/gg_plus/d"]
	jk_key = [k for k in out if k.startswith("3pcf/gg_plus/d_jackknife_") and "_cov" not in k][0]
	err = out[jk_key]
	ns = np.arange(-n_max, n_max + 1)
	rows = []
	for i in range(len(rb) - 1):
		g0, e0 = G[n_max, i, i], err[n_max, i, i]
		rows.append(dict(r_lo=rb[i], r_hi=rb[i + 1], re_Gamma0=g0.real, err_re=e0.real,
						 snr_re=g0.real / e0.real if e0.real > 0 else np.nan, im_Gamma0=g0.imag, err_im=e0.imag))
	# the parity-odd part (Im) should be consistent with zero
	z_im = (G.imag / np.where(err.imag > 0, err.imag, np.nan)).ravel()
	summ = dict(L=L, nbar=nbar, N=len(d["pos"]), N_shape=len(d["pos_s"]), n_max=n_max, num_jk=num_jk,
				diagonal_n0=rows, im_rms_z=float(np.sqrt(np.nanmean(z_im ** 2))),
				im_frac_abs_z_gt_3=float(np.nanmean(np.abs(z_im) > 3)))
	for r in rows:
		print(f"  r {r['r_lo']:.2f}-{r['r_hi']:.2f}: Re Gamma_0 = {r['re_Gamma0']:+.3e} +- {r['err_re']:.1e} "
			  f"({r['snr_re']:+.1f} sigma)", flush=True)
	save("radial", summ, Gamma=G, Gamma_err=err, n=ns)


STAGES = dict(planted=stage_planted, radial=stage_radial)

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
