"""Explicit-random sums for validating the analytic random terms of the projected 3PCF (M3b).

Written independently of ``measureia.triplet_kernel`` (own neighbour search, binning, multipole
sums and self-term handling), so the comparisons in ``run_3pcf_randoms.py`` do not check the
package against itself. Conventions as in ``plans/3PCF_PLAN.md`` §2: legs at projected separation
r in ``r_bins`` and ``-pi_max <= Pi < pi_max`` with ``Pi = vertex - leg`` along the line of sight
(axis 2), position angle phi of ``leg - vertex``, and

    gg+ : Z_n = sum_i f_i W^A_{n-1}(i, r1) W^B_{-n-1}(i, r2),   f_i = w_i eps_i
    ggg : Z_n = sum_i f_i W^A_{n}(i, r1)   W^B_{-n}(i, r2),     f_i = w_i

with ``W^X_m(i, r) = sum_{j in X, r} w_j e^{i m phi_j}``. When leg catalogues A and B are the same
catalogue the j = k terms are removed.

Work is split over vertex chunks and run in a process pool; each worker builds its own trees.
"""

import os
from multiprocessing import get_context

import numpy as np
from scipy.spatial import cKDTree

_G = {}


def _init(vpos, vfac, legs, L, r_bins, pi_max, n_max, spin2, same):
	_G.update(vpos=vpos, vfac=vfac, L=L, r_bins=r_bins, pi_max=pi_max, n_max=n_max, spin2=spin2, same=same,
			  legs=[(p, w, cKDTree(p % L, boxsize=L)) for p, w in legs])


def _legs(vc, p, w, tree):
	L, r_bins, pi_max = _G["L"], _G["r_bins"], _G["pi_max"]
	sub = cKDTree(vc % L, boxsize=L)
	m = sub.sparse_distance_matrix(tree, max(r_bins[-1], pi_max), p=np.inf, output_type="ndarray")
	iv, j = m["i"], m["j"]
	d = p[j] - vc[iv]                                             # leg - vertex
	d -= L * np.round(d / L)
	rp = np.hypot(d[:, 0], d[:, 1])
	Pi = -d[:, 2]                                                 # vertex - leg
	keep = (rp >= r_bins[0]) & (rp < r_bins[-1]) & (Pi >= -pi_max) & (Pi < pi_max)
	iv, j, d, rp = iv[keep], j[keep], d[keep], rp[keep]
	rb = np.minimum(np.searchsorted(r_bins, rp, side="right") - 1, len(r_bins) - 2)
	return iv, rb, (d[:, 0] + 1j * d[:, 1]) / rp, w[j]


def _wsums(nv, nr, iv, rb, u, w, ms):
	cell = iv * nr + rb
	out = {}
	for m in ms:
		z = w * u ** m if m >= 0 else w * np.conj(u) ** (-m)
		out[m] = (np.bincount(cell, z.real, nv * nr) + 1j * np.bincount(cell, z.imag, nv * nr)).reshape(nv, nr)
	return out


def _chunk(bounds):
	i0, i1 = bounds
	vc = _G["vpos"][i0:i1]
	f = _G["vfac"][i0:i1]
	nr = len(_G["r_bins"]) - 1
	n_max, spin2, same = _G["n_max"], _G["spin2"], _G["same"]
	ns = np.arange(-n_max, n_max + 1)
	pairs = [(n - 1, -n - 1) if spin2 else (n, -n) for n in ns]
	ms_a = sorted({a for a, _ in pairs})
	ms_c = sorted({c for _, c in pairs} | {-2 if spin2 else 0})
	legA = _legs(vc, *_G["legs"][0])
	WA = _wsums(len(vc), nr, *legA, ms_a)
	if same:
		WB = _wsums(len(vc), nr, *legA, ms_c)
	else:
		WB = _wsums(len(vc), nr, *_legs(vc, *_G["legs"][1]), ms_c)
	Z = np.empty((len(ns), nr, nr), dtype=complex)
	for t, (a, c) in enumerate(pairs):
		Z[t] = (f[:, None] * WA[a]).T @ WB[c]
	two = (f[:, None] * (WB[-2] if spin2 else WB[0])).sum(0)
	if same:                                                      # remove j = k
		iv, rb, u, w = legA
		z = w ** 2 * (np.conj(u) ** 2 if spin2 else 1.0)
		cell = iv * nr + rb
		S = (np.bincount(cell, np.real(z), len(vc) * nr) + 1j * np.bincount(cell, np.imag(z), len(vc) * nr)
			 ).reshape(len(vc), nr)
		d = np.arange(nr)
		Z[:, d, d] -= (f[:, None] * S).sum(0)[None, :]
	return Z, two


def explicit_multipoles(vpos, vfac, legA, legB=None, *, L, r_bins, pi_max, n_max, spin2, chunk=1000,
						workers=None):
	"""``Z_n`` (2 n_max + 1, nr, nr) and the 2-point sum ``sum_i f_i W^B_{-2 or 0}(i, r)`` (nr,).

	``legA``/``legB`` are (positions, weights); ``legB=None`` means the same catalogue as A (j = k
	removed). ``vfac`` is the complex vertex factor (w eps for gg+, w for ggg)."""
	r_bins = np.asarray(r_bins, dtype=float)
	same = legB is None
	legs = [legA] if same else [legA, legB]
	bounds = [(i, min(i + chunk, len(vpos))) for i in range(0, len(vpos), chunk)]
	workers = workers or max(1, (os.cpu_count() or 2) - 2)
	args = (np.asarray(vpos, float), np.asarray(vfac, complex),
			[(np.asarray(p, float), np.asarray(w, float)) for p, w in legs], float(L), r_bins, float(pi_max),
			int(n_max), bool(spin2), same)
	nr = len(r_bins) - 1
	Z = np.zeros((2 * n_max + 1, nr, nr), dtype=complex)
	two = np.zeros(nr, dtype=complex)
	if workers == 1:
		_init(*args)
		results = map(_chunk, bounds)
		for z, t in results:
			Z += z
			two += t
		return Z, two
	with get_context("spawn").Pool(workers, initializer=_init, initargs=args) as pool:
		for z, t in pool.imap_unordered(_chunk, bounds):
			Z += z
			two += t
	return Z, two


def gaussian_cox_box(L, nbar, rng, n_grid=128, sigma=0.4, slope=-2.0, k_cut=None):
	"""Poisson points of intensity nbar (1 + delta_G) on a periodic grid (uniform within each cell):
	a Cox process with a Gaussian intensity has no connected 3-point function. delta_G has a power-law
	spectrum P(k) ~ k^slope (cut at k_cut) scaled to rms ``sigma``; the rare cells with
	1 + delta_G < 0 are set to 0 (negligible for sigma <= 0.4: P(delta < -1) ~ 1e-3)."""
	k = 2 * np.pi * np.fft.fftfreq(n_grid, d=L / n_grid)
	kk = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :n_grid // 2 + 1] ** 2)
	amp = np.zeros_like(kk)
	amp[kk > 0] = kk[kk > 0] ** (slope / 2)
	if k_cut is not None:
		amp *= np.exp(-(kk / k_cut) ** 2)
	field = np.fft.irfftn(amp * (rng.normal(size=kk.shape) + 1j * rng.normal(size=kk.shape)), s=(n_grid,) * 3)
	field *= sigma / field.std()
	lam = np.clip(1 + field, 0, None) * nbar * (L / n_grid) ** 3
	counts = rng.poisson(lam).ravel()
	cells = np.repeat(np.arange(counts.size), counts)
	ijk = np.column_stack(np.unravel_index(cells, (n_grid,) * 3))
	return (ijk + rng.uniform(size=ijk.shape)) * (L / n_grid)
