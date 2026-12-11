"""Cross-validation of MeasureIABox.measure_xi_3d against halotools.

Runs both codes on the synthetic 3D radial-alignment mock (see
measureia.mocks.radial_alignment_box_mock_3d) and compares:

- ED(r), the pair-mean ellipticity-direction correlation, against halotools
  ed_3d: shape sample = satellites (sample1, with their 3D major axes),
  density sample = centrals + satellites (sample2).
- EE(r), the pair-mean ellipticity-ellipticity correlation, against halotools
  ee_3d on the same two samples, the density sample carrying its own axes
  (density_shapes=True).
- xi_gg(r) against halotools tpcf (cross term only, analytic randoms in the
  periodic box: the natural estimator DD / RR - 1).

ED and EE are compared both unweighted and with per-galaxy weights. The
definitions are identical (halotools: sum w_i w_j [(e_i.r_ij)^2] / sum w_i w_j
- 1/3, and likewise for EE), so the comparison is to float precision with no
conversion factor. The satellites are in both samples, so their self-pairs are
at zero separation and fall outside every bin in both codes. halotools
normalises RR by N_1 N_2 regardless of overlap, so measureia is run with
num_overlap=0 to state that convention explicitly (it changes RR only, not the
pair means).

When halotools is installed, its results are written to
reference_outputs/box_3d_halotools.hdf5 so the pytest layer can compare
measureia against them without halotools present. Running this script never
requires halotools: without it, only the measureia side is (re)computed and
compared against the committed reference file.
"""

import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measureia.mocks import radial_alignment_box_mock_3d

from measureia import MeasureIABox

# --- comparison configuration (must match the committed reference file) ---
R_LIMS = [0.3, 30.0]
NUM_BINS_R = 12
DATASET = "box_3d_mock"
WEIGHT_SEED = 7
REFERENCE_FILE = os.path.join(
	os.path.dirname(os.path.abspath(__file__)), "reference_outputs", "box_3d_halotools.hdf5")


def r_bins():
	return np.logspace(np.log10(R_LIMS[0]), np.log10(R_LIMS[1]), NUM_BINS_R + 1)


def weights(mock):
	"""Per-galaxy weights for the weighted comparison: (density sample, shape sample)."""
	rng = np.random.default_rng(WEIGHT_SEED)
	return rng.uniform(0.5, 1.5, len(mock["Position"])), rng.uniform(0.5, 1.5, len(mock["Position_shape_sample"]))


def run_measureia(mock, output_file, weighted=False):
	"""measure_xi_3d(corr_type='all') on the mock. Returns a dict of the 3D products."""
	data = {
		"Position": mock["Position"],
		"Position_shape_sample": mock["Position_shape_sample"],
		"Axis_Direction": mock["Axis_Direction"],
		"Axis_Direction_density_sample": mock["Axis_Direction_density_sample"],
	}
	if weighted:
		data["weight"], data["weight_shape_sample"] = weights(mock)
	ia = MeasureIABox(data, output_file, simulation=None, snapshot=None, separation_limits=R_LIMS,
					  num_bins_r=NUM_BINS_R, boxsize=mock["boxsize"], num_nodes=1, num_overlap=0)
	ia.measure_xi_3d(DATASET, "all", temp_file_path=False)
	out = {}
	with h5py.File(output_file, "r") as f:
		out["r"] = f[f"3d/ED/{DATASET}_r"][:]
		for key, group in (("ED", "ED"), ("EE", "EE"), ("xi_gg", "xi_gg"), ("xi_ED", "xi_g_plus"),
						   ("xi_EE", "xi_plus_plus")):
			out[key] = f[f"3d/{group}/{DATASET}"][:]
	return out


def run_halotools(mock, weighted=False):
	"""halotools ed_3d / ee_3d (and, unweighted, tpcf) on the same samples."""
	from halotools.mock_observables import tpcf
	from halotools.mock_observables.ia_correlations import ed_3d, ee_3d

	rb = r_bins()
	common = dict(period=mock["boxsize"], num_threads=1)
	if weighted:
		w_d, w_s = weights(mock)
		common.update(weights1=w_s, weights2=w_d)
	shapes, density = mock["Position_shape_sample"], mock["Position"]
	out = {
		"ED": ed_3d(shapes, mock["Axis_Direction"], density, rb, **common),
		"EE": ee_3d(shapes, mock["Axis_Direction"], density, mock["Axis_Direction_density_sample"], rb, **common),
	}
	if not weighted:
		out["xi_gg"] = tpcf(shapes, rb, sample2=density, period=mock["boxsize"], do_auto=False, do_cross=True,
							estimator="Natural", num_threads=1)
	return out


def main():
	mock = radial_alignment_box_mock_3d(density_shapes=True)
	scratch = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{DATASET}_tmp.hdf5")
	results = {}
	for weighted in (False, True):
		if os.path.exists(scratch):
			os.remove(scratch)
		results[weighted] = run_measureia(mock, scratch, weighted=weighted)
		os.remove(scratch)
	mia = results[False]
	print(f"r     = {mia['r']}")
	print(f"ED    = {mia['ED']}")
	print(f"EE    = {mia['EE']}")
	print(f"xi_gg = {mia['xi_gg']}")

	try:
		import halotools
		have_halotools = True
	except ImportError:
		have_halotools = False

	if have_halotools:
		ref = {False: run_halotools(mock), True: run_halotools(mock, weighted=True)}
		os.makedirs(os.path.dirname(REFERENCE_FILE), exist_ok=True)
		with h5py.File(REFERENCE_FILE, "w") as f:
			f.attrs["halotools_version"] = halotools.__version__
			f.attrs["mock_seed"] = mock["seed"]
			f.attrs["weight_seed"] = WEIGHT_SEED
			f["r_bins"] = r_bins()
			for weighted, prefix in ((False, ""), (True, "weighted_")):
				for key, arr in ref[weighted].items():
					f[prefix + key] = arr
		print(f"halotools {halotools.__version__} results written to {REFERENCE_FILE}")
	else:
		print("halotools not installed; comparing against committed reference outputs")
		if not os.path.exists(REFERENCE_FILE):
			print(f"No reference file at {REFERENCE_FILE} either: install halotools "
				  f"(optional extra: pip install measureia[validation]) and rerun to create it.")
			return
		with h5py.File(REFERENCE_FILE, "r") as f:
			ref = {False: {k: f[k][:] for k in ("ED", "EE", "xi_gg")},
				   True: {k: f["weighted_" + k][:] for k in ("ED", "EE")}}

	for weighted, label in ((False, "unweighted"), (True, "weighted")):
		print(f"\n--- {label} ---")
		for key in ref[weighted]:
			diff = np.max(np.abs(results[weighted][key] - ref[weighted][key]))
			print(f"{key:6s} max |measureia - halotools| = {diff:.3e}")
	print("\nxi_ED == ED (1 + xi_gg):", np.allclose(mia["xi_ED"], mia["ED"] * (1 + mia["xi_gg"]), rtol=1e-12))


if __name__ == "__main__":
	main()
