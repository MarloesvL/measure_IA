import numpy as np
import h5py

from .write_data import write_dataset_hdf5, create_group_hdf5
from .measure_3d_box import Measure3DBox, shapes_mode_3d
from .measure_IA_base import PRODUCTS_3D, available_pairs


class Measure3DBoxJackknife(Measure3DBox):
	r"""Class that contains the methods for the 3D alignment statistics in a periodic box *with* delete-one
	sub-box jackknife realisations: $\xi_{gg}(r)$, $\xi_{ED}(r)$ ('g+'), $\xi_{EE}(r)$ ('++') and the pair means
	$ED(r)$, $EE(r)$. See ``MeasureIABox.measure_xi_3d`` for the definitions.

	The realisations use the union deletion of the other box jackknife backends: realisation k drops every
	pair with a member in sub-box k, so its sums are the full-sample sums minus the kernel's ``_jk[k]`` grids.
	Built on ``Measure3DBox`` for the counting, reduction and multiprocessing helpers.

	Methods
	-------
	_measure_xi_r_3d_box_jk_brute(), _measure_xi_r_3d_box_jk_tree(), _measure_xi_r_3d_box_jk_batch(),
	_measure_xi_r_3d_box_jk_multiprocessing()
		The 3D shape statistics and their realisations, with 1 CPU (no tree / KDTree) or >1 CPUs.
	_count_pairs_xi_r_3d_box_jk_brute(), _count_pairs_xi_r_3d_box_jk_tree(), _count_pairs_xi_r_3d_box_jk_batch(),
	_count_pairs_xi_r_3d_box_jk_multiprocessing()
		DD-only twins for corr_type='gg'.
	_apply_box_jk_edge_correction_3d()
		Replace the realisations' random terms by the edge-corrected ones.

	Notes
	-----
	Without the edge correction a realisation's RR is the analytic shell count in the volume V (1 - 1/N_jk)
	with the retained weight sums, as for the projected statistics; ``measure_xi_3d`` then applies
	``_apply_box_jk_edge_correction_3d`` unless ``jk_edge_correction=False``.

	"""

	# ------------------------------------------------------------------ shared pieces

	def _get_RR_3d_jk(self, num_box):
		"""Uncorrected per-realisation RR: the shell count in V (1 - 1/N_jk) with each realisation's retained
		weight sums and overlap (set by ``_get_jackknife_region_indices``)."""
		volume_jk = self.boxsize ** 3 * (num_box - 1) / num_box
		return np.array([[
			self.get_random_pairs_r_mur(self.r_bins[i + 1], self.r_bins[i], 1.0, -1.0, volume_jk, "cross",
										self.sum_w_position_jk[k], self.sum_w_shape_jk[k],
										self.num_overlap - self.overlap_jk_counts[k])
			for i in range(self.num_bins_r)] for k in range(num_box)])

	def _write_or_return_3d_jk(self, corr_type, grids, dataset_name, jk_group_name, num_box, return_output):
		"""Write the full-sample groups and, under ``jk_group_name``, every realisation (or return both)."""
		full = self._write_or_return_3d(corr_type, grids, dataset_name, "", return_output=True)
		RR_jk = self._get_RR_3d_jk(num_box)
		realisations = []
		for k in range(num_box):
			DD_k = grids.DD[:, 0] - grids.DD_jk[k, :, 0]
			ED_k = grids.ED_D[:, 0] - grids.ED_D_jk[k, :, 0] if grids.ED_D is not None else None
			EE_k = grids.EE[:, 0] - grids.EE_jk[k, :, 0] if grids.EE is not None else None
			realisations.append(self._reduce_3d(corr_type, DD_k, ED_k, EE_k, RR_jk[k]))
		if (self.output_file_name is not None) and not return_output:
			with h5py.File(self.output_file_name, "a") as output_file:
				for group_name in PRODUCTS_3D[corr_type]:
					group = create_group_hdf5(output_file, f"{self.snap_group}/{group_name}/")
					for suffix, arr in full[group_name].items():
						write_dataset_hdf5(group, dataset_name + suffix, data=arr)
					group = create_group_hdf5(output_file, f"{self.snap_group}/{group_name}/{jk_group_name}")
					for k, products in enumerate(realisations):
						for suffix, arr in products[group_name].items():
							write_dataset_hdf5(group, f"{dataset_name}_{k}{suffix}", data=arr)
			return
		return full, realisations

	# ------------------------------------------------------------------ shape statistics

	def _measure_xi_r_3d_box_jk_brute(self, dataset_name, L_subboxes, masks=None, return_output=False,
									  jk_group_name=""):
		r"""Measures the 3D shape statistics of ``self._corr_type_3d`` and their L_subboxes^3 jackknife
		realisations. Uses 1 CPU and no tree.

		Parameters
		----------
		dataset_name : str
			Name of the dataset in the output file.
		L_subboxes : int
			Number of sub-boxes on one side of the box. L_subboxes^3 is the number of jackknife realisations.
		masks : dict or NoneType, optional
			Masks in the same form as the data dictionary. As in the other box jackknife backends, a given
			mask dictionary is indexed directly, so it must hold every key it is used for.
		return_output : bool, optional
			If True, (full-sample products, list of per-realisation products) is returned instead of written.
		jk_group_name : str, optional
			Group in the output file (hdf5) where the jackknife realisations are stored.

		Returns
		-------
		tuple or NoneType
			(full, realisations) if the output is returned, otherwise None.
		"""
		corr_type = self._corr_type_3d
		grids = self._single_process_3d(shapes_mode_3d(corr_type), "brute", masks, L_subboxes)
		return self._write_or_return_3d_jk(corr_type, grids, dataset_name, jk_group_name, L_subboxes ** 3,
										   return_output)

	def _measure_xi_r_3d_box_jk_tree(self, dataset_name, L_subboxes, masks=None, return_output=False,
									 jk_group_name=""):
		r"""As ``_measure_xi_r_3d_box_jk_brute``, using a KDTree. Uses 1 CPU."""
		corr_type = self._corr_type_3d
		grids = self._single_process_3d(shapes_mode_3d(corr_type), "tree", masks, L_subboxes)
		return self._write_or_return_3d_jk(corr_type, grids, dataset_name, jk_group_name, L_subboxes ** 3,
										   return_output)

	def _measure_xi_r_3d_box_jk_batch(self, i):
		r"""Shape-statistics jackknife batch worker. Support function for
		_measure_xi_r_3d_box_jk_multiprocessing()."""
		return self._batch_3d(i, shapes_mode_3d(self._corr_type_3d))

	def _measure_xi_r_3d_box_jk_multiprocessing(self, dataset_name, L_subboxes, temp_file_path, masks=None,
												return_output=False, jk_group_name="", chunk_size=1000,
												num_nodes=1):
		r"""As ``_measure_xi_r_3d_box_jk_brute``, using a KDTree and ``num_nodes`` CPUs."""
		corr_type = self._corr_type_3d
		grids = self._multiprocessing_3d(shapes_mode_3d(corr_type), dataset_name, temp_file_path, masks,
										 chunk_size, num_nodes, self._measure_xi_r_3d_box_jk_batch, L_subboxes)
		return self._write_or_return_3d_jk(corr_type, grids, dataset_name, jk_group_name, L_subboxes ** 3,
										   return_output)

	# ------------------------------------------------------------------ DD only ('gg')

	def _count_pairs_xi_r_3d_box_jk_brute(self, dataset_name, L_subboxes, masks=None, return_output=False,
										  jk_group_name=""):
		r"""$\xi_{gg}(r)$ and its jackknife realisations: the DD-only twin of _measure_xi_r_3d_box_jk_brute for
		corr_type='gg'. Uses 1 CPU and no tree."""
		grids = self._single_process_3d(False, "brute", masks, L_subboxes)
		return self._write_or_return_3d_jk("gg", grids, dataset_name, jk_group_name, L_subboxes ** 3,
										   return_output)

	def _count_pairs_xi_r_3d_box_jk_tree(self, dataset_name, L_subboxes, masks=None, return_output=False,
										 jk_group_name=""):
		r"""As ``_count_pairs_xi_r_3d_box_jk_brute``, using a KDTree. Uses 1 CPU."""
		grids = self._single_process_3d(False, "tree", masks, L_subboxes)
		return self._write_or_return_3d_jk("gg", grids, dataset_name, jk_group_name, L_subboxes ** 3,
										   return_output)

	def _count_pairs_xi_r_3d_box_jk_batch(self, i):
		r"""DD-only jackknife batch worker. Support function for _count_pairs_xi_r_3d_box_jk_multiprocessing()."""
		return self._batch_3d(i, False)

	def _count_pairs_xi_r_3d_box_jk_multiprocessing(self, dataset_name, L_subboxes, temp_file_path, masks=None,
													return_output=False, jk_group_name="", chunk_size=1000,
													num_nodes=1):
		r"""As ``_count_pairs_xi_r_3d_box_jk_brute``, using a KDTree and ``num_nodes`` CPUs."""
		grids = self._multiprocessing_3d(False, dataset_name, temp_file_path, masks, chunk_size, num_nodes,
										 self._count_pairs_xi_r_3d_box_jk_batch, L_subboxes)
		return self._write_or_return_3d_jk("gg", grids, dataset_name, jk_group_name, L_subboxes ** 3,
										   return_output)

	# ------------------------------------------------------------------ edge correction

	def _apply_box_jk_edge_correction_3d(self, dataset_name, jk_group_name, L_subboxes, corr_type, masks=None):
		r"""Replaces the RR-normalised jackknife realisations written by the backends with the edge-corrected
		estimators, using analytic (infinite-randoms) per-realisation random terms (``box_jk_analytic``, with
		the full spherical shell as the bin: r-mu binning with a single mu bin [-1, 1]):

		.. math:: \xi_{gg,k} = (DD_k - RD_k - SR_k + RR_k) / RR_k, \qquad
				  \xi_{ED,k} = (S_{ED}D_k - S_{ED}R_k) / RR_k, \qquad
				  \xi_{EE,k} = S_{EE}S_k / RR_k

		with RR_k the exact union RR. Around a shape galaxy next to the removed sub-box the retained randoms no
		longer fill the shell, so they no longer average (a.r)^2 - 1/3 to zero: S_ED R_k is minus the integral
		over the removed part of the shell (``box_jk_analytic.analytic_ed_terms``). It vanishes for the full
		sample. Random points carry no shape, so the EE numerator has no random term.
		``_{k}_RR`` becomes the exact union RR_k, and ``_{k}_RD``, ``_{k}_SR`` (gg) and ``_{k}_SR`` (g+,
		S_ED R_k) are added. The pair-mean ED / EE realisations involve no randoms and are not touched, nor is
		the full-sample measurement.

		Parameters
		----------
		dataset_name : str
			Name of the dataset in the output file.
		jk_group_name : str
			Group in the output file where the jackknife realisations are stored.
		L_subboxes : int
			Number of sub-boxes on one side of the box.
		corr_type : str
			The corr_type of the measurement.
		masks : dict or NoneType, optional
			The masks used for the pair counts.
		"""
		from . import box_jk_analytic, pair_kernel
		num_box = L_subboxes ** 3
		groups = [g for g in PRODUCTS_3D[corr_type] if g in ("3d/xi_gg", "3d/xi_g_plus", "3d/xi_plus_plus")]
		if not groups:
			return
		paths = {g: f"{self.snap_group}/{g}/{jk_group_name}" for g in groups}
		jk_pos, jk_shape = self._get_jackknife_region_indices(masks, L_subboxes)
		num_pairs = np.array([available_pairs(self.sum_w_position_jk[k], self.sum_w_shape_jk[k],
											  self.num_overlap - self.overlap_jk_counts[k], "cross")
							  for k in range(num_box)])[:, None]
		# a full spherical shell is an r-mu bin with mu in [-1, 1], and isotropic, so which axis plays the
		# "line of sight" in box_jk_analytic does not matter: the coordinates are passed as they are, and the
		# sub-box labels of _get_jackknife_region_indices (ix L^2 + iy L + iz) are already its numbering
		geometry = dict(boxsize=self.boxsize, r_bins=self.r_bins, bins2=np.array([-1.0, 1.0]), binning="rmu",
						rp_cut=0.0)
		RR_jk = num_pairs * box_jk_analytic.exact_union_rr(L_subboxes, **geometry)[None, :, 0]
		RR_jk_denom = RR_jk.copy()  # guard against empty realisations/bins, as the backends do
		RR_jk_denom[RR_jk_denom == 0] = 1

		need_ed = "3d/xi_g_plus" in groups
		if "3d/xi_gg" in groups or need_ed:
			sample_set = pair_kernel.prepare_box_samples(
				self.data, masks, self.Num_position, self.Num_shape, shapes="3d" if need_ed else False,
				ellipticity="distortion", base=self, require_full_masks=True)
		if need_ed:
			EDR = box_jk_analytic.analytic_ed_terms(
				sample_set.pos_shape, sample_set.axis_direction, jk_shape, L_subboxes,
				weight_shape=sample_set.weight_shape, num_nodes=self.num_nodes, boxsize=self.boxsize,
				r_bins=self.r_bins)
		if "3d/xi_gg" in groups:
			zeros = np.zeros(len(sample_set.pos_shape))
			DR, RD, _ = box_jk_analytic.analytic_dr_terms(
				sample_set.pos, sample_set.pos_shape, zeros, zeros, jk_pos, jk_shape, L_subboxes,
				weight=sample_set.weight, weight_shape=sample_set.weight_shape, num_nodes=self.num_nodes,
				**geometry)

		with h5py.File(self.output_file_name, "a") as output_file:
			if "3d/xi_gg" in groups:
				group = output_file[paths["3d/xi_gg"]]
				for k in range(num_box):
					DD_k = group[f"{dataset_name}_{k}_DD"][:]
					RD_k, SR_k = num_pairs[k] * DR[k, :, 0], num_pairs[k] * RD[k, :, 0]
					write_dataset_hdf5(group, f"{dataset_name}_{k}",
									   data=(DD_k - RD_k - SR_k + RR_jk[k]) / RR_jk_denom[k])
					write_dataset_hdf5(group, f"{dataset_name}_{k}_RR", data=RR_jk[k])
					write_dataset_hdf5(group, f"{dataset_name}_{k}_RD", data=RD_k)
					write_dataset_hdf5(group, f"{dataset_name}_{k}_SR", data=SR_k)
			if need_ed:
				group = output_file[paths["3d/xi_g_plus"]]
				for k in range(num_box):
					SD_k = group[f"{dataset_name}_{k}_SD"][:]
					SR_k = num_pairs[k] * EDR[k]
					write_dataset_hdf5(group, f"{dataset_name}_{k}", data=(SD_k - SR_k) / RR_jk_denom[k])
					write_dataset_hdf5(group, f"{dataset_name}_{k}_RR", data=RR_jk[k])
					write_dataset_hdf5(group, f"{dataset_name}_{k}_SR", data=SR_k)
			if "3d/xi_plus_plus" in groups:
				group = output_file[paths["3d/xi_plus_plus"]]
				for k in range(num_box):
					S_k = group[f"{dataset_name}_{k}_SS"][:]
					write_dataset_hdf5(group, f"{dataset_name}_{k}", data=S_k / RR_jk_denom[k])
					write_dataset_hdf5(group, f"{dataset_name}_{k}_RR", data=RR_jk[k])
		return


if __name__ == "__main__":
	pass
