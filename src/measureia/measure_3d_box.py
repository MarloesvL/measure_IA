import numpy as np
import h5py
import os
from multiprocessing import shared_memory

from . import worker_pool
from scipy.spatial import KDTree
from .write_data import write_dataset_hdf5, create_group_hdf5
from .measure_IA_base import MeasureIABase, PRODUCTS_3D
from .read_data import ReadData
from . import pair_kernel


def shapes_mode_3d(corr_type):
	"""The pair-kernel ``shapes`` mode a 3D corr_type needs: no shapes for 'gg', the ED sum
	for 'g+' / 'ED' / 'both', and the ED and EE sums for '++' / 'EE' / 'all'."""
	if corr_type == "gg":
		return False
	if corr_type in ("++", "EE", "all"):
		return "3d_both"
	return "3d"


class Measure3DBox(MeasureIABase, ReadData):
	r"""Class that contains the methods for the 3D alignment statistics in a periodic box, in bins of 3D
	separation r, without jackknife: $\xi_{gg}(r)$, $\xi_{ED}(r)$ ('g+'), $\xi_{EE}(r)$ ('++') and the pair
	means $ED(r)$ and $EE(r)$. See ``MeasureIABox.measure_xi_3d`` for the definitions.

	Methods
	-------
	_measure_xi_r_3d_box_brute()
		Measure the 3D shape statistics using 1 CPU, without a tree.
	_measure_xi_r_3d_box_tree()
		Measure the 3D shape statistics using 1 CPU and a KDTree.
	_measure_xi_r_3d_box_batch()
		Measure the 3D shape statistics for one batch of shape galaxies. Support function of
		_measure_xi_r_3d_box_multiprocessing().
	_measure_xi_r_3d_box_multiprocessing()
		Measure the 3D shape statistics using >1 CPUs.
	_count_pairs_xi_r_3d_box_brute(), _count_pairs_xi_r_3d_box_tree(), _count_pairs_xi_r_3d_box_batch(),
	_count_pairs_xi_r_3d_box_multiprocessing()
		DD-only twins of the above, for corr_type='gg'.

	Notes
	-----
	Inherits attributes from 'SimInfo', where 'boxsize', 'L_0p5' and 'snap_group' are used in this class.
	Inherits attributes from 'MeasureIABase', where 'data', 'output_file_name', 'Num_position', 'Num_shape',
	'r_min', 'r_max', 'num_bins_r' and 'r_bins' are used.
	The corr_type is read from ``self._corr_type_3d`` (set by ``measure_xi_3d``), so that the multiprocessing
	workers, which receive a pickled ``self``, see it too.

	"""

	def __init__(
			self,
			data,
			output_file_name,
			simulation=None,
			snapshot=None,
			separation_limits=[0.1, 20.0],
			num_bins_r=8,
			num_bins_pi=20,
			pi_max=None,
			boxsize=None,
			periodicity=True,
			binning="log",
	):
		"""
		The __init__ method of the Measure3DBox class.

		Notes
		-----
		Constructor parameters 'data', 'output_file_name', 'simulation', 'snapshot', 'separation_limits', 'num_bins_r',
		'num_bins_pi', 'pi_max', 'boxsize', 'periodicity' and 'binning' are passed to MeasureIABase.

		"""
		super().__init__(data, output_file_name, simulation, snapshot, separation_limits, num_bins_r, num_bins_pi,
						 pi_max, boxsize, periodicity, binning)
		return

	# ------------------------------------------------------------------ shared pieces

	def _get_RR_3d(self):
		r"""Analytic periodic-box RR of every 3D separation shell, (4 pi / 3)(r_2^3 - r_1^3) N_pairs / L^3, with
		the weighted pair count of ``available_pairs`` (self-pairs of the overlapping objects removed)."""
		L3 = self.boxsize ** 3
		return np.array([
			self.get_random_pairs_r_mur(self.r_bins[i + 1], self.r_bins[i], 1.0, -1.0, L3, "cross",
										self.sum_w_position, self.sum_w_shape, self.num_overlap)
			for i in range(self.num_bins_r)])

	def _r_bin_centres_3d(self):
		dsep = (self.r_bins[1:] - self.r_bins[:-1]) / 2.0
		return self.r_bins[:-1] + abs(dsep)  # middle of bins, as for the projected statistics

	@staticmethod
	def _safe_ratio_3d(num, den):
		"""num / den with empty bins (den == 0) set to 0, the package's convention for empty bins."""
		out = np.zeros_like(num, dtype=float)
		np.divide(num, den, out=out, where=den != 0)
		return out

	def _reduce_3d(self, corr_type, DD, ED_D, EE, RR):
		"""Every output group a 3D corr_type writes, as {group: {dataset suffix: array}}. The suffix ''
		is the statistic itself. The inputs are length-num_bins_r vectors (EE / ED_D may be None when the
		corr_type does not need them)."""
		r = self._r_bin_centres_3d()
		products = {}
		for group in PRODUCTS_3D[corr_type]:
			if group == "3d/xi_gg":
				xi = self._safe_ratio_3d(DD, RR) - 1.0
				xi[RR == 0] = 0.0
				products[group] = {"": xi, "_DD": DD, "_RR": RR, "_r": r}
			elif group == "3d/xi_g_plus":
				products[group] = {"": self._safe_ratio_3d(ED_D, RR), "_SD": ED_D, "_RR": RR, "_r": r}
			elif group == "3d/xi_plus_plus":
				products[group] = {"": self._safe_ratio_3d(EE, RR), "_SS": EE, "_RR": RR, "_r": r}
			elif group == "3d/ED":
				products[group] = {"": self._safe_ratio_3d(ED_D, DD), "_SD": ED_D, "_DD": DD, "_r": r}
			elif group == "3d/EE":
				products[group] = {"": self._safe_ratio_3d(EE, DD), "_SS": EE, "_DD": DD, "_r": r}
			else:  # pragma: no cover - PRODUCTS_3D and this reduction are kept in step
				raise ValueError(f"No reduction for 3D output group {group!r}.")
		return products

	def _write_or_return_3d(self, corr_type, grids, dataset_name, jk_group_name, return_output):
		"""Reduce the kernel grids, then write every group (or return them)."""
		DD = grids.DD[:, 0]
		ED_D = grids.ED_D[:, 0] if grids.ED_D is not None else None
		EE = grids.EE[:, 0] if grids.EE is not None else None
		RR = self._get_RR_3d()
		products = self._reduce_3d(corr_type, DD, ED_D, EE, RR)
		if (self.output_file_name is not None) and not return_output:
			with h5py.File(self.output_file_name, "a") as output_file:
				for group_name, datasets in products.items():
					group = create_group_hdf5(output_file, f"{self.snap_group}/{group_name}/{jk_group_name}")
					for suffix, arr in datasets.items():
						write_dataset_hdf5(group, dataset_name + suffix, data=arr)
			return
		return products

	def _prepare_3d(self, shapes, masks, L_subboxes=None):
		"""The masked sample set; with ``L_subboxes`` also its jackknife sub-box labels. The jackknife path
		indexes the masks directly (``require_full_masks``), as the other box jackknife backends do."""
		jk = L_subboxes is not None
		sample_set = pair_kernel.prepare_box_samples(
			self.data, masks, self.Num_position, self.Num_shape,
			shapes=shapes, ellipticity="distortion", base=self, require_full_masks=jk,
		)
		if jk:
			sample_set.jk_pos, sample_set.jk_shape = self._get_jackknife_region_indices(masks, L_subboxes)
		print(f"There are {len(sample_set.pos_shape)} galaxies in the shape sample and {len(sample_set.pos)} "
			  f"galaxies in the position sample.")
		return sample_set

	def _single_process_3d(self, shapes, backend, masks, L_subboxes=None):
		"""Prepare the masked samples and run the kernel in this process (with the union-deletion jackknife
		grids when ``L_subboxes`` is given)."""
		sample_set = self._prepare_3d(shapes, masks, L_subboxes)
		jk = L_subboxes is not None
		return pair_kernel.accumulate(sample_set, pair_kernel.BoxR(self), base=self, shapes=shapes,
									  chunk_axis="shape", chunk_size_outer=100, backend=backend,
									  jk=jk, num_box=L_subboxes ** 3 if jk else None)

	def _batch_3d(self, i, shapes):
		"""One batch of shape galaxies [i, i + chunk_size), read from shared memory; returns the kernel grids."""
		i2 = min(i + self.chunk_size, self.Num_shape_masked)
		shms = []
		shared_data = {}
		for name, shape, dtype in self.shm_infos:
			shm = shared_memory.SharedMemory(name=name)
			shared_data[name] = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
			shms.append(shm)
		axis = shared_data.get(f"axis3_{self.ID_shm}")
		jk_shape = shared_data.get(f"jk_shape3_{self.ID_shm}")
		jk = jk_shape is not None
		sample_set = pair_kernel.SampleSet(
			pos=shared_data[f"positions3_{self.ID_shm}"],
			pos_shape=shared_data[f"positions_shape3_{self.ID_shm}"][i:i2],
			weight=shared_data[f"weight3_{self.ID_shm}"],
			weight_shape=shared_data[f"weight_shape3_{self.ID_shm}"][i:i2],
			axis_direction=axis[i:i2] if axis is not None else None,
			# the density-sample axes are position-aligned, so they are passed whole
			axis_direction_pos=shared_data.get(f"axis3_pos_{self.ID_shm}"),
			# jackknife labels: position-aligned whole, shape-aligned sliced like the shapes
			jk_pos=shared_data.get(f"jk_pos3_{self.ID_shm}"),
			jk_shape=jk_shape[i:i2] if jk else None,
		)
		grids = pair_kernel.accumulate(sample_set, pair_kernel.BoxR(self), base=self, shapes=shapes,
									   chunk_axis="shape", chunk_size_outer=100, pos_tree=self.pos_tree,
									   jk=jk, num_box=self.num_box_3d if jk else None)
		for shm in shms:
			shm.close()
		# the grids are the kernel's own arrays, not views of the shared buffers
		return grids.DD, grids.ED_D, grids.EE, grids.DD_jk, grids.ED_D_jk, grids.EE_jk

	def _multiprocessing_3d(self, shapes, dataset_name, temp_file_path, masks, chunk_size, num_nodes, batch,
							L_subboxes=None):
		"""Prepare the samples, share them with ``num_nodes`` workers running ``batch`` over shape-sample
		chunks, and sum their grids (with the jackknife grids when ``L_subboxes`` is given). ``self.data`` is
		parked in a temporary HDF5 file while the workers run, as in the other box backends, so it is not
		pickled into every task."""
		sample_set = self._prepare_3d(shapes, masks, L_subboxes)
		jk = L_subboxes is not None
		self.num_box_3d = L_subboxes ** 3 if jk else None
		self.Num_position_masked = len(sample_set.pos)
		self.Num_shape_masked = len(sample_set.pos_shape)
		self.pos_tree = KDTree(pair_kernel.BoxR(self).tree_coords(sample_set.pos, None), boxsize=self.boxsize)
		self.chunk_size = chunk_size
		indices = np.arange(0, self.Num_shape_masked, chunk_size)
		if len(indices) == 0:  # empty (masked) shape sample: nothing to count
			nr = self.num_bins_r
			mode_ed, mode_ee = pair_kernel.mode_3d(shapes)
			jk_grid = (lambda on: np.zeros((self.num_box_3d, nr, 1)) if (jk and on) else None)
			return pair_kernel.Grids(DD=np.zeros((nr, 1)), ED_D=np.zeros((nr, 1)) if mode_ed else None,
									 EE=np.zeros((nr, 1)) if mode_ee else None, DD_jk=jk_grid(True),
									 ED_D_jk=jk_grid(mode_ed), EE_jk=jk_grid(mode_ee))

		figname_dataset_name = dataset_name.replace("/", "_").replace(".", "p")
		temp_name = f"r3d_{self.simname}_temp_data_{figname_dataset_name}"
		temp_path = f"{temp_file_path}/{temp_name}.hdf5"
		had_los = "LOS" in self.data
		LOS = self.data.get("LOS")
		keys = []
		with h5py.File(temp_path, "w") as file_temp:
			for k in self.data.keys():
				if k != "LOS":
					write_dataset_hdf5(file_temp, k, self.data[k])
					if masks is not None and k in masks:
						write_dataset_hdf5(file_temp, f"mask_{k}", masks[k])
					keys.append(k)
		mask_keys = [k for k in keys if masks is not None and k in masks]

		self.ID_shm = np.random.randint(100000)
		shared_data = {
			f"positions3_{self.ID_shm}": sample_set.pos,
			f"positions_shape3_{self.ID_shm}": sample_set.pos_shape,
			f"weight3_{self.ID_shm}": sample_set.weight,
			f"weight_shape3_{self.ID_shm}": sample_set.weight_shape,
		}
		if sample_set.axis_direction is not None:
			shared_data[f"axis3_{self.ID_shm}"] = sample_set.axis_direction
		if sample_set.axis_direction_pos is not None:
			shared_data[f"axis3_pos_{self.ID_shm}"] = sample_set.axis_direction_pos
		if jk:
			shared_data[f"jk_pos3_{self.ID_shm}"] = np.asarray(sample_set.jk_pos)
			shared_data[f"jk_shape3_{self.ID_shm}"] = np.asarray(sample_set.jk_shape)
		shm_blocks = []
		try:
			for k in shared_data.keys():
				try:
					old = shared_memory.SharedMemory(name=k)
					old.unlink()
				except FileNotFoundError:
					pass
			self.shm_infos = []
			for k, arr in shared_data.items():
				shm = shared_memory.SharedMemory(name=k, create=True, size=max(arr.nbytes, 1))
				shared_arr = np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm.buf)
				np.copyto(shared_arr, arr)
				shm_blocks.append(shm)
				self.shm_infos.append([k, arr.shape, arr.dtype])
			self.data = {}
			del shared_data, sample_set
			with worker_pool.active_pool(num_nodes) as p:
				result = p.map(batch, indices)
		finally:
			for shm in shm_blocks:
				shm.close()
				shm.unlink()
			# restore self.data (and the masks) from the temp file even if a worker failed
			if os.path.exists(temp_path):
				temp_data = ReadData(self.simname, temp_name, None, data_path=temp_file_path)
				self.data = {k: temp_data.read_cat(k) for k in keys}
				if had_los:
					self.data["LOS"] = LOS
				for k in mask_keys:
					masks[k] = temp_data.read_cat(f"mask_{k}")
				os.remove(temp_path)

		def total(j):
			return sum(res[j] for res in result) if result[0][j] is not None else None

		return pair_kernel.Grids(DD=total(0), ED_D=total(1), EE=total(2), DD_jk=total(3), ED_D_jk=total(4),
								 EE_jk=total(5))

	# ------------------------------------------------------------------ shape statistics

	def _measure_xi_r_3d_box_brute(self, dataset_name, masks=None, return_output=False, jk_group_name=""):
		r"""Measures the 3D shape statistics of ``self._corr_type_3d`` ('g+', '++', 'both', 'ED', 'EE' or
		'all') in bins of 3D separation. Uses 1 CPU and no tree.

		Parameters
		----------
		dataset_name : str
			Name of the dataset in the output file.
		masks : dict or NoneType, optional
			Dictionary with masks for the data to select only part of the data. Uses same keywords as data dictionary.
			Default value is None.
		return_output : bool, optional
			If True, the output will be returned instead of written to a file. Default value is False.
		jk_group_name : str, optional
			Group in output file (hdf5) where jackknife realisations are stored. Default value is "".

		Returns
		-------
		dict or NoneType
			{output group: {dataset suffix: array}} if the output is returned, otherwise None.
		"""
		corr_type = self._corr_type_3d
		grids = self._single_process_3d(shapes_mode_3d(corr_type), "brute", masks)
		return self._write_or_return_3d(corr_type, grids, dataset_name, jk_group_name, return_output)

	def _measure_xi_r_3d_box_tree(self, dataset_name, masks=None, return_output=False, jk_group_name=""):
		r"""As ``_measure_xi_r_3d_box_brute``, using a KDTree. Uses 1 CPU."""
		corr_type = self._corr_type_3d
		grids = self._single_process_3d(shapes_mode_3d(corr_type), "tree", masks)
		return self._write_or_return_3d(corr_type, grids, dataset_name, jk_group_name, return_output)

	def _measure_xi_r_3d_box_batch(self, i):
		r"""Shape-statistics batch worker: reads shared memory and runs the kernel (BoxR, the corr_type's 3D
		mode, the parent's shared position tree) on shape galaxies [i, i + chunk_size). Support function for
		_measure_xi_r_3d_box_multiprocessing()."""
		return self._batch_3d(i, shapes_mode_3d(self._corr_type_3d))

	def _measure_xi_r_3d_box_multiprocessing(self, dataset_name, temp_file_path, masks=None, return_output=False,
											 jk_group_name="", chunk_size=1000, num_nodes=1):
		r"""As ``_measure_xi_r_3d_box_brute``, using a KDTree and ``num_nodes`` CPUs.

		Parameters
		----------
		temp_file_path : str
			Folder where the data is temporarily stored while the workers run.
		chunk_size : int, optional
			Number of shape galaxies per task. Default is 1000.
		num_nodes : int, optional
			Number of CPUs. Default is 1.
		"""
		corr_type = self._corr_type_3d
		grids = self._multiprocessing_3d(shapes_mode_3d(corr_type), dataset_name, temp_file_path, masks,
										 chunk_size, num_nodes, self._measure_xi_r_3d_box_batch)
		return self._write_or_return_3d(corr_type, grids, dataset_name, jk_group_name, return_output)

	# ------------------------------------------------------------------ DD only ('gg')

	def _count_pairs_xi_r_3d_box_brute(self, dataset_name, masks=None, return_output=False, jk_group_name=""):
		r"""Measures $\xi_{gg}(r) = DD/RR - 1$ in bins of 3D separation: the DD-only twin of
		_measure_xi_r_3d_box_brute for corr_type='gg', which reads no shapes at all. Uses 1 CPU and no tree."""
		grids = self._single_process_3d(False, "brute", masks)
		return self._write_or_return_3d("gg", grids, dataset_name, jk_group_name, return_output)

	def _count_pairs_xi_r_3d_box_tree(self, dataset_name, masks=None, return_output=False, jk_group_name=""):
		r"""As ``_count_pairs_xi_r_3d_box_brute``, using a KDTree. Uses 1 CPU."""
		grids = self._single_process_3d(False, "tree", masks)
		return self._write_or_return_3d("gg", grids, dataset_name, jk_group_name, return_output)

	def _count_pairs_xi_r_3d_box_batch(self, i):
		r"""DD-only batch worker. Support function for _count_pairs_xi_r_3d_box_multiprocessing()."""
		return self._batch_3d(i, False)

	def _count_pairs_xi_r_3d_box_multiprocessing(self, dataset_name, temp_file_path, masks=None,
												 return_output=False, jk_group_name="", chunk_size=1000,
												 num_nodes=1):
		r"""As ``_count_pairs_xi_r_3d_box_brute``, using a KDTree and ``num_nodes`` CPUs."""
		grids = self._multiprocessing_3d(False, dataset_name, temp_file_path, masks, chunk_size, num_nodes,
										 self._count_pairs_xi_r_3d_box_batch)
		return self._write_or_return_3d("gg", grids, dataset_name, jk_group_name, return_output)


if __name__ == "__main__":
	pass
