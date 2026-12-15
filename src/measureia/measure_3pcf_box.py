import os

import h5py
import numpy as np
from multiprocessing import shared_memory
from scipy.spatial import KDTree

from . import pair_kernel, threept_analytic, worker_pool
from .measure_IA_base import MeasureIABase, PRODUCTS_3PCF
from .read_data import ReadData
from .triplet_kernel import accumulate_triplets, TripletGrids
from .write_data import write_dataset_hdf5, create_group_hdf5


class Measure3PCFBox(MeasureIABase, ReadData):
	r"""Class that contains the methods for the projected three-point correlations of a periodic box, without
	jackknife: the position-position-shape $\Gamma_{gg+}$ (shape at the vertex) and the position-only
	$\zeta_{ggg}$, as multipoles in the angle between the two legs. See ``MeasureIABox.measure_3pcf`` for the
	definitions and ``plans/3PCF_PLAN.md`` for the design.

	Methods
	-------
	_measure_3pcf_box_brute()
		Measure the 3PCF using 1 CPU, without a tree.
	_measure_3pcf_box_tree()
		Measure the 3PCF using 1 CPU and a KDTree.
	_measure_3pcf_box_batch()
		Accumulate one range of vertices. Support function of _measure_3pcf_box_multiprocessing().
	_measure_3pcf_box_multiprocessing()
		Measure the 3PCF using >1 CPUs.

	Notes
	-----
	The options of the current call (corr_type, n_max, num_bins_theta, ellipticity, responsivity) are read from
	``self._opts_3pcf`` (set by ``measure_3pcf``), so that the multiprocessing workers, which receive a pickled
	``self``, see them too. The separation bins and the line-of-sight cut are the object's own ``r_bins`` and
	``pi_max``.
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
		The __init__ method of the Measure3PCFBox class.

		Notes
		-----
		Constructor parameters 'data', 'output_file_name', 'simulation', 'snapshot', 'separation_limits', 'num_bins_r',
		'num_bins_pi', 'pi_max', 'boxsize', 'periodicity' and 'binning' are passed to MeasureIABase.

		"""
		super().__init__(data, output_file_name, simulation, snapshot, separation_limits, num_bins_r, num_bins_pi,
						 pi_max, boxsize, periodicity, binning)
		return

	# ------------------------------------------------------------------ shared pieces

	@property
	def _pi_max_3pcf(self):
		return float(self.pi_bins[-1])

	def _kernel_kwargs_3pcf(self):
		opts = self._opts_3pcf
		kw = dict(r_bins=self.r_bins, pi_max=self._pi_max_3pcf, n_max=opts["n_max"], boxsize=self.boxsize,
				  stats=opts["corr_type"], binning=self.binning)
		if opts["corr_type"] in ("ggg", "both"):
			kw["rdd_s_grid"] = threept_analytic.rdd_s_grid(self.r_bins)
		return kw

	def _prepare_3pcf(self, masks):
		"""The masked sample set, and the shape sample's responsivity R (0.5 without gg+ or without the
		correction, so that 2R = 1)."""
		opts = self._opts_3pcf
		shapes = opts["corr_type"] in ("gg+", "both")
		sample_set = pair_kernel.prepare_box_samples(
			self.data, masks, self.Num_position, self.Num_shape,
			shapes=shapes, ellipticity=opts["ellipticity"], base=self,
		)
		R = self.sample_responsivity(sample_set.e, sample_set.weight_shape, opts["responsivity"]) if shapes else 0.5
		print(f"There are {len(sample_set.pos_shape)} galaxies in the shape sample and {len(sample_set.pos)} "
			  f"galaxies in the position sample.")
		return sample_set, R

	def _r_bin_centres_3pcf(self):
		dsep = (self.r_bins[1:] - self.r_bins[:-1]) / 2.0
		return self.r_bins[:-1] + abs(dsep)  # middle of bins, as for the other statistics

	def _reduce_3pcf(self, grids, R):
		"""Every output group of the corr_type, as {group: {dataset suffix: array}}; the suffix '' is the
		statistic itself. Raw sums are written so the estimator can be recombined; the gg+ ones are divided by
		the responsivity 2R, like the 2-point S+D."""
		opts = self._opts_3pcf
		corr_type, num_bins_theta = opts["corr_type"], opts["num_bins_theta"]
		ns = grids.n
		r = self._r_bin_centres_3pcf()
		V = self.boxsize ** 3
		nbar = self.sum_w_position / V
		pi_max = self._pi_max_3pcf
		products = {}
		for group in PRODUCTS_3PCF[corr_type]:
			if group == "3pcf/gg_plus":
				SDD = grids.SDD / (2 * R)
				SD = grids.SD / (2 * R)
				SRD, SDR, RRR = threept_analytic.random_terms_gplus(SD, self.r_bins, pi_max, nbar, self.sum_w_shape)
				stat = threept_analytic.estimator_gplus(SDD, SRD, SDR, RRR, ns)
				products[group] = {"": stat, "_SDD": SDD, "_SRD": SRD, "_SDR": SDR, "_RRR": RRR, "_SD": SD,
								   "_n": ns, "_r": r}
			elif group == "3pcf/ggg":
				K = threept_analytic.rdd_kernel_table(self.r_bins, threept_analytic.rdd_s_grid(self.r_bins),
													  int(opts["n_max"]))
				RDD = threept_analytic.rdd_from_histogram(grids.RDD_H, K, nbar)
				DDR, DRD, Q = threept_analytic.random_terms_ggg(grids.DD, self.r_bins, pi_max, nbar,
																self.sum_w_position)
				stat = threept_analytic.estimator_ggg(grids.DDD, RDD, DDR, DRD, Q, ns)
				products[group] = {"": stat, "_DDD": grids.DDD, "_RDD": RDD, "_DDR": DDR, "_DRD": DRD,
								   "_RRR": Q, "_DD": grids.DD, "_n": ns, "_r": r}
			else:  # pragma: no cover - PRODUCTS_3PCF and this reduction are kept in step
				raise ValueError(f"No reduction for 3PCF output group {group!r}.")
			if num_bins_theta is not None:
				centres, binned = threept_analytic.multipoles_to_theta(stat, ns, num_bins_theta)
				products[group]["_binned"] = binned
				products[group]["_theta"] = centres
		return products

	def _write_or_return_3pcf(self, grids, R, dataset_name, jk_group_name, return_output):
		products = self._reduce_3pcf(grids, R)
		if (self.output_file_name is not None) and not return_output:
			with h5py.File(self.output_file_name, "a") as output_file:
				for group_name, datasets in products.items():
					group = create_group_hdf5(output_file, f"{self.snap_group}/{group_name}/{jk_group_name}")
					for suffix, arr in datasets.items():
						write_dataset_hdf5(group, dataset_name + suffix, data=arr)
			return
		return products

	def _single_process_3pcf(self, backend, masks):
		sample_set, R = self._prepare_3pcf(masks)
		grids = accumulate_triplets(sample_set, backend=backend, **self._kernel_kwargs_3pcf())
		return grids, R

	@staticmethod
	def _sum_triplet_grids(parts):
		def total(name):
			vals = [getattr(p, name) for p in parts]
			return None if vals[0] is None else sum(vals)
		return TripletGrids(n=parts[0].n, SDD=total("SDD"), SD=total("SD"), DDD=total("DDD"), DD=total("DD"),
							RDD_H=total("RDD_H"))

	def _batch_3pcf(self, i):
		"""Vertices [i, i + chunk_size) of both vertex samples, read from shared memory."""
		shms = []
		shared_data = {}
		for name, shape, dtype in self.shm_infos:
			shm = shared_memory.SharedMemory(name=name)
			shared_data[name] = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
			shms.append(shm)
		ID = self.ID_shm
		sample_set = pair_kernel.SampleSet(
			pos=shared_data[f"positions3pcf_{ID}"], pos_shape=shared_data[f"positions_shape3pcf_{ID}"],
			weight=shared_data[f"weight3pcf_{ID}"], weight_shape=shared_data[f"weight_shape3pcf_{ID}"],
			axis_direction=shared_data.get(f"axis3pcf_{ID}"), e=shared_data.get(f"e3pcf_{ID}"),
			LOS_ind=self.LOS_3pcf, not_LOS=self.not_LOS_3pcf,
		)
		grids = accumulate_triplets(sample_set, backend="tree", pos_tree=self.pos_tree_3pcf,
									vertex_range=(i, i + self.chunk_size), **self._kernel_kwargs_3pcf())
		for shm in shms:
			shm.close()
		return grids

	def _multiprocessing_3pcf(self, dataset_name, temp_file_path, masks, chunk_size, num_nodes):
		"""Share the masked samples with ``num_nodes`` workers, each accumulating a range of vertices, and sum
		their grids. ``self.data`` is parked in a temporary HDF5 file while the workers run, as in the other box
		backends, so it is not pickled into every task."""
		sample_set, R = self._prepare_3pcf(masks)
		n_vertices = max(len(sample_set.pos_shape) if self._opts_3pcf["corr_type"] in ("gg+", "both") else 0,
						 len(sample_set.pos) if self._opts_3pcf["corr_type"] in ("ggg", "both") else 0)
		if n_vertices == 0:  # empty (masked) samples: one single-process call gives the zero grids
			return accumulate_triplets(sample_set, backend="brute", **self._kernel_kwargs_3pcf()), R
		self.chunk_size = chunk_size
		self.LOS_3pcf, self.not_LOS_3pcf = sample_set.LOS_ind, sample_set.not_LOS
		self.pos_tree_3pcf = KDTree(sample_set.pos % self.boxsize, boxsize=self.boxsize)
		indices = np.arange(0, n_vertices, chunk_size)

		figname_dataset_name = dataset_name.replace("/", "_").replace(".", "p")
		temp_name = f"3pcf_{self.simname}_temp_data_{figname_dataset_name}"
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
		ID = self.ID_shm
		shared_data = {
			f"positions3pcf_{ID}": sample_set.pos,
			f"positions_shape3pcf_{ID}": sample_set.pos_shape,
			f"weight3pcf_{ID}": sample_set.weight,
			f"weight_shape3pcf_{ID}": sample_set.weight_shape,
		}
		if sample_set.axis_direction is not None:
			shared_data[f"axis3pcf_{ID}"] = sample_set.axis_direction
			shared_data[f"e3pcf_{ID}"] = sample_set.e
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
				arr = np.ascontiguousarray(arr)
				shm = shared_memory.SharedMemory(name=k, create=True, size=max(arr.nbytes, 1))
				shared_arr = np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm.buf)
				np.copyto(shared_arr, arr)
				shm_blocks.append(shm)
				self.shm_infos.append([k, arr.shape, arr.dtype])
			self.data = {}
			del shared_data, sample_set
			with worker_pool.active_pool(num_nodes) as p:
				result = p.map(self._measure_3pcf_box_batch, indices)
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
		return self._sum_triplet_grids(result), R

	# ------------------------------------------------------------------ backends

	def _measure_3pcf_box_brute(self, dataset_name, masks=None, return_output=False, jk_group_name=""):
		r"""Measures the 3PCF of ``self._opts_3pcf`` using 1 CPU and no tree.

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
		grids, R = self._single_process_3pcf("brute", masks)
		return self._write_or_return_3pcf(grids, R, dataset_name, jk_group_name, return_output)

	def _measure_3pcf_box_tree(self, dataset_name, masks=None, return_output=False, jk_group_name=""):
		r"""As ``_measure_3pcf_box_brute``, using a KDTree. Uses 1 CPU."""
		grids, R = self._single_process_3pcf("tree", masks)
		return self._write_or_return_3pcf(grids, R, dataset_name, jk_group_name, return_output)

	def _measure_3pcf_box_batch(self, i):
		r"""Worker: accumulates vertices [i, i + chunk_size) from shared memory. Support function for
		_measure_3pcf_box_multiprocessing()."""
		return self._batch_3pcf(i)

	def _measure_3pcf_box_multiprocessing(self, dataset_name, temp_file_path, masks=None, return_output=False,
										  jk_group_name="", chunk_size=1000, num_nodes=1):
		r"""As ``_measure_3pcf_box_brute``, using a KDTree and ``num_nodes`` CPUs.

		Parameters
		----------
		temp_file_path : str
			Folder where the data is temporarily stored while the workers run.
		chunk_size : int, optional
			Number of vertices per task. Default is 1000.
		num_nodes : int, optional
			Number of CPUs. Default is 1.
		"""
		grids, R = self._multiprocessing_3pcf(dataset_name, temp_file_path, masks, chunk_size, num_nodes)
		return self._write_or_return_3pcf(grids, R, dataset_name, jk_group_name, return_output)


if __name__ == "__main__":
	pass
