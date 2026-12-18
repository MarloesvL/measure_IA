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
	r"""Class that contains the methods for the projected three-point correlations of a periodic box, with
	optional delete-one sub-box jackknife realisations (union deletion, no edge correction): the position-position-shape $\Gamma_{gg+}$ (shape at the vertex) and the position-only
	$\zeta_{ggg}$, as multipoles in the angle between the two legs. See ``MeasureIABox.measure_3pcf`` for the
	options, and the Estimator definitions and Conventions pages of the documentation for the definitions.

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
	The options of the current call (corr_type, n_max, num_bins_theta, n_cov, ellipticity, responsivity) are read from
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

	def _kernel_kwargs_3pcf(self, sample_set=None):
		opts = self._opts_3pcf
		kw = dict(r_bins=self.r_bins, pi_max=self._pi_max_3pcf, n_max=opts["n_max"], boxsize=self.boxsize,
				  stats=opts["corr_type"], binning=self.binning)
		if opts["corr_type"] in ("ggg", "both"):
			kw["rdd_s_grid"] = threept_analytic.rdd_s_grid(self.r_bins)
		if sample_set is not None and getattr(sample_set, "jk_pos", None) is not None:
			kw.update(jk_pos=sample_set.jk_pos, jk_shape=sample_set.jk_shape, num_box=self._num_box_3pcf)
		return kw

	def _prepare_3pcf(self, masks, L_subboxes=None):
		"""The masked sample set and the shape sample's responsivity R (0.5 without gg+ or without the
		correction, so that 2R = 1). With ``L_subboxes`` also the jackknife sub-box labels (on the sample set),
		and R becomes ``(R, R_jk)`` with the per-realisation responsivities; the jackknife path indexes the masks
		directly (``require_full_masks``), as the other box jackknife backends do."""
		opts = self._opts_3pcf
		shapes = opts["corr_type"] in ("gg+", "both")
		jk = L_subboxes is not None
		sample_set = pair_kernel.prepare_box_samples(
			self.data, masks, self.Num_position, self.Num_shape,
			shapes=shapes, ellipticity=opts["ellipticity"], base=self, require_full_masks=jk,
		)
		R = self.sample_responsivity(sample_set.e, sample_set.weight_shape, opts["responsivity"]) if shapes else 0.5
		if jk:
			num_box = L_subboxes ** 3
			self._num_box_3pcf = num_box
			sample_set.jk_pos, sample_set.jk_shape = self._get_jackknife_region_indices(masks, L_subboxes)
			R_jk = (pair_kernel.compute_R_jk(sample_set.e, sample_set.weight_shape, sample_set.jk_shape, num_box,
											  opts["responsivity"]) if shapes else np.full(num_box, 0.5))
			R = (R, R_jk)
		print(f"There are {len(sample_set.pos_shape)} galaxies in the shape sample and {len(sample_set.pos)} "
			  f"galaxies in the position sample.")
		return sample_set, R

	def _r_bin_centres_3pcf(self):
		dsep = (self.r_bins[1:] - self.r_bins[:-1]) / 2.0
		return self.r_bins[:-1] + abs(dsep)  # middle of bins, as for the other statistics

	def _rdd_3pcf(self, H, nbar):
		"""The analytic random-vertex term RDD of ggg for one pair histogram ``H`` (n_s,) or for several at
		once, (R, n_s) with ``nbar`` (R,): the full sample and every jackknife realisation in one call, so a
		kernel too large to keep in memory is streamed once (``threept_analytic.rdd_terms``)."""
		return threept_analytic.rdd_terms(H, self.r_bins, threept_analytic.rdd_s_grid(self.r_bins),
										  int(self._opts_3pcf["n_max"]), nbar, num_nodes=getattr(self, "num_nodes", 1))

	def _reduce_3pcf(self, grids, R, sums=None, RDD=None):
		"""Every output group of the corr_type, as {group: {dataset suffix: array}}; the suffix '' is the
		statistic itself. Raw sums are written so the estimator can be recombined; the gg+ ones are divided by
		the responsivity 2R, like the 2-point S+D.

		``grids`` needs the fields SDD, SD, DDD, DD, RDD_H and n (a TripletGrids or a realisation of one);
		``sums`` = (W_D, W_S, volume) of a jackknife realisation (default: the full box). ``RDD``, if given, is
		the precomputed random-vertex term of these grids (otherwise it is computed from ``grids.RDD_H``)."""
		opts = self._opts_3pcf
		corr_type, num_bins_theta = opts["corr_type"], opts["num_bins_theta"]
		ns = grids.n
		r = self._r_bin_centres_3pcf()
		W_D, W_S, V = sums if sums is not None else (self.sum_w_position, self.sum_w_shape, self.boxsize ** 3)
		nbar = W_D / V
		pi_max = self._pi_max_3pcf
		products = {}
		for group in PRODUCTS_3PCF[corr_type]:
			if group == "3pcf/gg_plus":
				SDD = grids.SDD / (2 * R)
				SD = grids.SD / (2 * R)
				SRD, SDR, RRR = threept_analytic.random_terms_gplus(SD, self.r_bins, pi_max, nbar, W_S)
				stat = threept_analytic.estimator_gplus(SDD, SRD, SDR, RRR, ns)
				products[group] = {"": stat, "_SDD": SDD, "_SRD": SRD, "_SDR": SDR, "_RRR": RRR, "_SD": SD,
								   "_n": ns, "_r": r}
			elif group == "3pcf/ggg":
				if RDD is None:
					RDD = self._rdd_3pcf(grids.RDD_H, nbar)
				DDR, DRD, Q = threept_analytic.random_terms_ggg(grids.DD, self.r_bins, pi_max, nbar, W_D)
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

	@staticmethod
	def _realisation_3pcf(grids, k):
		"""Realisation k of jackknife grids: the full sums minus what deleting sub-box k removes."""
		def sub(name):
			full = getattr(grids, name)
			return None if full is None else full - getattr(grids, name + "_jk")[k]
		return TripletGrids(n=grids.n, SDD=sub("SDD"), SD=sub("SD"), DDD=sub("DDD"), DD=sub("DD"),
							RDD_H=sub("RDD_H"))

	def _write_or_return_3pcf_jk(self, grids, R, dataset_name, jk_group_name, return_output):
		"""The full-sample groups and, under ``jk_group_name``, every realisation (with its own responsivity,
		weight sums and volume V (1 - 1/N_jk); no edge correction), then the jackknife mean, std and the
		covariance of the modes |n| <= n_cov (``_combine_3pcf``)."""
		R_full, R_jk = R
		num_box = self._num_box_3pcf
		V_jk = self.boxsize ** 3 * (num_box - 1) / num_box
		RDD_all = [None] * (num_box + 1)
		if grids.RDD_H is not None:
			# RDD of the full sample and of every realisation in one call (one pass of a streamed kernel)
			H_all = np.concatenate([grids.RDD_H[None], grids.RDD_H[None] - grids.RDD_H_jk])
			nbar_all = np.concatenate([[self.sum_w_position / self.boxsize ** 3],
									   np.asarray(self.sum_w_position_jk[:num_box], dtype=float) / V_jk])
			RDD_all = list(self._rdd_3pcf(H_all, nbar_all))
		full = self._reduce_3pcf(grids, R_full, RDD=RDD_all[0])
		realisations = [
			self._reduce_3pcf(self._realisation_3pcf(grids, k), R_jk[k],
							  (self.sum_w_position_jk[k], self.sum_w_shape_jk[k], V_jk), RDD=RDD_all[k + 1])
			for k in range(num_box)]
		combined = self._combine_3pcf(realisations, grids.n)
		if (self.output_file_name is not None) and not return_output:
			with h5py.File(self.output_file_name, "a") as output_file:
				for group_name in full:
					group = create_group_hdf5(output_file, f"{self.snap_group}/{group_name}/")
					for suffix, arr in full[group_name].items():
						write_dataset_hdf5(group, dataset_name + suffix, data=arr)
					for suffix, arr in combined[group_name].items():
						write_dataset_hdf5(group, dataset_name + suffix, data=arr)
					group = create_group_hdf5(output_file, f"{self.snap_group}/{group_name}/{jk_group_name}")
					for k, products in enumerate(realisations):
						for suffix, arr in products[group_name].items():
							write_dataset_hdf5(group, f"{dataset_name}_{k}{suffix}", data=arr)
			return
		return full, realisations, combined

	def _combine_3pcf(self, realisations, ns):
		r"""Jackknife mean, std and covariance of each group's statistic, with the $(N-1)/N$ factor of the other
		jackknife outputs. The std is complex: std of the real parts + i std of the imaginary parts. The
		covariance is of the real vector [Re X, Im X] of the modes $|n| \le$ n_cov, each flattened in
		(n, r1, r2) order; '_jackknife_cov_n_{N}' lists those modes. With θ bins, the mean and std of the binned
		statistic too."""
		num_box = len(realisations)
		n_cov = self._opts_3pcf["n_cov"]
		out = {}
		for group in realisations[0]:
			X = np.array([r[group][""] for r in realisations])
			d = {}
			mean = X.mean(0)
			dev = X - mean
			fac = (num_box - 1) / num_box
			d[f"_mean_{num_box}"] = mean
			d[f"_jackknife_{num_box}"] = (np.sqrt(fac * (dev.real ** 2).sum(0))
										  + 1j * np.sqrt(fac * (dev.imag ** 2).sum(0)))
			if n_cov is not None:
				sel = np.abs(ns) <= n_cov
				v = np.concatenate([dev[:, sel].real.reshape(num_box, -1), dev[:, sel].imag.reshape(num_box, -1)],
								   axis=1)
				d[f"_jackknife_cov_{num_box}"] = fac * v.T @ v
				d[f"_jackknife_cov_n_{num_box}"] = ns[sel]
			if "_binned" in realisations[0][group]:
				B = np.array([r[group]["_binned"] for r in realisations])
				bdev = B - B.mean(0)
				d[f"_binned_mean_{num_box}"] = B.mean(0)
				d[f"_binned_jackknife_{num_box}"] = (np.sqrt(fac * (bdev.real ** 2).sum(0))
													 + 1j * np.sqrt(fac * (bdev.imag ** 2).sum(0)))
			out[group] = d
		return out

	def _write_or_return_3pcf(self, grids, R, dataset_name, jk_group_name, return_output):
		if isinstance(R, tuple):  # jackknife
			return self._write_or_return_3pcf_jk(grids, R, dataset_name, jk_group_name, return_output)
		products = self._reduce_3pcf(grids, R)
		if (self.output_file_name is not None) and not return_output:
			with h5py.File(self.output_file_name, "a") as output_file:
				for group_name, datasets in products.items():
					group = create_group_hdf5(output_file, f"{self.snap_group}/{group_name}/{jk_group_name}")
					for suffix, arr in datasets.items():
						write_dataset_hdf5(group, dataset_name + suffix, data=arr)
			return
		return products

	def _single_process_3pcf(self, backend, masks, L_subboxes=None):
		sample_set, R = self._prepare_3pcf(masks, L_subboxes)
		grids = accumulate_triplets(sample_set, backend=backend, **self._kernel_kwargs_3pcf(sample_set))
		return grids, R

	@staticmethod
	def _sum_triplet_grids(parts):
		def total(name):
			vals = [getattr(p, name) for p in parts]
			return None if vals[0] is None else sum(vals)
		return TripletGrids(n=parts[0].n, **{name: total(name) for name in (
			"SDD", "SD", "DDD", "DD", "RDD_H", "SDD_jk", "SD_jk", "DDD_jk", "DD_jk", "RDD_H_jk")})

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
		sample_set.jk_pos = shared_data.get(f"jk_pos3pcf_{ID}")
		sample_set.jk_shape = shared_data.get(f"jk_shape3pcf_{ID}")
		grids = accumulate_triplets(sample_set, backend="tree", pos_tree=self.pos_tree_3pcf,
									vertex_range=(i, i + self.chunk_size), **self._kernel_kwargs_3pcf(sample_set))
		for shm in shms:
			shm.close()
		return grids

	def _multiprocessing_3pcf(self, dataset_name, temp_file_path, masks, chunk_size, num_nodes, L_subboxes=None):
		"""Share the masked samples with ``num_nodes`` workers, each accumulating a range of vertices, and sum
		their grids. ``self.data`` is parked in a temporary HDF5 file while the workers run, as in the other box
		backends, so it is not pickled into every task."""
		sample_set, R = self._prepare_3pcf(masks, L_subboxes)
		n_vertices = max(len(sample_set.pos_shape) if self._opts_3pcf["corr_type"] in ("gg+", "both") else 0,
						 len(sample_set.pos) if self._opts_3pcf["corr_type"] in ("ggg", "both") else 0)
		if n_vertices == 0:  # empty (masked) samples: one single-process call gives the zero grids
			return accumulate_triplets(sample_set, backend="brute", **self._kernel_kwargs_3pcf(sample_set)), R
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
		if getattr(sample_set, "jk_pos", None) is not None:
			shared_data[f"jk_pos3pcf_{ID}"] = sample_set.jk_pos
			shared_data[f"jk_shape3pcf_{ID}"] = sample_set.jk_shape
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

	def _measure_3pcf_box_brute(self, dataset_name, masks=None, return_output=False, jk_group_name="",
								L_subboxes=None):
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
		L_subboxes : int or NoneType, optional
			Number of jackknife sub-boxes on one side of the box (L_subboxes^3 delete-one realisations, union
			deletion, no edge correction). Default None: no jackknife.

		Returns
		-------
		dict, tuple or NoneType
			{output group: {dataset suffix: array}} if the output is returned (with a jackknife: that, the list of
			per-realisation products and the combined mean / std / covariance), otherwise None.
		"""
		grids, R = self._single_process_3pcf("brute", masks, L_subboxes)
		return self._write_or_return_3pcf(grids, R, dataset_name, jk_group_name, return_output)

	def _measure_3pcf_box_tree(self, dataset_name, masks=None, return_output=False, jk_group_name="",
							   L_subboxes=None):
		r"""As ``_measure_3pcf_box_brute``, using a KDTree. Uses 1 CPU."""
		grids, R = self._single_process_3pcf("tree", masks, L_subboxes)
		return self._write_or_return_3pcf(grids, R, dataset_name, jk_group_name, return_output)

	def _measure_3pcf_box_batch(self, i):
		r"""Worker: accumulates vertices [i, i + chunk_size) from shared memory. Support function for
		_measure_3pcf_box_multiprocessing()."""
		return self._batch_3pcf(i)

	def _measure_3pcf_box_multiprocessing(self, dataset_name, temp_file_path, masks=None, return_output=False,
										  jk_group_name="", chunk_size=1000, num_nodes=1, L_subboxes=None):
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
		grids, R = self._multiprocessing_3pcf(dataset_name, temp_file_path, masks, chunk_size, num_nodes, L_subboxes)
		return self._write_or_return_3pcf(grids, R, dataset_name, jk_group_name, return_output)


if __name__ == "__main__":
	pass
