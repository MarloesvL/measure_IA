import sympy
import numpy as np
from .measure_w_box_jk import MeasureWBoxJackknife
from .measure_m_box_jk import MeasureMBoxJackknife
from .measure_w_box import MeasureWBox
from .measure_m_box import MeasureMultipolesBox
from .measure_jackknife import MeasureJackknife
from .measure_galaxy_box import MeasureGalaxyContributionsBox
from .measure_3d_box import Measure3DBox
from .measure_3d_box_jk import Measure3DBoxJackknife
from .measure_3pcf_box import Measure3PCFBox
from .check_input import CheckInput
from .measure_IA_base import (W_PRODUCTS, M_PRODUCTS, CORR_TYPES, SHAPE_SHAPE_CORR_TYPES, CORR_TYPES_3D,
							  SHAPE_SHAPE_CORR_TYPES_3D, PRODUCTS_3D, CORR_TYPES_3PCF)
from . import worker_pool


class MeasureIABox(MeasureWBox, MeasureMultipolesBox, MeasureWBoxJackknife, MeasureMBoxJackknife, MeasureJackknife,
				   MeasureGalaxyContributionsBox, Measure3DBoxJackknife, Measure3DBox, Measure3PCFBox, CheckInput):
	r"""Manages the IA correlation function measurement methods used in the MeasureIA package based on speed and input.
	This class is used to call the methods that measure $w_{gg}$, $w_{g+}$ and multipoles for simulations in cartesian
	coordinates. Depending on the input parameters, various correlations incl covariance estimates are measured for
	given data.

	Methods
	-------
	measure_xi_w()
		Compute projected correlations $w_{gg}$ and/or $w_{g+}$.
	measure_xi_multipoles()
		Compute multipoles of the correlation functions, $\tilde{\xi}_{gg,0}$ and/or $\tilde{\xi}_{g+,2}$.

	Notes
	-----
	Inherits attributes from 'SimInfo', where 'boxsize', 'L_0p5' and 'snap_group' are used in this class.
	Inherits attributes from 'MeasureIABase', where 'data', 'output_file_name', 'periodicity', 'Num_position',
	'Num_shape', 'r_min', 'r_max', 'num_bins_r', 'num_bins_pi', 'r_bins', 'pi_bins', 'mu_r_bins' are used.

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
			num_nodes=1,
			positions_density_sample_name="Position",
			positions_shape_sample_name="Position_shape_sample",
			axis_direction_name="Axis_Direction",
			axis_ratio_name="q",
			axis_direction_density_sample_name="Axis_Direction_density_sample",
			axis_ratio_density_sample_name="q_density_sample",
			line_of_sight_index_name="LOS",
			weight_density_sample_name="weight",
			weight_shape_sample_name="weight_shape_sample",
			num_overlap=None,
			binning="log",
	):
		"""
		The __init__ method of the MeasureIABox class.

		Parameters
		----------
		num_nodes : int, optional
			Number of cores to be used in multiprocessing. Default is 1.
		positions_density_sample_name : str, optional
			Name of the key in the data dictionary that contains the positions of the density sample.
		positions_shape_sample_name : str, optional
			Name of the key in the data dictionary that contains the positions of the shape sample.
		axis_direction_name : str, optional
			Name of the key in the data dictionary that contains the axis direction vectors of the shape sample:
			projected, shape (M, 2), for the projected statistics (measure_xi_w, measure_xi_multipoles,
			measure_galaxy_contributions), or 3D, shape (M, 3), for the 3D statistics (measure_xi_3d). One object
			holds one kind; use two objects to measure both.
		axis_ratio_name : str, optional
			Name of the key in the data dictionary that contains the axis ratios of the shape sample. Required
			with projected axes; optional (and unused) with 3D axes.
		axis_direction_density_sample_name : str, optional
			Name of the key in the data dictionary that contains the axis direction vectors of the **density**
			sample. Only needed for shape-shape ('++', and 'EE' in 3D) correlations, which require shapes on both
			members of a pair; leave it out otherwise. Same dimension as the shape sample's axes. With projected
			axes it must be supplied together with `axis_ratio_density_sample_name`; with 3D axes the axis ratios
			are optional.
		axis_ratio_density_sample_name : str, optional
			Name of the key in the data dictionary that contains the axis ratios of the **density** sample.
			See `axis_direction_density_sample_name`.
		line_of_sight_index_name : str, optional
			Name of the key in the data dictionary that contains the column index of the line of sight in the
			position vectors. Required with projected axes; optional (and unused) with 3D axes.
		weight_density_sample_name : str, optional
			Name of the key in the data dictionary that contains the weights of the density sample.
		weight_shape_sample_name : str, optional
			Name of the key in the data dictionary that contains the weights of the shape sample.
		num_overlap : int or NoneType, optional
			Number of objects present in *both* the position and the shape sample. The analytic
			RR is normalised by ``W_position * W_shape - W_overlap``, with ``W`` the weight sums
			and ``W_overlap`` the summed weight products of the shared objects, because a shape
			galaxy cannot pair with itself and the pair loop already drops that self-pair (the
			separation window starts at ``r_min > 0``). Default None, which measures the overlap
			from the coordinates and is what you want for real data, where the shape sample is
			normally drawn from the position sample. Pass an integer to override it -- most
			usefully ``0``, which reproduces the convention external codes such as halotools
			and corr_pc use, where the two samples are treated as independent. The override is an
			object count, converted to a weighted overlap by scaling it with both samples' mean
			weights (exact for unit weights; 0 stays 0). An override is applied uniformly, so the
			per-jackknife-region adjustment is only made in the default (measured) mode.
		binning : str, optional
			Spacing of the (projected) separation bins between the separation_limits: 'log' for logarithmically
			spaced bins or 'linear' for linearly spaced bins (e.g. around the BAO peak). Default is 'log'.

		Notes
		-----
		Constructor parameters 'data', 'output_file_name', 'simulation', 'snapshot', 'separation_limits', 'num_bins_r',
		'num_bins_pi', 'pi_max', 'boxsize', 'periodicity' and 'binning' are passed to MeasureIABase.
		The data dictionary (and any mask dictionaries passed to the measurement methods) may use any key names;
		they are given through the *_name parameters and translated to the internal default names on input.

		"""
		self._input_name_map = {
			positions_density_sample_name: "Position",
			positions_shape_sample_name: "Position_shape_sample",
			axis_direction_name: "Axis_Direction",
			axis_ratio_name: "q",
			axis_direction_density_sample_name: "Axis_Direction_density_sample",
			axis_ratio_density_sample_name: "q_density_sample",
			line_of_sight_index_name: "LOS",
			weight_density_sample_name: "weight",
			weight_shape_sample_name: "weight_shape_sample",
		}
		if output_file_name is not None:
			self.check_paths([output_file_name])
		if data is not None:
			# 3D axes (M, 3) feed measure_xi_3d, which uses neither the axis ratios nor a line of
			# sight, so those two keys are only required for projected axes (M, 2)
			axis_dir = data.get(axis_direction_name)
			is_3d = isinstance(axis_dir, np.ndarray) and axis_dir.ndim == 2 and axis_dir.shape[1] == 3
			required = [positions_density_sample_name, positions_shape_sample_name, axis_direction_name]
			if not is_3d:
				required += [axis_ratio_name, line_of_sight_index_name]
			self.check_dict(data, required)
			self.axis_dim = self.check_type_input_data(
				data, (positions_density_sample_name, positions_shape_sample_name, axis_direction_name,
					   axis_ratio_name, line_of_sight_index_name))
			# optional, and only used by shape-shape correlations
			self.has_density_sample_shapes = self.check_density_sample_shapes(
				data, (positions_density_sample_name, axis_direction_density_sample_name,
					   axis_ratio_density_sample_name), "box", axis_dim=self.axis_dim)
			data = self.rename_input_keys(data, self._input_name_map)
		else:
			self.axis_dim = None
			self.has_density_sample_shapes = False
		super().__init__(data, output_file_name, simulation, snapshot, separation_limits, num_bins_r, num_bins_pi,
						 pi_max, boxsize, periodicity, binning)
		if self.data is not None and self.boxsize is not None:
			self.check_units_coordinates(self.data["Position"], self.boxsize)
		if not (isinstance(num_nodes, (int, np.integer)) and not isinstance(num_nodes, bool) and num_nodes >= 1):
			raise ValueError(f"num_nodes must be an integer >= 1, got {num_nodes!r}.")
		self.num_nodes = num_nodes
		if num_overlap is not None and not (isinstance(num_overlap, (int, np.integer))
											and not isinstance(num_overlap, bool) and num_overlap >= 0):
			raise ValueError(f"num_overlap must be None or an integer >= 0, got {num_overlap!r}.")
		self._num_overlap_override = num_overlap
		self.randoms_data = None
		self.data_dir = None
		self.num_samples = None

		return

	@staticmethod
	def _validate_measure_options(corr_type, ellipticity, num_jk, has_density_sample_shapes=True):
		"""Validate the user-facing option strings and ``num_jk`` up front, before any pair
		counting. Previously ``corr_type`` was only checked at the reduction stage (after the
		full count) with a ``KeyError``, ``ellipticity`` only inside the backends, and a
		negative ``num_jk`` was silently treated as 0; all now raise a uniform ``ValueError``.

		``has_density_sample_shapes`` reports whether the catalogue carries shapes on the
		density sample; a shape-shape correlation is refused without them, here rather than
		after a full pair count."""
		if corr_type not in CORR_TYPES:
			raise ValueError(f"Unknown corr_type {corr_type!r}. Choose from {sorted(CORR_TYPES)}.")
		if corr_type in SHAPE_SHAPE_CORR_TYPES and not has_density_sample_shapes:
			raise ValueError(
				f"corr_type={corr_type!r} correlates the shapes of both samples, so the density "
				f"sample needs shapes of its own. Supply 'Axis_Direction_density_sample' and "
				f"'q_density_sample' (or the names you gave the constructor).")
		if ellipticity not in ("distortion", "ellipticity"):
			raise ValueError(
				f"Unknown ellipticity {ellipticity!r}. Choose from ['distortion', 'ellipticity'].")
		if not (isinstance(num_jk, (int, np.integer)) and not isinstance(num_jk, bool) and num_jk >= 0):
			raise ValueError(f"num_jk must be an integer >= 0, got {num_jk!r}.")

	def _require_projected_axes(self, method):
		"""Refuses a projected measurement on a catalogue built with 3D axis directions.

		The projected statistics need projected (M, 2) axes, axis ratios and a line of sight, and
		3D axes cannot stand in for them: projecting a 3D shape needs the full shape (all three
		axes and both axis ratios), not just the major axis."""
		if getattr(self, "axis_dim", 2) == 3:
			raise ValueError(
				f"{method} measures projected statistics and needs projected (M, 2) axis directions, "
				f"but this object was built with 3D (M, 3) axes. Use measure_xi_3d for the 3D statistics, "
				f"or build a separate MeasureIABox with the projected axes, axis ratios and line of sight.")

	def _validate_measure_3d_options(self, corr_type, num_jk, jk_edge_correction):
		"""Validates the options of ``measure_xi_3d`` before any pair counting.

		Returns the cube root of ``num_jk`` (the number of sub-boxes per side; 0 without
		jackknife) and whether the analytic edge correction applies to the realisations."""
		if self.data is None:
			raise ValueError("measure_xi_3d needs a data dictionary; this object was built with data=None.")
		if "RA" in self.data:
			raise TypeError("Given data is lightcone data (contains 'RA'). The 3D statistics are box-only.")
		if self.axis_dim != 3:
			raise ValueError(
				"measure_xi_3d needs 3D (M, 3) axis directions, but this object was built with projected (M, 2) "
				"axes. Build a MeasureIABox with the 3D major axes as the axis directions.")
		if corr_type not in CORR_TYPES_3D:
			raise ValueError(f"Unknown corr_type {corr_type!r} for measure_xi_3d. Choose from {list(CORR_TYPES_3D)}.")
		if corr_type in SHAPE_SHAPE_CORR_TYPES_3D and not self.has_density_sample_shapes:
			raise ValueError(
				f"corr_type={corr_type!r} correlates the shapes of both samples, so the density sample needs "
				f"shapes of its own. Supply 'Axis_Direction_density_sample' as an (N, 3) array (or the name you "
				f"gave the constructor).")
		if not (isinstance(num_jk, (int, np.integer)) and not isinstance(num_jk, bool) and num_jk >= 0):
			raise ValueError(f"num_jk must be an integer >= 0, got {num_jk!r}.")
		if not isinstance(jk_edge_correction, (bool, np.bool_)):
			raise TypeError(f"jk_edge_correction must be True or False, got {jk_edge_correction!r}.")
		L = 0
		if num_jk > 0:
			L, exact = sympy.integer_nthroot(num_jk, 3)
			if not exact:
				raise ValueError(f"Use x^3 as input for num_jk, with x an int; got {num_jk}.")
			self.check_jackknife_max_separation(num_jk, self.boxsize, self.r_max, self.num_bins_r)
		# The pair-mean ED / EE realisations involve no randoms, so only the RR-normalised ones
		# (gg, g+, ++) are edge-corrected, and only they need r_max within half the box.
		edge_correction = bool(jk_edge_correction and num_jk > 0 and corr_type not in ("ED", "EE"))
		if edge_correction:
			from .box_jk_analytic import check_half_box
			check_half_box(self.boxsize, self.r_bins, np.array([-1.0, 1.0]), "rmu")
		return L, edge_correction

	def _validate_measure_3pcf_options(self, corr_type, n_max, num_bins_theta, num_jk, responsivity, n_cov=None):
		"""Validates the options of ``measure_3pcf`` before any counting. Returns the number of jackknife
		sub-boxes per side (0 without a jackknife)."""
		if self.data is None:
			raise ValueError("measure_3pcf needs a data dictionary; this object was built with data=None.")
		if "RA" in self.data:
			raise TypeError("Given data is lightcone data (contains 'RA'). The 3PCF is box-only.")
		if corr_type not in CORR_TYPES_3PCF:
			raise ValueError(f"Unknown corr_type {corr_type!r} for measure_3pcf. Choose from {list(CORR_TYPES_3PCF)}.")
		if corr_type in ("gg+", "both"):
			self._require_projected_axes("measure_3pcf")
		if self.data.get("LOS") is None:
			raise ValueError("measure_3pcf needs a line of sight: give 'LOS' (0, 1 or 2) in the data dictionary.")
		if not (isinstance(n_max, (int, np.integer)) and not isinstance(n_max, bool) and n_max >= 0):
			raise ValueError(f"n_max must be an integer >= 0, got {n_max!r}.")
		if num_bins_theta is not None and not (isinstance(num_bins_theta, (int, np.integer))
											   and not isinstance(num_bins_theta, bool) and num_bins_theta >= 1):
			raise ValueError(f"num_bins_theta must be None or an integer >= 1, got {num_bins_theta!r}.")
		if not isinstance(responsivity, (bool, np.bool_)):
			raise TypeError(f"responsivity must be True or False, got {responsivity!r}.")
		if not (isinstance(num_jk, (int, np.integer)) and not isinstance(num_jk, bool) and num_jk >= 0):
			raise ValueError(f"num_jk must be an integer >= 0, got {num_jk!r}.")
		if n_cov is not None and not (isinstance(n_cov, (int, np.integer)) and not isinstance(n_cov, bool)
									  and n_cov >= 0):
			raise ValueError(f"n_cov must be None or an integer >= 0, got {n_cov!r}.")
		L = 0
		if num_jk > 0:
			L, exact = sympy.integer_nthroot(num_jk, 3)
			if not exact:
				raise ValueError(f"Use x^3 as input for num_jk, with x an int; got {num_jk}.")
			self.check_jackknife_max_separation(num_jk, self.boxsize, self.r_max, self.num_bins_r)
		if self.r_bins[0] <= 0:
			raise ValueError("measure_3pcf needs the smallest separation bin edge to be > 0 (the position angle of a "
							 "leg at r_p = 0 is undefined).")
		pi_max = float(self.pi_bins[-1])
		if self.r_max > self.boxsize / 2 or pi_max > self.boxsize / 2:
			raise ValueError("measure_3pcf needs r_max and pi_max to be at most half the box size.")
		if corr_type in ("ggg", "both") and (self.r_max > self.boxsize / 4 or pi_max > self.boxsize / 4):
			raise ValueError(
				"The ggg 3PCF needs r_max and pi_max to be at most a quarter of the box size: its analytic random-"
				"vertex term pairs galaxies up to 2 r_max apart in projection and 2 pi_max along the line of sight.")
		return int(L)

	def _box_jk_edge_correction_applies(self, jk_edge_correction, num_jk, corr_type, kind):
		"""Validates ``jk_edge_correction`` and returns whether the analytic edge correction of the
		box jackknife realisations applies: whenever there is a jackknife. Checked before any
		pair counting, so a separation beyond half the box fails fast."""
		if not isinstance(jk_edge_correction, (bool, np.bool_)):
			raise TypeError(f"jk_edge_correction must be True or False, got {jk_edge_correction!r}.")
		if not (jk_edge_correction and num_jk > 0):
			return False
		from .box_jk_analytic import check_half_box
		if kind == "w":
			check_half_box(self.boxsize, self.r_bins, self.pi_bins, "rppi")
		else:
			check_half_box(self.boxsize, self.r_bins, self.mu_r_bins, "rmu")
		return True

	@worker_pool.pooled
	def measure_xi_w(self, dataset_name, corr_type, num_jk=0, temp_file_path=None, masks=None,
					 ellipticity='distortion', chunk_size=1000, responsivity=True, jk_edge_correction=True):
		r"""Measures $\xi_{gg}$, $\xi_{g+}$ and $w_{gg}$, $w_{g+}$ including jackknife covariance if desired.
		Manages the various _measure_xi_rp_pi_box method options in MeasureWBox and MeasureWBoxJackknife.

		Parameters
		----------
		dataset_name : str
			Name of the dataset in the output file.
		corr_type : str
			Type of correlation to be measured. Choose from [g+, gg, both, ++, all].
			'both' means g+ and gg; '++' is the shape-shape correlation (which also yields the
			cross-cross signal and the parity null) and needs shapes on the density sample;
			'all' is g+, gg and ++ together.
		num_jk : int, optional
			Number of jackknife regions (needs to be x^3, with x an int) for the covariance measurement.
			Default is 0 (no covariance).
		temp_file_path : str or NoneType, optional
			Path to where the data is temporarily stored [file name generated automatically].
		masks : dict or NoneType, optional
			Directory of mask information in the same form as the data dictionary, where the masks are placed over
			the data to apply selections. Default is None.
		chunk_size: int, optional
			Size of the chunks of data sent to each multiprocessing node. If larger, more RAM is needed per node.
			Default is 1000.
		ellipticity : str, optional
			Definition of ellipticity. Choose from 'distortion', defined as (1-q^2)/(1+q^2), or 'ellipticity', defined
			 as (1-q)/(1+q). Default is 'distortion'.
		responsivity : bool, optional
			If True (default), the g+ shape signal is calibrated by the responsivity factor 2R, with
			R = <w (1 - e^2 / 2)> / <w> the weighted shear responsivity (R falls back to 0.5, i.e. no correction,
			when False or when the shape weights sum to zero). Use the default for raw shape distortions derived
			from axis ratios; set to False when the input shapes are already calibrated shears. Only the g+
			correlations are affected; the clustering (gg) signal is unchanged. Default is True.
		jk_edge_correction : bool, optional
			If True (default), each jackknife realisation gets the random terms a uniform random catalogue
			would supply after its sub-box is removed (DR, RD and S+R, in the limit of infinitely many
			randoms) and the exact union RR, so the realisations use the full estimators
			(DD - RD - SR + RR) / RR and (S+D - S+R) / RR. Without it, the analytic randoms do not
			follow the galaxies next to the removed sub-box, which inflates the large-scale jackknife
			errors. The shape-shape realisations (++, xx, +x) have no random term in the numerator
			and only get the exact union RR. Requires every separation component to be at most half
			the box. Only the jackknife realisations change; the full-sample measurement is
			identical. With corr_type='++' the g+ / gg realisation groups that are written as a
			by-product are left uncorrected. False reproduces the previous behaviour. Default is True.

		"""
		self._require_projected_axes("measure_xi_w")
		self._validate_measure_options(corr_type, ellipticity, num_jk,
									   getattr(self, "has_density_sample_shapes", False))

		# tells pair_kernel (via the backends) to accumulate the shape-shape products too;
		# an attribute rather than an argument because the multiprocessing backends pickle
		# ``self`` into their workers and read their options off it the same way
		self._shape_mode = "both" if corr_type in SHAPE_SHAPE_CORR_TYPES else True
		self.responsivity_correction = responsivity
		masks = self.rename_input_keys(masks, self._input_name_map)
		if num_jk > 0:
			try:
				assert sympy.integer_nthroot(num_jk, 3)[1]
				L = sympy.integer_nthroot(num_jk, 3)[0]
				self.check_jackknife_max_separation(num_jk, self.boxsize, self.r_max, self.num_bins_r)
			except AssertionError:
				raise ValueError(
					f"Use x^3 as input for num_jk, with x as an int. {float(int(num_jk ** (1. / 3)))},{num_jk ** (1. / 3)}")
		edge_correction = self._box_jk_edge_correction_applies(jk_edge_correction, num_jk, corr_type, "w")

		if temp_file_path == False:
			temp_storage = False
			temp_file_path = None
		else:
			temp_storage = True
		if temp_storage and temp_file_path == None:
			raise ValueError(
				"Input temp_file_path for faster computation. Do not want to save data temporarily? Input file_path_tree=False.")

		if self.data is not None and "RA" in self.data:
			raise TypeError("Given data is lightcone data (contains 'RA'). Use MeasureIALightcone instead.")

		if num_jk > 0:  # include covariance
			if corr_type == "gg":  # DD-only pair counting, skips shape/ellipticity computation
				if self.num_nodes > 1 and temp_storage:
					self._count_pairs_xi_rp_pi_box_jk_multiprocessing(masks=masks, L_subboxes=L,
																	  dataset_name=dataset_name,
																	  return_output=False,
																	  num_nodes=self.num_nodes,
																	  jk_group_name=f"{dataset_name}_jk{num_jk}",
																	  chunk_size=chunk_size,
																	  temp_file_path=temp_file_path)
				elif temp_storage:
					self._count_pairs_xi_rp_pi_box_jk_tree(masks=masks, L_subboxes=L, dataset_name=dataset_name,
														   return_output=False,
														   jk_group_name=f"{dataset_name}_jk{num_jk}")
				else:
					self._count_pairs_xi_rp_pi_box_jk_brute(masks=masks, L_subboxes=L, dataset_name=dataset_name,
															return_output=False,
															jk_group_name=f"{dataset_name}_jk{num_jk}")
			elif self.num_nodes > 1 and temp_storage:
				self._measure_xi_rp_pi_box_jk_multiprocessing(masks=masks, L_subboxes=L, dataset_name=dataset_name,
															  return_output=False,
															  num_nodes=self.num_nodes,
															  jk_group_name=f"{dataset_name}_jk{num_jk}",
															  chunk_size=chunk_size, ellipticity=ellipticity,
															  temp_file_path=temp_file_path)
			elif temp_storage:
				self._measure_xi_rp_pi_box_jk_tree(masks=masks, L_subboxes=L, dataset_name=dataset_name,
												   return_output=False, ellipticity=ellipticity,
												   jk_group_name=f"{dataset_name}_jk{num_jk}")
			else:
				self._measure_xi_rp_pi_box_jk_brute(masks=masks, L_subboxes=L, dataset_name=dataset_name,
													return_output=False, ellipticity=ellipticity,
													jk_group_name=f"{dataset_name}_jk{num_jk}")
			if edge_correction:
				self._apply_box_jk_edge_correction("w", dataset_name, f"{dataset_name}_jk{num_jk}", L,
												   corr_type=corr_type, masks=masks, ellipticity=ellipticity)
			self._measure_w_g_i(corr_type=corr_type, dataset_name=dataset_name, return_output=False)
			for i in np.arange(num_jk):
				self._measure_w_g_i(corr_type=corr_type, dataset_name=f"{dataset_name}_{i}",
									jk_group_name=f"{dataset_name}_jk{num_jk}", return_output=False)
			corr_group = [w_name for _, w_name in W_PRODUCTS[corr_type]]
			self._combine_jackknife_information(dataset_name=dataset_name, jk_group_name=f"{dataset_name}_jk{num_jk}",
												corr_group=corr_group, num_box=num_jk)
		else:  # no covariance
			if corr_type == "gg":  # DD-only pair counting, skips shape/ellipticity computation
				if self.num_nodes > 1 and temp_storage:
					self._count_pairs_xi_rp_pi_box_multiprocessing(dataset_name=dataset_name,
																   temp_file_path=temp_file_path,
																   masks=masks, return_output=False,
																   num_nodes=self.num_nodes, chunk_size=chunk_size)
				elif temp_storage:
					self._count_pairs_xi_rp_pi_box_tree(masks=masks, dataset_name=dataset_name, return_output=False)
				else:
					self._count_pairs_xi_rp_pi_box_brute(masks=masks, dataset_name=dataset_name, return_output=False)
			elif self.num_nodes > 1 and temp_storage:
				self._measure_xi_rp_pi_box_multiprocessing(dataset_name=dataset_name, temp_file_path=temp_file_path,
														   masks=masks, return_output=False, num_nodes=self.num_nodes,
														   chunk_size=chunk_size, ellipticity=ellipticity)
			elif temp_storage:
				self._measure_xi_rp_pi_box_tree(masks=masks, dataset_name=dataset_name,
												return_output=False, ellipticity=ellipticity)
			else:
				self._measure_xi_rp_pi_box_brute(masks=masks, dataset_name=dataset_name,
												 return_output=False, ellipticity=ellipticity)
			self._measure_w_g_i(corr_type=corr_type, dataset_name=dataset_name, return_output=False)

		return

	@worker_pool.pooled
	def measure_xi_multipoles(self, dataset_name, corr_type, num_jk=0, temp_file_path=None, masks=None, rp_cut=None,
							  ellipticity='distortion', chunk_size=1000, responsivity=True, jk_edge_correction=True):
		r"""Measures $\xi_{gg}$, $\xi_{g+}$ and $\tilde{\xi}_{gg,0}$, $\tilde{\xi}_{g+,2}$ including jackknife covariance
		if desired. Manages the various _measure_xi_r_mur_box method options in MeasureMultipolesBox and
		MeasureMultipolesBoxJackknife.

		Parameters
		----------
		dataset_name : str
			Name of the dataset in the output file.
		corr_type : str
			Type of correlation to be measured. Choose from [g+, gg, both, ++, all].
			'both' means g+ and gg; '++' is the shape-shape correlation (which also yields the
			cross-cross signal and the parity null) and needs shapes on the density sample;
			'all' is g+, gg and ++ together.
		num_jk : int, optional
			Number of jackknife regions (needs to be x^3, with x an int) for the covariance measurement. Default is 0 (no covariance).
		temp_file_path : str or NoneType, optional
			Path to where the data is temporarily stored [file name generated automatically].
		masks : dict or NoneType, optional
			Directory of mask information in the same form as the data dictionary, where the masks are placed over
			the data to apply selections. Default is None.
		rp_cut : float or NoneType, optional
			Applies a minimum r_p value condition for pairs to be included. Default is None.
		chunk_size: int, optional
			Size of the chunks of data sent to each multiprocessing node. If larger, more RAM is needed per node.
		ellipticity : str, optional
			Definition of ellipticity. Choose from 'distortion', defined as (1-q^2)/(1+q^2), or 'ellipticity', defined
			 as (1-q)/(1+q). Default is 'distortion'.
		jk_edge_correction : bool, optional
			If True (default), each jackknife realisation gets the random terms a uniform random catalogue
			would supply after its sub-box is removed (DR, RD and S+R, in the limit of infinitely many
			randoms, restricted to r_p >= rp_cut) and the exact union RR; the shape-shape
			realisations get the exact union RR only. See measure_xi_w. Requires r_max to be at most
			half the box. Only the jackknife realisations change; the full-sample measurement is
			identical. False reproduces the previous behaviour.
		"""
		self._require_projected_axes("measure_xi_multipoles")
		self._validate_measure_options(corr_type, ellipticity, num_jk,
									   getattr(self, "has_density_sample_shapes", False))
		# tells pair_kernel (via the backends) to accumulate the shape-shape products too;
		# an attribute rather than an argument because the multiprocessing backends pickle
		# ``self`` into their workers and read their options off it the same way
		self._shape_mode = "both" if corr_type in SHAPE_SHAPE_CORR_TYPES else True
		self.responsivity_correction = responsivity
		masks = self.rename_input_keys(masks, self._input_name_map)
		if num_jk > 0:
			try:
				assert sympy.integer_nthroot(num_jk, 3)[1]
				L = sympy.integer_nthroot(num_jk, 3)[0]
				self.check_jackknife_max_separation(num_jk, self.boxsize, self.r_max, self.num_bins_r)
			except AssertionError:
				raise ValueError(
					f"Use x^3 as input for num_jk, with x as an int. {float(int(num_jk ** (1. / 3)))},{num_jk ** (1. / 3)}")
		edge_correction = self._box_jk_edge_correction_applies(jk_edge_correction, num_jk, corr_type, "multipoles")

		if temp_file_path == False:
			temp_storage = False
			temp_file_path = None
		else:
			temp_storage = True
		if temp_storage and temp_file_path == None:
			raise ValueError(
				"Input temp_file_path for faster computation. Do not want to save data temporarily? Input file_path_tree=False.")

		if self.data is not None and "RA" in self.data:
			raise TypeError("Given data is lightcone data (contains 'RA'). Use MeasureIALightcone instead.")

		if num_jk > 0:  # include covariance
			if corr_type == "gg":  # DD-only pair counting, skips shape/ellipticity computation
				if self.num_nodes > 1 and temp_storage:
					self._count_pairs_xi_r_mur_box_jk_multiprocessing(masks=masks, L_subboxes=L,
																	  dataset_name=dataset_name,
																	  return_output=False, rp_cut=rp_cut,
																	  num_nodes=self.num_nodes,
																	  jk_group_name=f"{dataset_name}_jk{num_jk}",
																	  chunk_size=chunk_size,
																	  temp_file_path=temp_file_path)
				elif temp_storage:
					self._count_pairs_xi_r_mur_box_jk_tree(masks=masks, L_subboxes=L, dataset_name=dataset_name,
														   return_output=False, rp_cut=rp_cut,
														   jk_group_name=f"{dataset_name}_jk{num_jk}")
				else:
					self._count_pairs_xi_r_mur_box_jk_brute(masks=masks, L_subboxes=L, dataset_name=dataset_name,
															return_output=False, rp_cut=rp_cut,
															jk_group_name=f"{dataset_name}_jk{num_jk}")
			elif self.num_nodes > 1 and temp_storage:
				self._measure_xi_r_mur_box_jk_multiprocessing(masks=masks, L_subboxes=L, dataset_name=dataset_name,
															  return_output=False, rp_cut=rp_cut,
															  num_nodes=self.num_nodes,
															  jk_group_name=f"{dataset_name}_jk{num_jk}",
															  chunk_size=chunk_size, ellipticity=ellipticity,
															  temp_file_path=temp_file_path)
			elif temp_storage:
				self._measure_xi_r_mur_box_jk_tree(masks=masks, L_subboxes=L, dataset_name=dataset_name,
												   return_output=False, rp_cut=rp_cut, ellipticity=ellipticity,
												   jk_group_name=f"{dataset_name}_jk{num_jk}")
			else:
				self._measure_xi_r_mur_box_jk_brute(masks=masks, L_subboxes=L, dataset_name=dataset_name,
													return_output=False, rp_cut=rp_cut, ellipticity=ellipticity,
													jk_group_name=f"{dataset_name}_jk{num_jk}")
			if edge_correction:
				self._apply_box_jk_edge_correction("multipoles", dataset_name, f"{dataset_name}_jk{num_jk}", L,
												   corr_type=corr_type, masks=masks, ellipticity=ellipticity,
												   rp_cut=rp_cut)
			self._measure_multipoles(corr_type=corr_type, dataset_name=dataset_name, return_output=False)
			for i in np.arange(num_jk):
				self._measure_multipoles(corr_type=corr_type, dataset_name=f"{dataset_name}_{i}",
										 jk_group_name=f"{dataset_name}_jk{num_jk}", return_output=False)
			corr_group = [m_name for _, m_name, _ in M_PRODUCTS[corr_type]]
			self._combine_jackknife_information(dataset_name=dataset_name, jk_group_name=f"{dataset_name}_jk{num_jk}",
												corr_group=corr_group, num_box=num_jk)
		else:  # no covariance
			if corr_type == "gg":  # DD-only pair counting, skips shape/ellipticity computation
				if self.num_nodes > 1 and temp_storage:
					self._count_pairs_xi_r_mur_box_multiprocessing(dataset_name=dataset_name,
																   temp_file_path=temp_file_path,
																   masks=masks, return_output=False, rp_cut=rp_cut,
																   num_nodes=self.num_nodes, chunk_size=chunk_size)
				elif temp_storage:
					self._count_pairs_xi_r_mur_box_tree(masks=masks, dataset_name=dataset_name,
														return_output=False, rp_cut=rp_cut)
				else:
					self._count_pairs_xi_r_mur_box_brute(masks=masks, dataset_name=dataset_name,
														 return_output=False, rp_cut=rp_cut)
			elif self.num_nodes > 1 and temp_storage:
				self._measure_xi_r_mur_box_multiprocessing(dataset_name=dataset_name, temp_file_path=temp_file_path,
														   masks=masks, return_output=False, rp_cut=rp_cut,
														   num_nodes=self.num_nodes,
														   chunk_size=chunk_size, ellipticity=ellipticity)
			elif temp_storage:
				self._measure_xi_r_mur_box_tree(masks=masks, dataset_name=dataset_name,
												return_output=False, rp_cut=rp_cut,
												ellipticity=ellipticity)
			else:
				self._measure_xi_r_mur_box_brute(masks=masks, dataset_name=dataset_name,
												 return_output=False, rp_cut=rp_cut, ellipticity=ellipticity)
			self._measure_multipoles(corr_type=corr_type, dataset_name=dataset_name, return_output=False)

		return

	@worker_pool.pooled
	def measure_xi_3d(self, dataset_name, corr_type, num_jk=0, temp_file_path=None, masks=None, chunk_size=1000,
					  jk_edge_correction=True):
		r"""Measures the 3D alignment statistics in bins of 3D separation r, including jackknife covariance if
		desired. Box only; needs 3D (M, 3) axis directions.

		For a shape galaxy with unit 3D major axis $\hat{a}$, a density galaxy in direction $\hat{r}$ and pair
		weight $w$, the pair sums are $S_{ED}(r) = \sum w [(\hat{a} \cdot \hat{r})^2 - 1/3]$ and, with axes on
		the density sample too, $S_{EE}(r) = \sum w [(\hat{a}_1 \cdot \hat{a}_2)^2 - 1/3]$. RR is the analytic
		periodic-box pair count of the spherical shell.

		Parameters
		----------
		dataset_name : str
			Name of the dataset in the output file.
		corr_type : str
			Which statistics to measure:

			- 'gg': $\xi_{gg}(r) = DD/RR - 1$.
			- 'g+': $\xi_{ED}(r) = S_{ED}/RR$. An orientation statistic: no ellipticity amplitude and no
			  responsivity, unlike the projected g+.
			- '++': $\xi_{EE}(r) = S_{EE}/RR$. Needs axis directions on the density sample.
			- 'both': 'gg' and 'g+'.
			- 'ED': the pair-weighted mean $ED(r) = S_{ED}/DD$ (halotools ``ed_3d``).
			- 'EE': the pair-weighted mean $EE(r) = S_{EE}/DD$ (halotools ``ee_3d``). Needs axis directions on
			  the density sample.
			- 'all': all five.
		num_jk : int, optional
			Number of jackknife regions (x^3, with x an int) for the covariance. Default is 0 (no covariance).
		temp_file_path : str, NoneType or bool, optional
			Path to where the data is temporarily stored, as in measure_xi_multipoles. False selects the brute
			backend.
		masks : dict or NoneType, optional
			Masks in the same form as the data dictionary. Default is None.
		chunk_size : int, optional
			Size of the chunks of data sent to each multiprocessing node.
		jk_edge_correction : bool, optional
			If True (default), the RR-normalised jackknife realisations ('gg', 'g+', '++') get the random terms
			a uniform random catalogue would give after removing the sub-box (analytic, infinite randoms): the
			exact union RR, the DR and RD terms for 'gg' ((DD - RD - SR + RR) / RR) and the shape-random term
			for 'g+' ((S_ED D - S_ED R) / RR). Requires r_max to be at most half the box. The pair-mean
			'ED' / 'EE' realisations involve no randoms and need no correction.

		Notes
		-----
		Output groups (under the snapshot group): '3d/xi_gg', '3d/xi_g_plus', '3d/xi_plus_plus', '3d/ED' and
		'3d/EE'; see the Output page of the documentation. The estimators, and their jackknife edge correction,
		are defined on the Estimator definitions page. The axis ratio 'q' and the line of sight 'LOS' are not
		used and may be omitted.
		"""
		masks = self.rename_input_keys(masks, self._input_name_map)
		L, edge_correction = self._validate_measure_3d_options(corr_type, num_jk, jk_edge_correction)
		# read by the backends, and by the multiprocessing workers through the pickled self
		self._corr_type_3d = corr_type

		if temp_file_path == False:
			temp_storage = False
			temp_file_path = None
		else:
			temp_storage = True
		if temp_storage and temp_file_path == None:
			raise ValueError(
				"Input temp_file_path for faster computation. Do not want to save data temporarily? Input "
				"temp_file_path=False.")

		if num_jk > 0:  # include covariance
			jk_group_name = f"{dataset_name}_jk{num_jk}"
			if corr_type == "gg":  # DD-only pair counting, reads no shapes
				if self.num_nodes > 1 and temp_storage:
					self._count_pairs_xi_r_3d_box_jk_multiprocessing(
						dataset_name, L, temp_file_path, masks=masks, jk_group_name=jk_group_name,
						chunk_size=chunk_size, num_nodes=self.num_nodes)
				elif temp_storage:
					self._count_pairs_xi_r_3d_box_jk_tree(dataset_name, L, masks=masks, jk_group_name=jk_group_name)
				else:
					self._count_pairs_xi_r_3d_box_jk_brute(dataset_name, L, masks=masks, jk_group_name=jk_group_name)
			elif self.num_nodes > 1 and temp_storage:
				self._measure_xi_r_3d_box_jk_multiprocessing(
					dataset_name, L, temp_file_path, masks=masks, jk_group_name=jk_group_name,
					chunk_size=chunk_size, num_nodes=self.num_nodes)
			elif temp_storage:
				self._measure_xi_r_3d_box_jk_tree(dataset_name, L, masks=masks, jk_group_name=jk_group_name)
			else:
				self._measure_xi_r_3d_box_jk_brute(dataset_name, L, masks=masks, jk_group_name=jk_group_name)
			if edge_correction:
				self._apply_box_jk_edge_correction_3d(dataset_name, jk_group_name, L, corr_type, masks=masks)
			self._combine_jackknife_information(dataset_name=dataset_name, jk_group_name=jk_group_name,
												corr_group=PRODUCTS_3D[corr_type], num_box=num_jk)
			return

		if corr_type == "gg":  # DD-only pair counting, reads no shapes
			if self.num_nodes > 1 and temp_storage:
				self._count_pairs_xi_r_3d_box_multiprocessing(dataset_name, temp_file_path, masks=masks,
															  chunk_size=chunk_size, num_nodes=self.num_nodes)
			elif temp_storage:
				self._count_pairs_xi_r_3d_box_tree(dataset_name, masks=masks)
			else:
				self._count_pairs_xi_r_3d_box_brute(dataset_name, masks=masks)
		elif self.num_nodes > 1 and temp_storage:
			self._measure_xi_r_3d_box_multiprocessing(dataset_name, temp_file_path, masks=masks,
													  chunk_size=chunk_size, num_nodes=self.num_nodes)
		elif temp_storage:
			self._measure_xi_r_3d_box_tree(dataset_name, masks=masks)
		else:
			self._measure_xi_r_3d_box_brute(dataset_name, masks=masks)
		return


	def measure_3pcf(self, dataset_name, corr_type, n_max=20, num_bins_theta=None, num_jk=0, temp_file_path=None,
					 masks=None, ellipticity='distortion', chunk_size=1000, responsivity=True, n_cov=2):
		r"""Measures the projected three-point correlations of a periodic box as multipoles in the angle between the
		two legs of each triangle. Box only.

		Each triangle has a vertex galaxy and two position-sample galaxies on its legs, at projected separations
		$r_1$ and $r_2$ (the object's ``r_bins``), each within $|\Pi| < \Pi_{max}$ of the vertex (the object's
		``pi_max``); the third side is unconstrained. With $\theta$ the angle from leg 1 to leg 2, the multipoles
		are $X(r_1, r_2, \theta) = \sum_n X_n(r_1, r_2) e^{in\theta}$.

		Parameters
		----------
		dataset_name : str
			Name of the dataset in the output file.
		corr_type : str
			Which statistics to measure:

			- 'gg+': $\Gamma_n$, the shape galaxy at the vertex (Vedder et al. 2026's ggI). The shape is projected
			  on the bisector of the two legs and each triangle carries $\epsilon e^{-2i\zeta} = e_+ - i e_\times$
			  (TreeCorr's sign): Re $\Gamma$ is the radial-positive + component, Im $\Gamma$ is *minus* the cross
			  component of the package's 2-point convention. Divided by the responsivity 2R.
			- 'ggg': $\zeta_n$, positions only.
			- 'both': both.
		n_max : int, optional
			Largest multipole; $n = -n_{max} \dots n_{max}$ are written. Default is 20.
		num_bins_theta : int or NoneType, optional
			If given, also write the bin-averaged $X(r_1, r_2, \theta)$ on that many equal $\theta$ bins in
			$[0, 2\pi)$, converted from the multipoles. Use $n_{max}$ well above it (the truncated sum rings).
		num_jk : int, optional
			Number of jackknife regions (x^3, with x an int). Default is 0 (no jackknife). Realisation k removes
			every triangle with a member in sub-box k (union deletion) and uses the analytic random terms of the
			remaining volume V (1 - 1/num_jk) with its own weight sums and responsivity. There is **no edge
			correction**: the random terms ignore the hole the deleted sub-box leaves, so the realisations are
			biased near its boundary (largest when r_max is not small next to the sub-box size), and so is their mean:
			use the full-sample statistic as the estimate and the jackknife only for its errors.
		n_cov : int or NoneType, optional
			With a jackknife, the covariance is written for the modes $|n| \le$ n_cov only (the full covariance of
			$(2n_{max}+1) n_r^2$ complex values is usually too large to store); the realisations are all written,
			so any other covariance can be built from them. None writes no covariance. Default is 2.
		temp_file_path : str, NoneType or bool, optional
			Path to where the data is temporarily stored, as in measure_xi_w. False selects the brute backend.
		masks : dict or NoneType, optional
			Masks in the same form as the data dictionary. Default is None.
		ellipticity : str, optional
			'distortion' or 'ellipticity', as in measure_xi_w. Default is 'distortion'.
		chunk_size : int, optional
			Number of vertices per multiprocessing task. Default is 1000.
		responsivity : bool, optional
			Divide the 'gg+' shapes by 2R, as measure_xi_w does. Default is True.

		Notes
		-----
		Estimators (analytic random terms of a uniform periodic box, no random catalogues; derived on the Estimator
		definitions page of the documentation, with the sign conventions and their relation to TreeCorr, Orpheus and
		Vedder et al. 2026 on the Conventions page):
		$\Gamma_n = (SDD - SRD - SDR)_n / RRR_0$ and $\zeta_n = [DDD - RDD - \delta_{n0}(DDR + DRD - 2RRR)]_n / RRR_0$,
		where $RDD$ is computed analytically from the data's pair counts. Output groups (under the snapshot group):
		'3pcf/gg_plus' and '3pcf/ggg', holding the statistic, every term, the mode indices ('_n') and the separation
		bin centres ('_r'); see the Output page of the documentation. 'ggg' needs r_max and pi_max at most a quarter
		of the box.

		With a jackknife, each group also holds '{dataset_name}_mean_{N}', '_jackknife_{N}' (std; complex, with the
		std of the real parts as its real part and that of the imaginary parts as its imaginary part),
		'_jackknife_cov_{N}' (the covariance of [Re X, Im X] of the modes '_jackknife_cov_n_{N}', each flattened in
		(n, r1, r2) order), and with θ bins '_binned_mean_{N}' and '_binned_jackknife_{N}'. The realisations, with
		all their terms, are in the subgroup '{dataset_name}_jk{N}' as '{dataset_name}_{k}{suffix}'.
		"""
		masks = self.rename_input_keys(masks, self._input_name_map)
		L = self._validate_measure_3pcf_options(corr_type, n_max, num_bins_theta, num_jk, responsivity, n_cov)
		# read by the backends, and by the multiprocessing workers through the pickled self
		self._opts_3pcf = dict(corr_type=corr_type, n_max=int(n_max), num_bins_theta=num_bins_theta,
							   ellipticity=ellipticity, responsivity=bool(responsivity),
							   n_cov=None if n_cov is None else int(n_cov))
		jk = dict(L_subboxes=L, jk_group_name=f"{dataset_name}_jk{num_jk}") if num_jk > 0 else {}

		if temp_file_path == False:
			temp_storage = False
			temp_file_path = None
		else:
			temp_storage = True
		if temp_storage and temp_file_path == None:
			raise ValueError(
				"Input temp_file_path for faster computation. Do not want to save data temporarily? Input "
				"temp_file_path=False.")

		if self.num_nodes > 1 and temp_storage:
			self._measure_3pcf_box_multiprocessing(dataset_name, temp_file_path, masks=masks, chunk_size=chunk_size,
												   num_nodes=self.num_nodes, **jk)
		elif temp_storage:
			self._measure_3pcf_box_tree(dataset_name, masks=masks, **jk)
		else:
			self._measure_3pcf_box_brute(dataset_name, masks=masks, **jk)
		return

if __name__ == "__main__":
	pass
