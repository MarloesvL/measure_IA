r"""Consolidated pair-accumulation kernel for the measure_IA counting loops.

See ``docs/REFACTOR_PLAN.md`` for the design. Every pair-counting loop in the package now
lives here; the eight backend classes (``MeasureWBox`` / ``MeasureMultipolesBox`` and their
``…Jackknife`` twins, ``MeasureWLightcone`` / ``MeasureMultipolesLightcone`` and their
``…Jackknife`` twins) are thin wrappers that prepare a sample, call one function here, and do
their own reduction / RR / HDF5 writing.

Structure:
    - ``prepare_box_samples`` / ``prepare_lightcone_samples`` — mask application and geometry
      (box: ``axis_direction``/``e`` size; lightcone: RA/DEC/z → 3D comoving via ``pyccl``,
      ``east``/``north`` sky basis, ``e = (e1, e2)`` pre-scaled by 1/(2R)) → a ``SampleSet``.
    - binnings: ``BoxRpPi`` / ``BoxRMuR`` (periodic box) and ``SkyRpPi`` / ``SkyRMuR``
      (lightcone, midpoint LOS ``n_LOS = (s1+s2)/|s1+s2|``), each exposing ``bin_pairs``.
    - shape-shape (``shapes="both"``): the density sample carries shapes as well, so each
      pair contributes the products ``e_+ e_+``, ``e_x e_x`` and the symmetrised
      ``e_+ e_x`` into ``Splus_Splus`` / ``Scross_Scross`` / ``Splus_Scross``. ``shapes=True``
      is unchanged by it, bit for bit.
    - 3D alignment (``shapes="3d"`` / ``"3d_both"``, box only, with the ``BoxR`` binning):
      each pair contributes ``(a.r)^2 - 1/3`` (ED) and, with ``"3d_both"``, also
      ``(a_1.a_2)^2 - 1/3`` (EE), for unit 3D major axes ``a`` and the unit 3D separation
      ``r``, into ``ED_D`` / ``EE`` (and their jackknife twins). No ellipticity, no
      responsivity. The projected branches are off in these modes.
    - ``accumulate`` — the pair loop. ``chunk_axis="shape"`` runs the box order (outer loop
      over shape chunks, positions queried per chunk); ``chunk_axis="position"`` runs the
      lightcone order (outer loop over position chunks, shapes queried). Backends ``"tree"``
      (KDTree ball query at the outer radius, bit-identical to the legacy) and ``"brute"``
      (full cross-join, same pairs → ``allclose``). ``shapes=False`` is the DD-only count_pairs path.
    - jackknife (``jk=True``): union-deletion per-realisation grids ``DD_jk`` /
      ``Splus_D_jk``. Box divides S+ by ``2R`` inline and applies per-realisation
      responsivity via ``compute_R_jk``; the lightcone bakes 1/(2R) into ``e`` and reduces by
      a plain delete-one, so it has no ``R_jk``. The chunked (outer) axis owns the "always"
      side of the deletion — shape for the box, position for the lightcone.
    - multiprocessing stays in the backend wrappers (SharedMemory, temp-file offload,
      ``Pool``); each worker calls ``accumulate`` single-process on its slice, reusing a
      parent-built tree (``pos_tree`` for the box, ``shape_tree`` for the lightcone).

Every public function here is pure with respect to its arguments except where noted
(``prepare_box_samples`` / ``prepare_lightcone_samples`` mutate the ``masks`` dict they are
given, matching the legacy in-place default-injection behaviour they replace).
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.spatial import KDTree
import pyccl as ccl


@dataclass
class SampleSet:
    """Position/weight/shape arrays for one measurement call, already masked.

    Fields mirror docs/REFACTOR_PLAN.md section 3.1. Box-only fields
    (``LOS_ind``, ``not_LOS``) are populated for the box geometry; the
    lightcone geometry (later migration steps) will add its own fields.
    """
    pos: np.ndarray
    pos_shape: np.ndarray
    weight: np.ndarray
    weight_shape: np.ndarray
    axis_direction: Optional[np.ndarray] = None
    e: Optional[np.ndarray] = None
    LOS_ind: Optional[int] = None
    not_LOS: Optional[np.ndarray] = None
    # jackknife patch indices (int, per galaxy); jk_pos is position-aligned (full),
    # jk_shape is shape-aligned (chunked like axis_direction/e). Only used when jk=True.
    jk_pos: Optional[np.ndarray] = None
    jk_shape: Optional[np.ndarray] = None
    # Lightcone geometry only (chunk_axis="position"): local sky basis at each position
    # (east/north, N,3) for the ellipticity-angle projection, and n_pos (N,3, radial unit
    # vector). For the lightcone families ``e`` is (M,2) = (e1,e2) pre-scaled by 1/(2R).
    east: Optional[np.ndarray] = None
    north: Optional[np.ndarray] = None
    n_pos: Optional[np.ndarray] = None
    # Lightcone, shape-aligned (M,3): the shape sample's own tangent basis. Every shape is
    # projected in its *own* frame, the one its e1/e2 are defined in (see ``accumulate``).
    east_shape: Optional[np.ndarray] = None
    north_shape: Optional[np.ndarray] = None
    # Shape-shape (``shapes="both"``) only: the *density* sample carries shapes too, so
    # every field above that describes the shape sample gets a position-aligned twin.
    # Box: ``axis_direction_pos`` (N,2) unit projected semi-major axes, ``e_pos`` (N,).
    # Lightcone: ``e_pos`` (N,2) = (e1,e2) pre-scaled by 1/(2R).
    axis_direction_pos: Optional[np.ndarray] = None
    e_pos: Optional[np.ndarray] = None
    # 3D alignment modes (``shapes="3d"``/``"3d_both"``): ``axis_direction`` is then the (M,3)
    # unit 3D major axis and ``axis_direction_pos`` the (N,3) one of the density sample (EE
    # only); ``e``/``e_pos`` stay None, and ``LOS_ind``/``not_LOS`` are None when the data
    # carries no line of sight.


@dataclass
class Grids:
    """Accumulated pair-count grids. ``Splus_D``/``Scross_D`` are None when
    the caller requested ``shapes=False`` (DD-only / count_pairs paths). The
    per-realisation jackknife grids ``DD_jk``/``Splus_D_jk`` are None unless
    ``jk=True`` (and ``Splus_D_jk`` also requires ``shapes=True``). ``Splus_D_jk``
    stores the *raw* (un-responsivity-divided) S+ contribution — responsivity is
    applied later in the reduction, matching the legacy jk grids.

    The ``*_gal`` fields carry the same sums resolved *per shape galaxy* and are
    None unless ``per_galaxy=True``; see ``accumulate`` for their axes and for the
    ``*_gal_jk`` position-patch decomposition."""
    DD: np.ndarray
    Splus_D: Optional[np.ndarray] = None
    Scross_D: Optional[np.ndarray] = None
    DD_jk: Optional[np.ndarray] = None
    Splus_D_jk: Optional[np.ndarray] = None
    # Shape-shape (``shapes="both"``) products, None otherwise. ``Splus_Splus`` and
    # ``Scross_Scross`` are the two II signals; ``Splus_Scross`` is the symmetrised
    # parity-odd null. As with ``Splus_D``/``Splus_D_jk``, the full-sample grids carry
    # the responsivity division and the ``_jk`` twins store the raw sums, because the
    # per-realisation responsivity is only known at reduction time.
    Splus_Splus: Optional[np.ndarray] = None
    Scross_Scross: Optional[np.ndarray] = None
    Splus_Scross: Optional[np.ndarray] = None
    Splus_Splus_jk: Optional[np.ndarray] = None
    Scross_Scross_jk: Optional[np.ndarray] = None
    Splus_Scross_jk: Optional[np.ndarray] = None
    DD_gal: Optional[np.ndarray] = None
    Splus_D_gal: Optional[np.ndarray] = None
    DD_gal_jk: Optional[np.ndarray] = None
    Splus_D_gal_jk: Optional[np.ndarray] = None
    # sparse (per_galaxy_jk_sparse) form of the two arrays above: values for only the
    # patches a galaxy actually has pairs in, with the shared patch index array.
    gal_jk_patches: Optional[np.ndarray] = None
    DD_gal_jk_values: Optional[np.ndarray] = None
    Splus_D_gal_jk_values: Optional[np.ndarray] = None
    # 3D alignment (``shapes="3d"``/``"3d_both"``), None otherwise: the pair sums of
    # (a.r)^2 - 1/3 (ED) and (a_1.a_2)^2 - 1/3 (EE), with union-deletion jackknife twins.
    # Unlike S+D there is no responsivity, so the full and _jk grids hold the same raw sums.
    ED_D: Optional[np.ndarray] = None
    EE: Optional[np.ndarray] = None
    ED_D_jk: Optional[np.ndarray] = None
    EE_jk: Optional[np.ndarray] = None


def shape_mode(shapes):
    """Normalise the ``shapes`` argument to ``(want_shapes, want_shape_shape)``.

    ``shapes`` is ``False`` (DD-only), ``True`` (shape-position terms) or the string
    ``"both"`` (shape-position *and* shape-shape). ``"both"`` implies ``True``: the
    shape-shape grids are accumulated alongside the ordinary S+D ones, in the same pass.
    """
    if isinstance(shapes, str):
        if shapes in SHAPES_3D:
            # the 3D modes switch the projected branches off; see ``mode_3d``
            return False, False
        if shapes != "both":
            raise ValueError(
                f"pair_kernel: shapes must be True, False or 'both' (projected), or '3d' / '3d_both' "
                f"(3D alignment); got {shapes!r}.")
        return True, True
    return bool(shapes), False


#: ``shapes`` values of the 3D alignment modes: "3d" accumulates ED, "3d_both" ED and EE.
SHAPES_3D = ("3d", "3d_both")


def mode_3d(shapes):
    """Normalise the ``shapes`` argument to ``(want_ED, want_EE)`` for the 3D modes.

    ``"3d"`` gives ``(True, False)`` and ``"3d_both"`` gives ``(True, True)``; every other
    value (the projected modes) gives ``(False, False)``. EE implies ED: it needs the same
    shape-sample axes, and the extra product costs almost nothing in the same pass.
    """
    if isinstance(shapes, str) and shapes in SHAPES_3D:
        return True, shapes == "3d_both"
    return False, False


def prepare_box_samples(data, masks, Num_position, Num_shape, *, shapes, ellipticity, base,
                        require_full_masks=False):
    """Apply masks and compute per-galaxy ellipticity size for a Box measurement.

    Reproduces, verbatim, the mask-application and ``e`` computation shared by
    every Box (rp, pi) / (r, mu_r) counting method: mask defaulting rules
    (``Position``/``Position_shape_sample`` masks default to "select all";
    ``weight``/``weight_shape_sample`` default to the coordinate mask and are
    written back into ``masks`` in place, matching the legacy fallback-default
    behaviour other code paths rely on), then ``e = f(q)`` for the requested
    ellipticity definition.

    ``require_full_masks`` selects the mask-indexing convention: the non-jk methods
    default a missing ``Position``/``Position_shape_sample``/``Axis_Direction``/``q``
    mask (``.get`` with "select all" / coordinate-mask fallbacks), whereas the box
    jackknife methods index ``masks["Position"]`` etc. **directly** and raise KeyError
    on a partial dict — pass ``require_full_masks=True`` to reproduce that (see
    REFACTOR_PLAN.md section 3.1). ``weight``/``weight_shape_sample`` still default to
    the coordinate mask in both modes.

    Parameters
    ----------
    data : dict
        The object's ``self.data``.
    masks : dict or None
        Per-call mask dict; mutated in place to inject default ``weight``/
        ``weight_shape_sample`` masks when absent (legacy behaviour).
    Num_position, Num_shape : int
        Full (unmasked) sample sizes, used as the default "select all" mask length.
    shapes : bool or str
        If False, skip ``Axis_Direction``/``q``/``e`` (DD-only / count_pairs paths).
        ``"both"`` additionally reads the *density* sample's shapes from
        ``Axis_Direction_density_sample`` / ``q_density_sample`` and fills
        ``axis_direction_pos`` / ``e_pos``, for the shape-shape correlation.
        ``"3d"`` reads the (M,3) ``Axis_Direction`` and fills ``axis_direction`` with unit 3D
        major axes (no ``q``, no ``e``); ``"3d_both"`` also reads the (N,3)
        ``Axis_Direction_density_sample`` into ``axis_direction_pos``, for EE.
    ellipticity : str
        'distortion' or 'ellipticity'; see ``MeasureIABase.get_ellipticity``.
    base : object
        The calling instance (unused today; accepted for interface symmetry
        with future steps that need e.g. responsivity_correction here).

    Returns
    -------
    SampleSet
    """
    ed, ee = mode_3d(shapes)
    shapes, shape_shape = shape_mode(shapes)
    axis_direction_pos_v = q_pos = None
    axis3_v = axis3_pos_v = None
    if masks is None:
        positions = data["Position"]
        positions_shape_sample = data["Position_shape_sample"]
        weight = data["weight"]
        weight_shape = data["weight_shape_sample"]
        axis_direction_v = data["Axis_Direction"] if shapes else None
        q = data["q"] if shapes else None
        if shape_shape:
            axis_direction_pos_v = data["Axis_Direction_density_sample"]
            q_pos = data["q_density_sample"]
        if ed:
            axis3_v = data["Axis_Direction"]
        if ee:
            axis3_pos_v = data["Axis_Direction_density_sample"]
    else:
        if require_full_masks:
            pos_mask = masks["Position"]
            shape_mask = masks["Position_shape_sample"]
        else:
            pos_mask = masks.get("Position", np.ones(Num_position, dtype=bool))
            shape_mask = masks.get("Position_shape_sample", np.ones(Num_shape, dtype=bool))
        positions = data["Position"][pos_mask]
        positions_shape_sample = data["Position_shape_sample"][shape_mask]
        if "weight" not in masks:
            masks["weight"] = pos_mask
        if "weight_shape_sample" not in masks:
            masks["weight_shape_sample"] = shape_mask
        weight = data["weight"][masks["weight"]]
        weight_shape = data["weight_shape_sample"][masks["weight_shape_sample"]]
        if shapes:
            if require_full_masks:
                dir_mask = masks["Axis_Direction"]
                q_mask = masks["q"]
            else:
                dir_mask = masks.get("Axis_Direction", shape_mask)
                q_mask = masks.get("q", shape_mask)
            axis_direction_v = data["Axis_Direction"][dir_mask]
            q = data["q"][q_mask]
        else:
            axis_direction_v = None
            q = None
        if shape_shape:
            # The density sample's shape masks default to its coordinate mask in both
            # modes: they are new keys, so no legacy caller can be relying on
            # require_full_masks raising for them.
            axis_direction_pos_v = data["Axis_Direction_density_sample"][
                masks.get("Axis_Direction_density_sample", pos_mask)]
            q_pos = data["q_density_sample"][masks.get("q_density_sample", pos_mask)]
        if ed:
            # same mask conventions as the projected axes, without q (the 3D statistics use none)
            if require_full_masks:
                axis3_mask = masks["Axis_Direction"]
            else:
                axis3_mask = masks.get("Axis_Direction", shape_mask)
            axis3_v = data["Axis_Direction"][axis3_mask]
        if ee:
            axis3_pos_v = data["Axis_Direction_density_sample"][
                masks.get("Axis_Direction_density_sample", pos_mask)]

    def _unit_axis_and_e(axis_v, q_v):
        axis_len = np.sqrt(np.sum(axis_v ** 2, axis=1))
        axis = (axis_v.transpose() / axis_len).transpose()
        if ellipticity == 'distortion':
            e_ = (1 - q_v ** 2) / (1 + q_v ** 2)
        elif ellipticity == 'ellipticity':
            e_ = (1 - q_v) / (1 + q_v)
        else:
            raise ValueError("Invalid value for ellipticity. Choose 'distortion' or 'ellipticity'.")
        return axis, e_

    axis_direction = None
    e = None
    axis_direction_pos = None
    e_pos = None
    if shapes:
        axis_direction, e = _unit_axis_and_e(axis_direction_v, q)
    if shape_shape:
        axis_direction_pos, e_pos = _unit_axis_and_e(axis_direction_pos_v, q_pos)
    if ed:
        axis_direction = axis3_v / np.linalg.norm(axis3_v, axis=1)[:, None]
    if ee:
        axis_direction_pos = axis3_pos_v / np.linalg.norm(axis3_pos_v, axis=1)[:, None]

    # A catalogue with 3D axes need not carry a line of sight (the 3D statistics use none);
    # every projected catalogue does, as the input checks enforce.
    LOS_ind = data.get("LOS")
    not_LOS = (np.array([0, 1, 2])[np.isin([0, 1, 2], LOS_ind, invert=True)]
               if LOS_ind is not None else None)

    # The analytic RR normalisation, after masking. The pair counts are weighted, so RR is
    # built from the samples' weight sums rather than their sizes, and the self-pairs are
    # removed by weight too: a shape galaxy cannot pair with itself, and the pair loop
    # already drops that self-pair because the separation window starts at r_min > 0.
    # Recorded on the caller so every RR call in the backends uses one consistent value.
    # Imported here rather than at module scope to keep the import graph acyclic.
    from .measure_IA_base import weight_sum, overlap_weight, overlap_override_weight
    base.sum_w_position = weight_sum(weight)
    base.sum_w_shape = weight_sum(weight_shape)
    override = getattr(base, "_num_overlap_override", None)
    base.num_overlap = (overlap_override_weight(override, weight, weight_shape)
                        if override is not None
                        else overlap_weight(positions, positions_shape_sample,
                                            weight, weight_shape)[0])

    return SampleSet(
        pos=positions, pos_shape=positions_shape_sample,
        weight=weight, weight_shape=weight_shape,
        axis_direction=axis_direction, e=e,
        axis_direction_pos=axis_direction_pos, e_pos=e_pos,
        LOS_ind=LOS_ind, not_LOS=not_LOS,
    )


def prepare_lightcone_samples(data, masks, *, shapes, cosmology, over_h,
                              responsivity_correction, base, print_num=True):
    """Apply masks and build the 3D comoving sky geometry for a Lightcone measurement.

    Reproduces, verbatim, the shared head of every lightcone (rp, pi) / (r, mu_r) counting
    method: RA/DEC/Redshift/e1/e2 mask-application (direct ``masks["RA"]``-style indexing —
    a partial dict raises KeyError, as in the legacy; ``weight``/``weight_shape_sample``
    default to the ``RA``/``RA_shape_sample`` coordinate masks and are written back into
    ``masks`` in place), redshift → comoving distance via ``pyccl`` (default cosmology when
    None; ``over_h`` scales by ``h``), the unit-sphere direction vectors, the position/shape
    comoving vectors ``s_pos``/``s_shape``, and — for ``shapes=True`` — the per-shape
    ellipticity ``e = (e1, e2)`` **pre-scaled by 1/(2R)** when ``responsivity_correction``
    (responsivity is baked into ``e`` here, not divided in the pair loop, unlike the box
    families — REFACTOR_PLAN.md section 3.2), plus the local ``east``/``north`` sky basis at
    each position and ``east_shape``/``north_shape`` at each shape.

    ``SampleSet`` layout for the lightcone geometry: ``pos = s_pos`` (N,3), ``pos_shape =
    s_shape`` (M,3), ``weight``/``weight_shape``; and when ``shapes``: ``e`` (M,2), ``east``
    (N,3), ``north`` (N,3), ``n_pos`` (N,3), ``east_shape`` (M,3), ``north_shape`` (M,3).

    Parameters
    ----------
    data : dict
        The object's ``self.data``.
    masks : dict or None
        Per-call mask dict; mutated in place to inject default ``weight``/
        ``weight_shape_sample`` masks when absent (legacy behaviour).
    shapes : bool or str
        If False, skip ``e1``/``e2``/responsivity and the ``east``/``north`` bases
        (DD-only / count_pairs paths). ``"both"`` additionally reads the *density*
        sample's shapes from ``e1_density_sample``/``e2_density_sample`` into ``e_pos``
        (responsivity-scaled with its own R), for the shape-shape correlation.
    cosmology : pyccl.Cosmology or None
        Cosmology for redshift→comoving distance; a fixed default is built (and, when
        ``print_num``, announced) if None, matching the legacy.
    over_h : bool
        If True, multiply comoving distances by ``h`` (positions in cMpc/h).
    responsivity_correction : bool
        If True (and ``shapes``), pre-scale ``e1, e2`` by ``1/(2R)`` with ``R`` the
        weighted responsivity over the shape sample. Note the lightcone default is False
        (unlike the box families) — pass ``getattr(self, "responsivity_correction", False)``.
    base : object
        The calling instance (accepted for interface symmetry; unused here).
    print_num : bool
        Gate on the "No cosmology given" informational print, matching the legacy.

    Returns
    -------
    SampleSet
    """
    if mode_3d(shapes)[0]:
        raise ValueError("pair_kernel: the 3D alignment modes ('3d', '3d_both') are box-only.")
    shapes, shape_shape = shape_mode(shapes)
    e1_pos = e2_pos = None
    if masks is None:
        redshift = data["Redshift"]
        redshift_shape_sample = data["Redshift_shape_sample"]
        RA = data["RA"]
        RA_shape_sample = data["RA_shape_sample"]
        DEC = data["DEC"]
        DEC_shape_sample = data["DEC_shape_sample"]
        weight = data["weight"]
        weight_shape = data["weight_shape_sample"]
        if shapes:
            e1 = data["e1"]
            e2 = data["e2"]
        if shape_shape:
            e1_pos = data["e1_density_sample"]
            e2_pos = data["e2_density_sample"]
    else:
        redshift = data["Redshift"][masks["Redshift"]]
        redshift_shape_sample = data["Redshift_shape_sample"][masks["Redshift_shape_sample"]]
        RA = data["RA"][masks["RA"]]
        RA_shape_sample = data["RA_shape_sample"][masks["RA_shape_sample"]]
        DEC = data["DEC"][masks["DEC"]]
        DEC_shape_sample = data["DEC_shape_sample"][masks["DEC_shape_sample"]]
        if shapes:
            e1 = data["e1"][masks["e1"]]
            e2 = data["e2"][masks["e2"]]
        if shape_shape:
            # New keys, so they default to the RA coordinate mask rather than raising.
            e1_pos = data["e1_density_sample"][masks.get("e1_density_sample", masks["RA"])]
            e2_pos = data["e2_density_sample"][masks.get("e2_density_sample", masks["RA"])]
        if "weight" not in masks:
            masks["weight"] = masks["RA"]
        if "weight_shape_sample" not in masks:
            masks["weight_shape_sample"] = masks["RA_shape_sample"]
        weight = data["weight"][masks["weight"]]
        weight_shape = data["weight_shape_sample"][masks["weight_shape_sample"]]

    Num_position = len(RA)

    if cosmology is None:
        cosmology = ccl.Cosmology(Omega_c=0.225, Omega_b=0.045, sigma8=0.8, h=0.7, n_s=1.0)
        if print_num:
            print("No cosmology given, using Omega_m=0.27, Omega_b=0.045, sigma8=0.8, h=0.7, n_s=1.")
    h = cosmology["h"]

    LOS_all = ccl.comoving_radial_distance(cosmology, 1 / (1 + redshift))
    LOS_all_shape_sample = ccl.comoving_radial_distance(cosmology, 1 / (1 + redshift_shape_sample))
    if over_h:
        LOS_all *= h
        LOS_all_shape_sample *= h

    e = None
    east = None
    north = None
    e_pos = None
    east_shape = None
    north_shape = None
    if shapes:
        if responsivity_correction:
            R = sum(weight_shape * (1 - (e1 ** 2 + e2 ** 2) / 2.0)) / sum(weight_shape)
            e1, e2 = e1 / (2 * R), e2 / (2 * R)
        e = np.array([e1, e2]).transpose()
    if shape_shape:
        # The density sample gets its own responsivity, computed over its own weights --
        # the two samples generally have different shape-noise properties, and in the
        # auto case (same catalogue in both slots) this reduces to the same number.
        if responsivity_correction:
            R_pos = sum(weight * (1 - (e1_pos ** 2 + e2_pos ** 2) / 2.0)) / sum(weight)
            e1_pos, e2_pos = e1_pos / (2 * R_pos), e2_pos / (2 * R_pos)
        e_pos = np.array([e1_pos, e2_pos]).transpose()

    RA_rad = RA / 180 * np.pi
    RA_shape_sample_rad = RA_shape_sample / 180 * np.pi
    DEC_rad = DEC / 180 * np.pi
    DEC_shape_sample_rad = DEC_shape_sample / 180 * np.pi
    n_shape = np.array([np.cos(DEC_shape_sample_rad) * np.cos(RA_shape_sample_rad),
                        np.cos(DEC_shape_sample_rad) * np.sin(RA_shape_sample_rad),
                        np.sin(DEC_shape_sample_rad)]).transpose()
    s_shape = n_shape * np.array([LOS_all_shape_sample]).transpose()
    n_pos = np.array([np.cos(DEC_rad) * np.cos(RA_rad),
                      np.cos(DEC_rad) * np.sin(RA_rad),
                      np.sin(DEC_rad)]).transpose()
    if shapes:
        east = np.array([-np.sin(RA_rad), np.cos(RA_rad), np.zeros(Num_position)]).transpose()
        north = np.array([
            -np.sin(DEC_rad) * np.cos(RA_rad),
            -np.sin(DEC_rad) * np.sin(RA_rad),
            np.cos(DEC_rad)
        ]).transpose()
        # Each shape is projected in its *own* tangent frame -- the frame its e1/e2 are
        # defined in -- so the shape sample needs the basis too. (The position basis above
        # serves the density member of a shape-shape pair.)
        east_shape = np.array([-np.sin(RA_shape_sample_rad), np.cos(RA_shape_sample_rad),
                               np.zeros(len(RA_shape_sample_rad))]).transpose()
        north_shape = np.array([
            -np.sin(DEC_shape_sample_rad) * np.cos(RA_shape_sample_rad),
            -np.sin(DEC_shape_sample_rad) * np.sin(RA_shape_sample_rad),
            np.cos(DEC_shape_sample_rad)
        ]).transpose()
    s_pos = np.array([LOS_all]).transpose() * n_pos

    return SampleSet(
        pos=s_pos, pos_shape=s_shape,
        weight=weight, weight_shape=weight_shape,
        e=e, east=east, north=north, n_pos=n_pos,
        e_pos=e_pos, east_shape=east_shape, north_shape=north_shape,
    )


def _identity(x):
    return x


def separation_bin_scale(base):
    """Transform and bin width that turn a separation length into its ``r_bins`` index.

    The index is ``floor(f(r) / width - f(r_bins[0]) / width)``, with ``f = log10`` for
    ``base.binning == "log"`` (bins of equal width in ``log10 r``) and the identity for
    ``"linear"``. Bases without a ``binning`` attribute are treated as log-binned.
    """
    if getattr(base, "binning", "log") == "log":
        transform = np.log10
    else:
        transform = _identity
    width = (transform(base.r_max) - transform(base.r_min)) / base.num_bins_r
    return transform, width


class BoxRpPi:
    """(rp, pi) grid binning for a periodic Cartesian box.

    Clamping convention (box family, see REFACTOR_PLAN.md section 3.2): an
    index landing exactly on the upper edge (``== num_bins``) is folded back
    into the last bin.
    """

    def __init__(self, base):
        self.r_min = base.r_min
        self.r_max = base.r_max
        self.r_bins = base.r_bins
        self.pi_bins = base.pi_bins
        self.num_bins_r = base.num_bins_r
        self.num_bins_pi = base.num_bins_pi
        self.r_transform, self.sub_box_len_r = separation_bin_scale(base)
        self.sub_box_len_pi = (base.pi_bins[-1] - base.pi_bins[0]) / base.num_bins_pi
        # Candidate region: either the 3D ball enclosing the (rp <= r_max,
        # |pi| <= pi_max) cylinder this binning selects, or the 2D projection of
        # that cylinder. Both are supersets of what bin_pairs keeps, so the pair
        # set is identical either way and only the wasted work differs -- pick
        # whichever is smaller:
        #
        #   ball      (4/3) q^3,  q = sqrt(r_max^2 + pi_max^2)
        #   cylinder  r_max^2 * L    (the full box depth, because a 2D query
        #                             cannot constrain the line of sight at all)
        #
        # The ball wins whenever the box is deep enough -- the usual case, and
        # increasingly so as boxes grow, which is what removes the superlinear
        # scaling. The cylinder wins when pi_max is large next to the box:
        # measured at pi_max=60 in a 205 Mpc/h box, the ball would be 4.1x worse.
        ball_r = np.sqrt(base.r_max ** 2 + base.pi_bins[-1] ** 2)
        boxsize = getattr(base, "boxsize", None)
        if boxsize:
            self.tree_is_3d = bool((4.0 / 3.0) * ball_r ** 3 < base.r_max ** 2 * boxsize)
        else:
            # no box depth to compare against: the ball is bounded, the
            # projected query is not, so prefer the ball
            self.tree_is_3d = True
        self.query_r_max = ball_r if self.tree_is_3d else base.r_max

    def tree_coords(self, coords, not_LOS):
        """Coordinates the KDTree is built/queried on: the full 3D positions.

        This binning selects a cylinder — projected separation within ``r_max``,
        line-of-sight separation within ``pi_max`` — and the obvious tree for that
        is a 2D one on the projection, which is what this used to build. The
        trouble is that a 2D query cannot constrain the line of sight at all, so
        it returns every neighbour in a cylinder through the *entire box depth*
        and ``bin_pairs`` then discards the ones outside the pi window. The cost
        of that grows with the box: candidates per galaxy went 88.8 -> 134.4 ->
        210.4 across three decades at fixed number density, where the (r, mu_r)
        binning stayed flat at ~19 (benchmarks/FINDINGS.md F2), and it left this
        the only measurement path with a superlinear scaling exponent (1.12
        against 1.00-1.03 elsewhere) after the spatial-ordering fix (F5).

        Querying a 3D ball of radius ``sqrt(r_max^2 + pi_max^2)`` instead bounds
        the cylinder exactly: every pair the binning keeps lies inside that ball,
        so the surviving pair set is unchanged, and the ball no longer scales
        with the box. SkyRpPi has always done this; the box was the outlier.

        The ball is not universally better: it grows with ``pi_max`` while the
        cylinder grows with the box depth, so a wide ``pi_max`` in a shallow box
        is cheaper to query in projection. ``__init__`` compares the two volumes
        and sets ``tree_is_3d``, which is what this returns on. Both regions are
        supersets of the pairs ``bin_pairs`` keeps, so the choice cannot change
        the result -- only how much work is discarded.
        """
        return coords if self.tree_is_3d else coords[:, not_LOS]

    def bin_pairs(self, separation, not_LOS, LOS_ind):
        """Bin one shape galaxy's separations to its candidate position neighbours.

        Parameters
        ----------
        separation : (K, 3) ndarray
            ``position_shape[n] - position[candidates]``, already periodicity-wrapped.
        not_LOS : ndarray
            The two axis indices that are not the line-of-sight axis.
        LOS_ind : int
            The line-of-sight axis index.

        Returns
        -------
        mask : (K,) bool ndarray
            Which of the K candidates fall inside the (rp, pi) window.
        ind_r, ind_pi : (mask.sum(),) int ndarrays
            Bin indices for the surviving pairs, in the same order as
            ``separation[mask]``.
        projected_sep : (K, 2) ndarray
            ``separation[:, not_LOS]``, for reuse by the ellipticity-angle calc.
        separation_len : (K,) ndarray
            Projected separation length, for reuse by the ellipticity-angle calc.
        """
        projected_sep = separation[:, not_LOS]
        LOS = separation[:, LOS_ind]
        separation_len = np.sqrt(np.sum(projected_sep ** 2, axis=1))
        mask = (separation_len >= self.r_bins[0]) * (separation_len < self.r_bins[-1]) * \
               (LOS >= self.pi_bins[0]) * (LOS < self.pi_bins[-1])
        ind_r = np.floor(
            self.r_transform(separation_len[mask]) / self.sub_box_len_r
            - self.r_transform(self.r_bins[0]) / self.sub_box_len_r
        )
        ind_r = np.array(ind_r, dtype=int)
        ind_pi = np.floor(
            LOS[mask] / self.sub_box_len_pi - self.pi_bins[0] / self.sub_box_len_pi
        )
        ind_pi = np.array(ind_pi, dtype=int)
        if np.any(ind_pi == self.num_bins_pi):
            ind_pi[ind_pi >= self.num_bins_pi] -= 1
        if np.any(ind_r == self.num_bins_r):
            ind_r[ind_r >= self.num_bins_r] -= 1
        return mask, ind_r, ind_pi, projected_sep, separation_len


class BoxRMuR:
    """(r, mu_r) grid binning for a periodic Cartesian box (multipoles).

    Unlike ``BoxRpPi``, the separation bin ``r`` is the *full 3D* separation length
    and ``mu_r = LOS / r``; the KDTree therefore operates on the full 3D coordinates
    (``tree_coords`` returns ``coords`` unchanged). An ``rp_cut`` on the projected
    (2D) separation length is applied inside the window mask. The ``mu_r`` sub-bin
    length is ``2.0 / num_bins_pi`` (mu_r runs over [-1, 1] with ``num_bins_pi`` bins).
    Same clamp convention as ``BoxRpPi`` (an index landing on ``num_bins`` folds into
    the last bin).
    """

    def __init__(self, base, rp_cut=0.0):
        self.r_min = base.r_min
        self.r_max = base.r_max
        self.r_bins = base.r_bins
        self.mu_r_bins = base.mu_r_bins
        self.num_bins_r = base.num_bins_r
        self.num_bins_pi = base.num_bins_pi
        self.rp_cut = rp_cut
        self.r_transform, self.sub_box_len_r = separation_bin_scale(base)
        self.sub_box_len_mu_r = 2.0 / base.num_bins_pi
        # the r-window is the 3D separation, so the ball is just r_max
        self.query_r_max = base.r_max

    def tree_coords(self, coords, not_LOS):
        """Coordinates the KDTree is built/queried on: the full 3D positions, since the
        (r, mu_r) r-window is the 3D separation."""
        return coords

    def bin_pairs(self, separation, not_LOS, LOS_ind):
        """Bin one shape galaxy's separations to its candidate position neighbours.

        Returns ``(mask, ind_r, ind_mu_r, projected_sep, projected_len)`` where
        ``projected_sep``/``projected_len`` are the 2D projection and its length, used
        by ``accumulate`` for the ellipticity-angle calc (identical to the (rp, pi)
        family). ``ind_r`` is binned on the 3D separation length; ``ind_mu_r`` on
        ``mu_r = LOS / r_3d``. The window keeps pairs with projected length > rp_cut and
        3D length in ``[r_bins[0], r_bins[-1])``.
        """
        projected_sep = separation[:, not_LOS]
        LOS = separation[:, LOS_ind]
        projected_len = np.sqrt(np.sum(projected_sep ** 2, axis=1))
        separation_len = np.sqrt(np.sum(separation ** 2, axis=1))
        with np.errstate(invalid='ignore'):
            mu_r = LOS / separation_len
        mask = (
            (projected_len > self.rp_cut)
            * (separation_len >= self.r_bins[0])
            * (separation_len < self.r_bins[-1])
        )
        ind_r = np.floor(
            self.r_transform(separation_len[mask]) / self.sub_box_len_r
            - self.r_transform(self.r_bins[0]) / self.sub_box_len_r
        )
        ind_r = np.array(ind_r, dtype=int)
        ind_mu_r = np.floor(
            mu_r[mask] / self.sub_box_len_mu_r - self.mu_r_bins[0] / self.sub_box_len_mu_r
        )
        ind_mu_r = np.array(ind_mu_r, dtype=int)
        if np.any(ind_mu_r == self.num_bins_pi):
            ind_mu_r[ind_mu_r >= self.num_bins_pi] -= 1
        if np.any(ind_r == self.num_bins_r):
            ind_r[ind_r >= self.num_bins_r] -= 1
        return mask, ind_r, ind_mu_r, projected_sep, projected_len


class BoxR:
    """3D separation shells for a periodic Cartesian box (3D alignment statistics).

    Bins pairs in the full 3D separation ``r`` only; there is no line of sight. The second
    grid axis is a single dummy bin (``num_bins_pi = 1``) so the grids keep the
    ``(num_bins_r, num_bins_pi)`` layout of ``Grids`` and the jackknife machinery.

    Not a ``BoxRMuR`` with one mu bin: that window also requires
    ``projected_len > rp_cut``, which with ``rp_cut = 0`` still drops pairs lying exactly
    along the line-of-sight axis. Same clamp convention as the other box binnings (an index
    landing on ``num_bins_r`` folds into the last bin).
    """

    def __init__(self, base):
        self.r_min = base.r_min
        self.r_max = base.r_max
        self.r_bins = base.r_bins
        self.num_bins_r = base.num_bins_r
        self.num_bins_pi = 1
        self.r_transform, self.sub_box_len_r = separation_bin_scale(base)
        self.query_r_max = base.r_max

    def tree_coords(self, coords, not_LOS):
        """The full 3D positions (``not_LOS`` is ignored; it may be None)."""
        return coords

    def bin_pairs(self, separation, not_LOS, LOS_ind):
        """Bin one shape galaxy's separations to its candidate position neighbours.

        Returns ``(mask, ind_r, ind_pi, separation, separation_len)``: the window
        ``r_bins[0] <= |s| < r_bins[-1]``, the r-bin indices and all-zero second-axis
        indices of the surviving pairs, and the full 3D separations and their lengths
        (for *all* K candidates, like the other binnings' last two outputs), which the 3D
        alignment branch uses for the unit separation. ``not_LOS``/``LOS_ind`` are ignored.
        """
        separation_len = np.sqrt(np.sum(separation ** 2, axis=1))
        mask = (separation_len >= self.r_bins[0]) * (separation_len < self.r_bins[-1])
        ind_r = np.floor(
            self.r_transform(separation_len[mask]) / self.sub_box_len_r
            - self.r_transform(self.r_bins[0]) / self.sub_box_len_r
        )
        ind_r = np.array(ind_r, dtype=int)
        if np.any(ind_r == self.num_bins_r):
            ind_r[ind_r >= self.num_bins_r] -= 1
        ind_pi = np.zeros(len(ind_r), dtype=int)
        return mask, ind_r, ind_pi, separation, separation_len


class SkyRpPi:
    """(rp, pi) grid binning for a lightcone (RA, DEC, z → 3D comoving) sky.

    The line-of-sight direction is the pair *midpoint* radial direction
    ``n_LOS = (s_pos + s_shape) / |s_pos + s_shape|``; ``LOS = s . n_LOS`` is the signed
    line-of-sight separation (``pi`` runs over ``[-pi_max, pi_max]``) and the projected
    separation length is ``sqrt(|s|^2 - LOS^2)``. Query radius is
    ``sqrt(r_max^2 + pi_bins[-1]^2)`` (the position tree is queried against the shape tree
    out to ``query_r_max``; there is no inner cut, because ``bin_pairs`` already drops
    anything below ``r_bins[0]``). Clamping convention (lightcone family, see
    REFACTOR_PLAN.md section 3.2): an index landing exactly on the upper edge
    (``== num_bins``) is set to the last bin (``num_bins - 1``).
    """

    def __init__(self, base):
        self.r_min = base.r_min
        self.r_max = base.r_max
        self.r_bins = base.r_bins
        self.pi_bins = base.pi_bins
        self.num_bins_r = base.num_bins_r
        self.num_bins_pi = base.num_bins_pi
        self.r_transform, self.sub_box_len_r = separation_bin_scale(base)
        self.sub_box_len_pi = (base.pi_bins[-1] - base.pi_bins[0]) / base.num_bins_pi
        # KDTree query radius for candidate selection (REFACTOR_PLAN.md section 3.2).
        # query_r_min is retained for reference only: the inner query it used to drive was
        # removed as redundant with bin_pairs' own lower bound (benchmarks/FINDINGS.md F1).
        self.query_r_min = base.r_min
        self.query_r_max = np.sqrt(base.r_max ** 2 + base.pi_bins[-1] ** 2)

    def bin_pairs(self, s, n_LOS, base):
        """Bin one position galaxy's separations ``s = s_shape[cand] - s_pos[n]`` to its
        candidate shape neighbours, given the per-pair midpoint LOS unit vectors ``n_LOS``.

        Returns ``(mask, ind_r, ind_pi, s_perp)`` where ``s_perp`` is the projected
        separation vector (``s`` minus its ``n_LOS`` component), used by ``accumulate`` for
        the ellipticity-angle calc.
        """
        LOS = base.calculate_dot_product_arrays(s, n_LOS)
        separation_len = np.sqrt(np.sum(s ** 2, axis=1) - LOS ** 2)
        s_perp = s - np.sum(s * n_LOS, axis=1, keepdims=True) * n_LOS
        mask = (separation_len >= self.r_bins[0]) * (separation_len < self.r_bins[-1]) * \
               (LOS >= self.pi_bins[0]) * (LOS < self.pi_bins[-1])
        ind_r = np.floor(
            self.r_transform(separation_len[mask]) / self.sub_box_len_r
            - self.r_transform(self.r_bins[0]) / self.sub_box_len_r
        )
        ind_r = np.array(ind_r, dtype=int)
        ind_pi = np.floor(
            LOS[mask] / self.sub_box_len_pi - self.pi_bins[0] / self.sub_box_len_pi
        )
        ind_pi = np.array(ind_pi, dtype=int)
        if np.any(ind_r == self.num_bins_r):
            ind_r[np.where(ind_r == self.num_bins_r)] = self.num_bins_r - 1
        if np.any(ind_pi == self.num_bins_pi):
            ind_pi[np.where(ind_pi == self.num_bins_pi)] = self.num_bins_pi - 1
        return mask, ind_r, ind_pi, s_perp


class SkyRMuR:
    """(r, mu_r) grid binning for a lightcone sky (multipoles).

    Like ``SkyRpPi`` but the separation bin ``r`` is the full 3D separation length,
    ``mu_r = LOS / r`` (with the same midpoint ``n_LOS``), and there is no ``pi`` window.
    Query radius is ``r_max`` (no inner cut). Same lightcone clamp convention as
    ``SkyRpPi``. ``mu_r`` sub-bin length is ``2.0 / num_bins_pi``.
    """

    def __init__(self, base):
        self.r_min = base.r_min
        self.r_max = base.r_max
        self.r_bins = base.r_bins
        self.mu_r_bins = base.mu_r_bins
        self.num_bins_r = base.num_bins_r
        self.num_bins_pi = base.num_bins_pi
        self.r_transform, self.sub_box_len_r = separation_bin_scale(base)
        self.sub_box_len_mu_r = 2.0 / base.num_bins_pi
        self.query_r_min = base.r_min
        self.query_r_max = base.r_max

    def bin_pairs(self, s, n_LOS, base):
        """Returns ``(mask, ind_r, ind_mu_r, s_perp)``; ``ind_r`` binned on the 3D
        separation length, ``ind_mu_r`` on ``mu_r = LOS / r_3d``. Window keeps 3D length
        in ``[r_bins[0], r_bins[-1])`` (no LOS window)."""
        LOS = base.calculate_dot_product_arrays(s, n_LOS)
        separation_len = np.sqrt(np.sum(s ** 2, axis=1))
        with np.errstate(invalid='ignore'):  # coincident pairs give 0/0; masked out below
            mu_r = LOS / separation_len
        s_perp = s - np.sum(s * n_LOS, axis=1, keepdims=True) * n_LOS
        mask = (separation_len >= self.r_bins[0]) * (separation_len < self.r_bins[-1])
        ind_r = np.floor(
            self.r_transform(separation_len[mask]) / self.sub_box_len_r
            - self.r_transform(self.r_bins[0]) / self.sub_box_len_r
        )
        ind_r = np.array(ind_r, dtype=int)
        ind_mu_r = np.floor(
            mu_r[mask] / self.sub_box_len_mu_r - self.mu_r_bins[0] / self.sub_box_len_mu_r
        )
        ind_mu_r = np.array(ind_mu_r, dtype=int)
        if np.any(ind_r == self.num_bins_r):
            ind_r[np.where(ind_r == self.num_bins_r)] = self.num_bins_r - 1
        if np.any(ind_mu_r == self.num_bins_pi):
            ind_mu_r[np.where(ind_mu_r == self.num_bins_pi)] = self.num_bins_pi - 1
        return mask, ind_r, ind_mu_r, s_perp


def _accumulate_lightcone(sample_set, binning, *, base, shapes, chunk_size_outer, backend,
                          jk=False, num_jk=None, shape_tree=None):
    """Lightcone (chunk_axis="position") pair-accumulation loop.

    Mirrors the legacy lightcone tree/brute counting order exactly (REFACTOR_PLAN.md
    section 4): outer loop over **position** chunks of ``chunk_size_outer``; per chunk build
    ``KDTree(s_pos_chunk)`` and query it against the single full ``KDTree(s_shape)`` out to
    the binning's ``query_r_max`` (tree backend) or take every shape as a
    candidate (brute backend); inner loop over the chunk, vectorised ``np.add.at`` per
    position. Ellipticity is per *shape* candidate here (``e`` is (M,2) = e1,e2 already
    scaled by 1/(2R)), and S+ grids are **not** divided by ``2R`` (baked into ``e``).

    ``jk=True`` (with ``num_jk`` = number of jackknife realisations) additionally accumulates
    the union-deletion per-realisation grids ``DD_jk`` (and, when ``shapes``, ``Splus_D_jk``).
    Note the axis-roles are **mirrored** versus the box path: the chunked (outer) axis is the
    *position*, so every pair contributes to the position's patch always and to the shape's
    patch only where the two differ. ``sample_set.jk_pos`` is position-aligned (chunked like
    ``s_pos``) and ``sample_set.jk_shape`` is shape-aligned (indexed by candidates), both
    already normalised to 0-based patch ids by the wrapper. Unlike the box jk, the lightcone
    reduction is a pure delete-one (``Splus_D - Splus_D_jk[i]``): responsivity is baked into
    ``e`` globally, so there is no per-realisation ``R_jk`` here.

    ``shape_tree`` may be a prebuilt ``KDTree(s_shape)`` (tree backend only) — the mp path
    builds it once in the parent process and shares it with every worker rather than
    rebuilding per batch; when None the tree is built here.
    """
    shapes, shape_shape = shape_mode(shapes)

    DD = np.array([[0.0] * binning.num_bins_pi] * binning.num_bins_r)
    Splus_D = np.array([[0.0] * binning.num_bins_pi] * binning.num_bins_r) if shapes else None
    Scross_D = np.array([[0.0] * binning.num_bins_pi] * binning.num_bins_r) if shapes else None
    DD_jk = np.zeros((num_jk, binning.num_bins_r, binning.num_bins_pi)) if jk else None
    Splus_D_jk = np.zeros((num_jk, binning.num_bins_r, binning.num_bins_pi)) if (jk and shapes) else None

    def _pp_grid():
        return np.zeros((binning.num_bins_r, binning.num_bins_pi)) if shape_shape else None

    def _pp_grid_jk():
        return (np.zeros((num_jk, binning.num_bins_r, binning.num_bins_pi))
                if (jk and shape_shape) else None)

    Splus_Splus, Scross_Scross, Splus_Scross = _pp_grid(), _pp_grid(), _pp_grid()
    Splus_Splus_jk, Scross_Scross_jk, Splus_Scross_jk = (
        _pp_grid_jk(), _pp_grid_jk(), _pp_grid_jk())

    s_pos = sample_set.pos
    s_shape = sample_set.pos_shape
    weight = sample_set.weight
    weight_shape = sample_set.weight_shape
    jk_shape = sample_set.jk_shape
    Num_position = len(s_pos)
    Num_shape = len(s_shape)

    if backend == "brute":
        all_shapes = np.arange(Num_shape)
        # no tree to prune, and keeping array order keeps brute bit-identical
        order = np.arange(Num_position)
    else:
        if shape_tree is None:
            shape_tree = KDTree(s_shape)
        # Visit position galaxies in spatial order so each chunk's KDTree covers
        # a small region and the dual-tree query can prune (FINDINGS.md F5).
        # This path has no per-galaxy outputs, so nothing is indexed by galaxy
        # and there is no mapping back to do -- the grids are summed over the
        # whole sample either way.
        order = spatial_order(s_pos)

    for i in np.arange(0, Num_position, chunk_size_outer):
        i2 = min(Num_position, i + chunk_size_outer)
        sel = order[i:i2]
        s_pos_i = s_pos[sel]
        weight_i = weight[sel]
        if shapes:
            east_i = sample_set.east[sel]
            north_i = sample_set.north[sel]
        if shape_shape:
            e_pos_i = sample_set.e_pos[sel]
        if jk:
            jk_pos_i = sample_set.jk_pos[sel]
        if backend == "brute":
            ind_rbin_i = [all_shapes] * len(s_pos_i)
        else:
            pos_tree = KDTree(s_pos_i)
            # One query, at the outer radius only -- see the matching comment in
            # the box branch below and benchmarks/FINDINGS.md F1. Here the inner
            # query is even more clearly redundant: it cuts on the 3D separation
            # while bin_pairs cuts on the projected one, and projected <= 3D, so
            # anything the query removed the mask removes too.
            ind_rbin_i = [np.asarray(c, dtype=np.intp)
                          for c in pos_tree.query_ball_tree(shape_tree, binning.query_r_max)]

        for n in np.arange(0, len(s_pos_i)):
            cand = ind_rbin_i[n]
            if len(cand) > 0:
                L = s_pos_i[n] + s_shape[cand]
                n_LOS = L / np.sqrt(np.sum(L ** 2, axis=1))[:, None]
                s = s_shape[cand] - s_pos_i[n]
                mask, ind_r, ind_2nd, s_perp = binning.bin_pairs(s, n_LOS, base)

                if shapes:
                    # The shape's e1/e2 live on its own (east, north) axes, so phi is
                    # measured there too; this is also exactly treecorr's great-circle
                    # bearing (see TestProjectionDirectionConvention).
                    xs = np.sum(s_perp * sample_set.east_shape[cand], axis=1)
                    ys = np.sum(s_perp * sample_set.north_shape[cand], axis=1)
                    phi_s = np.arctan2(ys, xs)
                    e_plus, e_cross = base.get_ellipticity(sample_set.e[cand], phi_s)
                    e_plus[np.isnan(e_plus)] = 0.0
                    e_cross[np.isnan(e_cross)] = 0.0
                    np.add.at(Splus_D, (ind_r, ind_2nd),
                              weight_i[n] * weight_shape[cand][mask] * e_plus[mask])
                    np.add.at(Scross_D, (ind_r, ind_2nd),
                              weight_i[n] * weight_shape[cand][mask] * e_cross[mask])
                if shape_shape:
                    # Each galaxy in its *own* tangent frame: the shape member is the
                    # e_plus/e_cross above, the density member is projected in the
                    # position galaxy's frame.
                    x = np.sum(s_perp * east_i[n], axis=1)
                    y = np.sum(s_perp * north_i[n], axis=1)
                    phi = np.arctan2(y, x)
                    ep_s, ex_s = e_plus, e_cross
                    ep_p, ex_p = base.get_ellipticity(e_pos_i[n][None, :], phi)
                    for arr in (ep_p, ex_p):
                        arr[np.isnan(arr)] = 0.0
                    w_pp = weight_i[n] * weight_shape[cand][mask]
                    pp = ep_s[mask] * ep_p[mask]
                    xx = ex_s[mask] * ex_p[mask]
                    px = 0.5 * (ep_s[mask] * ex_p[mask] + ex_s[mask] * ep_p[mask])
                    # no /(2R) here: the lightcone bakes responsivity into e and e_pos
                    np.add.at(Splus_Splus, (ind_r, ind_2nd), w_pp * pp)
                    np.add.at(Scross_Scross, (ind_r, ind_2nd), w_pp * xx)
                    np.add.at(Splus_Scross, (ind_r, ind_2nd), w_pp * px)
                np.add.at(DD, (ind_r, ind_2nd), weight_i[n] * weight_shape[cand][mask])

                if jk:
                    # union (two-sided) deletion, mirrored vs the box path: the chunked
                    # (outer) axis is the position, so every pair contributes to the
                    # position's patch always and to the shape's patch only where they differ.
                    # Order matches the legacy jk loop (Splus_D_jk before DD_jk).
                    chunked_patch = jk_pos_i[n]
                    other_patches = jk_shape[cand][mask]
                    other_diff = np.where(other_patches != chunked_patch)[0]
                    w_pairs = weight_i[n] * weight_shape[cand][mask]
                    if shapes:
                        np.add.at(Splus_D_jk, (chunked_patch, ind_r, ind_2nd), w_pairs * e_plus[mask])
                        np.add.at(Splus_D_jk,
                                  (other_patches[other_diff], ind_r[other_diff], ind_2nd[other_diff]),
                                  (w_pairs * e_plus[mask])[other_diff])
                    if shape_shape:
                        for grid, prod in ((Splus_Splus_jk, pp),
                                           (Scross_Scross_jk, xx),
                                           (Splus_Scross_jk, px)):
                            contrib = w_pairs * prod
                            np.add.at(grid, (chunked_patch, ind_r, ind_2nd), contrib)
                            np.add.at(grid,
                                      (other_patches[other_diff], ind_r[other_diff],
                                       ind_2nd[other_diff]),
                                      contrib[other_diff])
                    np.add.at(DD_jk, (chunked_patch, ind_r, ind_2nd), w_pairs)
                    np.add.at(DD_jk,
                              (other_patches[other_diff], ind_r[other_diff], ind_2nd[other_diff]),
                              w_pairs[other_diff])

    return Grids(DD=DD, Splus_D=Splus_D, Scross_D=Scross_D, DD_jk=DD_jk, Splus_D_jk=Splus_D_jk,
                 Splus_Splus=Splus_Splus, Scross_Scross=Scross_Scross, Splus_Scross=Splus_Scross,
                 Splus_Splus_jk=Splus_Splus_jk, Scross_Scross_jk=Scross_Scross_jk,
                 Splus_Scross_jk=Splus_Scross_jk)


def spatial_order(coords):
    """Visit order that makes consecutive chunks compact in space.

    ``accumulate`` processes the chunked sample 100 at a time, builds a KDTree of
    each chunk and queries it against the full tree of the other sample. A
    dual-tree traversal can only prune when the chunk occupies a small region, and
    nothing about a catalogue's storage order guarantees that: a sample stored
    grouped by halo, or by id, or shuffled, gives chunks whose bounding box spans
    essentially the whole volume, and the query degenerates towards brute force.

    Measured on the package's own mock at 100,000 galaxies, the chunk extent was
    619 Mpc inside a 711 Mpc box, the query took 6.20 s, and its cost scaled as
    N^1.63. Visiting the same galaxies in the order returned here made the chunks
    243 Mpc across, the query 0.34 s, and the scaling N^1.01 -- an 18x speed-up
    from the identical set of pairs (benchmarks/FINDINGS.md F5).

    The key is a Morton (Z-order) code on a 1024-per-axis grid spanning the
    sample, which interleaves the bits of the per-axis cell indices so that points
    close in space stay close in the ordering. Works for 2D coordinates (the
    (rp, pi) box binning projects out the line of sight) as well as 3D.

    Parameters
    ----------
    coords : (N, D) ndarray
        Coordinates in the same metric the KDTree is built on, i.e. whatever
        ``binning.tree_coords`` returns.

    Returns
    -------
    (N,) ndarray of int
        Indices into ``coords``, spatially ordered. A stable sort, so the order is
        deterministic for a given input.

    """
    coords = np.asarray(coords, dtype=float)
    n, dim = coords.shape
    bits = 10
    lo = coords.min(axis=0)
    span = coords.max(axis=0) - lo
    span[span <= 0] = 1.0
    cell = np.clip(((coords - lo) / span * (1 << bits)).astype(np.int64),
                   0, (1 << bits) - 1)
    key = np.zeros(n, dtype=np.int64)
    for b in range(bits):
        for d in range(dim):
            key |= ((cell[:, d] >> b) & 1) << (b * dim + d)
    return np.argsort(key, kind="stable")


def accumulate(sample_set, binning, *, base, R=None, R_pos=None, shapes=True,
               chunk_axis="shape", chunk_size_outer=100, jk=False, num_box=None,
               pos_tree=None, shape_tree=None, backend="tree",
               per_galaxy=False, per_galaxy_proj=None, per_galaxy_jk=False,
               per_galaxy_jk_sparse=False):
    """Run the pair-accumulation loop and return the resulting grids.

    Implemented so far: box geometry, ``BoxRpPi`` / ``BoxRMuR`` binnings,
    ``chunk_axis="shape"``, backends ``"tree"`` and ``"brute"``, optional jackknife.
    Later migration steps (REFACTOR_PLAN.md section 6, steps 6-7) extend this same
    function to the lightcone geometry.

    ``jk=True`` (with ``num_box`` = number of jackknife realisations) additionally
    accumulates the union-deletion per-realisation grids ``DD_jk`` (and, when
    ``shapes``, the raw ``Splus_D_jk``): every pair contributes to the shape's patch,
    and to the position's patch only where the two patches differ. ``sample_set``
    must then carry ``jk_pos`` (position-aligned) and ``jk_shape`` (shape-aligned)
    patch indices. This is a per-batch quantity in the mp path — the parent sums the
    partial jk grids and computes ``R_jk`` separately via ``compute_R_jk``.

    Iteration order (outer loop over shape-sample chunks of ``chunk_size_outer``,
    inner loop over the chunk, vectorized ``np.add.at`` per shape galaxy) is fixed
    by the float-summation-order rule in REFACTOR_PLAN.md section 4 and must not
    change without re-deriving bit-identity against the legacy tree/mp paths.

    ``backend`` selects how each shape galaxy's candidate positions are chosen:
      - ``"tree"``: KDTree ball query at ``r_max`` against the position tree (the
        legacy tree/mp order — bit-identical). There is no inner ``r_min`` query:
        the binning mask already drops everything below ``r_bins[0]``, so the extra
        query and the set difference it fed were removed as redundant
        (benchmarks/FINDINGS.md F1). Candidates below ``r_min`` are therefore passed
        to ``bin_pairs`` and masked out there.
      - ``"brute"``: every position is a candidate (full cross-join per chunk);
        the ``[r_min, r_max)`` window is applied by the binning mask. This runs on
        the *same* shape-chunk order as the tree backend rather than the legacy
        brute's position-outer order, so it matches the legacy brute only to
        floating-point tolerance (``allclose``), not bit-identically — a
        deliberate consolidation choice (REFACTOR_PLAN.md section 4). It counts
        exactly the same pairs the legacy brute did (same window mask), so integer
        (unit-weight) DD grids still match exactly.

    ``per_galaxy=True`` (box path only) additionally resolves the same sums **per shape
    galaxy**, i.e. without summing over the shape sample. It changes nothing about the
    grids above: the per-galaxy arrays are accumulated in their own branch and satisfy
    ``per_galaxy_arrays.sum(axis=0) == the corresponding grid`` by construction. The
    galaxy axis is indexed as in ``sample_set.pos_shape`` (so, in the multiprocessing
    path, local to the batch — the caller concatenates batches in order).

      - ``per_galaxy_proj=None``: ``DD_gal``/``Splus_D_gal`` have shape
        ``(M, num_bins_r, num_bins_pi)``, the same axes as the grids.
      - ``per_galaxy_proj=W`` with ``W`` of shape ``(num_bins_r, num_bins_pi)``: the
        second bin axis is contracted with ``W`` as it is accumulated, giving
        ``Splus_D_gal`` of shape ``(M, num_bins_r)``. This is how the multipole kernel
        (Legendre weight / RR, both analytic in the box) is folded in without ever
        materialising the ``mu_r`` axis per galaxy. ``DD_gal`` is *not* contracted with
        ``W`` — it is the plain pair count per radial bin, which is what a per-galaxy
        regression design matrix needs — so it has shape ``(M, num_bins_r)`` too.

    ``per_galaxy_jk_sparse=True`` stores that decomposition only for the patches each
    galaxy actually has pairs in. A galaxy's neighbours span a ball of radius ``r_max``, so
    it reaches at most a handful of sub-boxes however many there are in total, and the rest
    of the patch axis is *structurally* zero. The dense ``(M, num_box, num_bins_r)`` form
    becomes ``gal_jk_patches`` ``(M, K)`` plus ``*_gal_jk_values`` ``(M, K, num_bins_r)``,
    with ``K`` the largest number of patches any one galaxy touches and unused slots padded
    with patch ``-1`` and zero values. ``DD`` and ``S+D`` share one patch array, since a
    pair contributes to both. This is a pure change of representation: the stored floats
    are the same values, so results are bit-identical (asserted by a test).

    ``per_galaxy_jk=True`` further decomposes the per-galaxy arrays by the jackknife
    patch of the *position-sample* partner, giving ``(M, num_box, num_bins_r)``. Combined
    with the patch of the shape galaxy itself this reproduces the union-deletion of
    ``DD_jk``/``Splus_D_jk`` exactly: realisation ``n`` drops every shape galaxy with
    ``jk_shape == n`` and subtracts column ``n`` from the rest. It requires
    ``per_galaxy_proj`` (and ``sample_set.jk_pos``/``jk_shape``), since the undecomposed
    ``mu_r`` axis would multiply the footprint by ``num_bins_pi``.

    All of this is inert when ``per_galaxy=False`` (the default): the pair loop, its
    iteration order and its float summation order are untouched, so the bit-identity
    guarantee of REFACTOR_PLAN.md section 4 still holds and normal measurements pay
    nothing beyond one branch test per shape galaxy.

    ``shapes="3d"`` / ``"3d_both"`` (box only, with the ``BoxR`` binning) accumulates the 3D
    alignment sums instead of the projected ones: per pair, ``(a.r)^2 - 1/3`` into ``ED_D``
    and, for ``"3d_both"``, ``(a_1.a_2)^2 - 1/3`` into ``EE``, weighted by the pair weight
    like ``DD``, with unit 3D major axes ``a`` and the unit 3D separation ``r`` (the sign of
    either cancels in the square). ``jk=True`` adds the union-deletion twins ``ED_D_jk`` /
    ``EE_jk`` exactly as for ``DD_jk``. There is no responsivity, so ``R``/``R_pos`` are not
    used. ``per_galaxy`` is not supported in these modes.

    ``pos_tree`` may be a prebuilt ``KDTree`` over ``sample_set.pos[:, not_LOS]``
    (tree backend only). The multiprocessing path passes the tree it built once in
    the parent process (shared to every worker) rather than rebuilding it per
    batch; when None the tree is built here. ``sample_set.pos`` must be the same
    full position array the tree was built from either way.
    """
    if backend not in ("tree", "brute"):
        raise NotImplementedError(
            f"pair_kernel.accumulate: unknown backend {backend!r} (expected 'tree' or 'brute')."
        )
    want_ed, want_ee = mode_3d(shapes)
    if chunk_axis == "position":
        if want_ed:
            raise NotImplementedError(
                "pair_kernel.accumulate: the 3D alignment modes ('3d', '3d_both') are box-only.")
        if not isinstance(binning, (SkyRpPi, SkyRMuR)):
            raise NotImplementedError(
                "pair_kernel.accumulate: chunk_axis='position' (lightcone) requires a "
                "SkyRpPi / SkyRMuR binning."
            )
        if jk and num_box is None:
            raise ValueError("pair_kernel.accumulate: jk=True requires num_box (num_jk).")
        if backend == "brute" and shape_tree is not None:
            raise ValueError(
                "pair_kernel.accumulate: shape_tree is meaningless with backend='brute'."
            )
        return _accumulate_lightcone(
            sample_set, binning, base=base, shapes=shapes,
            chunk_size_outer=chunk_size_outer, backend=backend,
            jk=jk, num_jk=num_box, shape_tree=shape_tree,
        )
    if chunk_axis != "shape":
        raise NotImplementedError(
            "pair_kernel.accumulate: only chunk_axis='shape' (box) and "
            "chunk_axis='position' (lightcone) are implemented."
        )
    if not isinstance(binning, (BoxRpPi, BoxRMuR, BoxR)):
        raise NotImplementedError(
            "pair_kernel.accumulate: only BoxRpPi / BoxRMuR / BoxR binnings are implemented "
            "for the box (chunk_axis='shape') path."
        )
    # BoxR hands back full 3D separations where the projected branches expect 2D ones, so
    # it pairs with the 3D modes (or DD-only counting) and nothing else -- and vice versa.
    if isinstance(binning, BoxR) and not (want_ed or shape_mode(shapes) == (False, False)):
        raise ValueError(
            "pair_kernel.accumulate: the BoxR binning supports shapes=False, '3d' or '3d_both' only.")
    if want_ed and not isinstance(binning, BoxR):
        raise ValueError(
            "pair_kernel.accumulate: the 3D alignment modes ('3d', '3d_both') need the BoxR binning.")
    if want_ed and per_galaxy:
        raise NotImplementedError(
            "pair_kernel.accumulate: per_galaxy is not supported in the 3D alignment modes.")
    if backend == "brute" and pos_tree is not None:
        raise ValueError(
            "pair_kernel.accumulate: pos_tree is meaningless with backend='brute' "
            "(no KDTree is built); pass pos_tree only with backend='tree'."
        )
    if jk and num_box is None:
        raise ValueError("pair_kernel.accumulate: jk=True requires num_box.")
    if per_galaxy_jk and not per_galaxy:
        raise ValueError(
            "pair_kernel.accumulate: per_galaxy_jk=True requires per_galaxy=True."
        )
    if per_galaxy_jk and per_galaxy_proj is None:
        raise ValueError(
            "pair_kernel.accumulate: per_galaxy_jk=True requires per_galaxy_proj, so that "
            "the mu_r/pi axis is contracted before the per-patch decomposition (an "
            "undecomposed axis would multiply the per-galaxy footprint by num_bins_pi)."
        )
    if per_galaxy_jk and num_box is None:
        raise ValueError("pair_kernel.accumulate: per_galaxy_jk=True requires num_box.")
    if per_galaxy_jk_sparse and not per_galaxy_jk:
        raise ValueError(
            "pair_kernel.accumulate: per_galaxy_jk_sparse=True requires per_galaxy_jk=True."
        )
    if per_galaxy_jk and (sample_set.jk_pos is None or sample_set.jk_shape is None):
        raise ValueError(
            "pair_kernel.accumulate: per_galaxy_jk=True requires sample_set.jk_pos and "
            "sample_set.jk_shape."
        )
    if per_galaxy_proj is not None:
        per_galaxy_proj = np.asarray(per_galaxy_proj, dtype=float)
        expected = (binning.num_bins_r, binning.num_bins_pi)
        if per_galaxy_proj.shape != expected:
            raise ValueError(
                f"pair_kernel.accumulate: per_galaxy_proj has shape {per_galaxy_proj.shape}, "
                f"expected {expected} (num_bins_r, num_bins_pi)."
            )

    shapes, shape_shape = shape_mode(shapes)
    if shape_shape and chunk_axis == "shape" and R_pos is None:
        raise ValueError(
            "pair_kernel.accumulate: shapes='both' on the box path needs R_pos, the "
            "density sample's responsivity (pass 0.5 to disable the correction).")

    DD = np.array([[0.0] * binning.num_bins_pi] * binning.num_bins_r)
    Splus_D = np.array([[0.0] * binning.num_bins_pi] * binning.num_bins_r) if shapes else None
    Scross_D = np.array([[0.0] * binning.num_bins_pi] * binning.num_bins_r) if shapes else None
    DD_jk = np.zeros((num_box, binning.num_bins_r, binning.num_bins_pi)) if jk else None
    Splus_D_jk = np.zeros((num_box, binning.num_bins_r, binning.num_bins_pi)) if (jk and shapes) else None

    def _pp_grid():
        return np.zeros((binning.num_bins_r, binning.num_bins_pi)) if shape_shape else None

    def _pp_grid_jk():
        return (np.zeros((num_box, binning.num_bins_r, binning.num_bins_pi))
                if (jk and shape_shape) else None)

    Splus_Splus, Scross_Scross, Splus_Scross = _pp_grid(), _pp_grid(), _pp_grid()
    Splus_Splus_jk, Scross_Scross_jk, Splus_Scross_jk = (
        _pp_grid_jk(), _pp_grid_jk(), _pp_grid_jk())

    grid_shape = (binning.num_bins_r, binning.num_bins_pi)
    ED_D = np.zeros(grid_shape) if want_ed else None
    EE = np.zeros(grid_shape) if want_ee else None
    ED_D_jk = np.zeros((num_box,) + grid_shape) if (jk and want_ed) else None
    EE_jk = np.zeros((num_box,) + grid_shape) if (jk and want_ee) else None

    DD_gal = Splus_D_gal = DD_gal_jk = Splus_D_gal_jk = None
    if per_galaxy:
        num_gal = len(sample_set.pos_shape)
        if per_galaxy_proj is None:
            gal_shape = (num_gal, binning.num_bins_r, binning.num_bins_pi)
        else:
            gal_shape = (num_gal, binning.num_bins_r)
        DD_gal = np.zeros(gal_shape)
        Splus_D_gal = np.zeros(gal_shape) if shapes else None
        if per_galaxy_jk and not per_galaxy_jk_sparse:
            jk_gal_shape = (num_gal, num_box, binning.num_bins_r)
            DD_gal_jk = np.zeros(jk_gal_shape)
            Splus_D_gal_jk = np.zeros(jk_gal_shape) if shapes else None
    # Sparse jackknife decomposition: accumulate one outer chunk at a time into a small
    # dense buffer, then keep only the patches that chunk actually touched. The buffer is
    # (chunk_size_outer, num_box, num_bins_r), which stays small however large num_box is.
    sp_buffer_DD = sp_buffer_Splus = None
    sp_chunks_patches, sp_chunks_DD, sp_chunks_Splus = [], [], []
    if per_galaxy and per_galaxy_jk_sparse:
        sp_buffer_DD = np.zeros((chunk_size_outer, num_box, binning.num_bins_r))
        sp_buffer_Splus = np.zeros((chunk_size_outer, num_box, binning.num_bins_r)) if shapes else None

    positions = sample_set.pos
    positions_shape_sample = sample_set.pos_shape
    weight = sample_set.weight
    weight_shape = sample_set.weight_shape
    not_LOS = sample_set.not_LOS
    LOS_ind = sample_set.LOS_ind
    jk_pos = sample_set.jk_pos

    if backend == "brute":
        all_positions = np.arange(len(positions))
        # No tree, so nothing to prune and nothing to gain; keeping array order
        # here also keeps the brute path bit-identical to previous releases.
        order = np.arange(len(positions_shape_sample))
    else:
        if pos_tree is None:
            pos_tree = KDTree(binning.tree_coords(positions, not_LOS), boxsize=base.boxsize)
        # Visit shape galaxies in spatial order so each chunk's KDTree covers a
        # small region and the dual-tree query can prune (FINDINGS.md F5). The
        # order is computed on tree_coords, i.e. the same metric the trees use.
        # Results are unchanged up to float summation order; the per-galaxy
        # branches below index their outputs by the *original* galaxy id so that
        # what the caller gets back is still in the caller's order.
        order = spatial_order(binning.tree_coords(positions_shape_sample, not_LOS))
    for i in np.arange(0, len(positions_shape_sample), chunk_size_outer):
        i2 = min(len(positions_shape_sample), i + chunk_size_outer)
        sel = order[i:i2]
        if sp_buffer_DD is not None:
            sp_buffer_DD[:i2 - i] = 0.0
            if sp_buffer_Splus is not None:
                sp_buffer_Splus[:i2 - i] = 0.0
        positions_shape_sample_i = positions_shape_sample[sel]
        weight_shape_i = weight_shape[sel]
        if shapes:
            axis_direction_i = sample_set.axis_direction[sel]
            e_i = sample_set.e[sel]
        if want_ed:
            axis3_i = sample_set.axis_direction[sel]
        if jk:
            jk_shape_i = sample_set.jk_shape[sel]
        if backend == "brute":
            # every position is a candidate for every shape in the chunk
            ind_rbin_i = [all_positions] * len(positions_shape_sample_i)
        else:
            shape_tree = KDTree(binning.tree_coords(positions_shape_sample_i, not_LOS), boxsize=base.boxsize)
            # One query, at the outer radius only. The inner r_min query and the
            # set difference it fed were redundant: binning.bin_pairs already
            # drops every pair with separation < r_bins[0], and r_bins[0] == r_min
            # exactly, on the same metric this tree is built on. The extra
            # candidates are masked out in the same (sorted) order, so the
            # surviving pairs and their float summation order are unchanged.
            # Worth ~30% of a box measurement -- see benchmarks/FINDINGS.md F1.
            # asarray keeps the downstream fancy-indexing off Python lists.
            ind_rbin_i = [np.asarray(c, dtype=np.intp)
                          for c in shape_tree.query_ball_tree(pos_tree, binning.query_r_max)]

        for n in np.arange(0, len(positions_shape_sample_i)):
            if len(ind_rbin_i[n]) > 0:
                separation = positions_shape_sample_i[n] - positions[ind_rbin_i[n]]
                if base.periodicity:
                    separation[separation > base.L_0p5] -= base.boxsize
                    separation[separation < -base.L_0p5] += base.boxsize

                mask, ind_r, ind_pi, projected_sep, proj_len = binning.bin_pairs(
                    separation, not_LOS, LOS_ind
                )

                if shapes:
                    with np.errstate(invalid='ignore'):
                        separation_dir = (projected_sep.transpose() / proj_len).transpose()
                        # Signed angle from the semi-major axis to the separation direction, as
                        # (cos, sin) = (dot, 2D cross). Not arccos: the axis sign is arbitrary
                        # (a and -a are the same shape), and folding phi into [0, pi] flips
                        # sin 2phi with it, so e_x would inherit an arbitrary input convention.
                        # See MeasureIABase.get_ellipticity_from_direction.
                        cos_phi = (separation_dir[:, 0] * axis_direction_i[n, 0]
                                   + separation_dir[:, 1] * axis_direction_i[n, 1])
                        sin_phi = (axis_direction_i[n, 0] * separation_dir[:, 1]
                                   - axis_direction_i[n, 1] * separation_dir[:, 0])
                    e_plus, e_cross = base.get_ellipticity_from_direction(e_i[n], cos_phi, sin_phi)
                    e_plus[np.isnan(e_plus)] = 0.0
                    e_cross[np.isnan(e_cross)] = 0.0
                    np.add.at(Splus_D, (ind_r, ind_pi),
                              (weight[ind_rbin_i[n]][mask] * weight_shape_i[n] * e_plus[mask]) / (2 * R))
                    np.add.at(Scross_D, (ind_r, ind_pi),
                              (weight[ind_rbin_i[n]][mask] * weight_shape_i[n] * e_cross[mask]) / (2 * R))
                if shape_shape:
                    # The density-sample partner's own shape, projected about the *same*
                    # separation direction. Its orientation is irrelevant: s -> -s sends
                    # (cos phi, sin phi) -> (-cos phi, -sin phi), which leaves both
                    # cos 2phi = 2c^2-1 and sin 2phi = 2cs unchanged, so one direction
                    # serves both members of the pair.
                    a_pos = sample_set.axis_direction_pos[ind_rbin_i[n]]
                    with np.errstate(invalid='ignore'):
                        cos_phi_p = (separation_dir[:, 0] * a_pos[:, 0]
                                     + separation_dir[:, 1] * a_pos[:, 1])
                        sin_phi_p = (a_pos[:, 0] * separation_dir[:, 1]
                                     - a_pos[:, 1] * separation_dir[:, 0])
                    e_plus_p, e_cross_p = base.get_ellipticity_from_direction(
                        sample_set.e_pos[ind_rbin_i[n]], cos_phi_p, sin_phi_p)
                    e_plus_p[np.isnan(e_plus_p)] = 0.0
                    e_cross_p[np.isnan(e_cross_p)] = 0.0
                    w_pp = weight[ind_rbin_i[n]][mask] * weight_shape_i[n]
                    pp = e_plus[mask] * e_plus_p[mask]
                    xx = e_cross[mask] * e_cross_p[mask]
                    # symmetrised, so the parity null does not depend on which sample a
                    # given galaxy was placed in (it is exactly the ordered-pair average
                    # the auto case would produce on its own)
                    px = 0.5 * (e_plus[mask] * e_cross_p[mask]
                                + e_cross[mask] * e_plus_p[mask])
                    resp_pp = (2 * R) * (2 * R_pos)
                    np.add.at(Splus_Splus, (ind_r, ind_pi), w_pp * pp / resp_pp)
                    np.add.at(Scross_Scross, (ind_r, ind_pi), w_pp * xx / resp_pp)
                    np.add.at(Splus_Scross, (ind_r, ind_pi), w_pp * px / resp_pp)
                if want_ed:
                    # BoxR returns the full 3D separations and their lengths here, and its
                    # window starts at r_bins[0] > 0, so the division is safe on the mask.
                    w_3d = weight[ind_rbin_i[n]][mask] * weight_shape_i[n]
                    a_i = axis3_i[n]
                    cos_ed = (projected_sep[mask] @ a_i) / proj_len[mask]
                    p_ed = cos_ed ** 2 - 1.0 / 3.0
                    np.add.at(ED_D, (ind_r, ind_pi), w_3d * p_ed)
                    if want_ee:
                        a_j = sample_set.axis_direction_pos[ind_rbin_i[n]][mask]
                        p_ee = (a_j @ a_i) ** 2 - 1.0 / 3.0
                        np.add.at(EE, (ind_r, ind_pi), w_3d * p_ee)
                np.add.at(DD, (ind_r, ind_pi), weight[ind_rbin_i[n]][mask] * weight_shape_i[n])

                if jk:
                    # union (two-sided) deletion: every pair contributes to the shape's
                    # patch, and to the position's patch only where the two patches differ.
                    # Splus_D_jk stores the raw (un-/2R) S+ contribution; responsivity is
                    # applied later in the wrapper reduction. Order matches the legacy jk
                    # loop (Splus_D_jk before DD_jk).
                    shape_patch = jk_shape_i[n]
                    pos_patches = jk_pos[ind_rbin_i[n]][mask]
                    pos_diff = np.where(pos_patches != shape_patch)[0]
                    w_pairs = weight[ind_rbin_i[n]][mask] * weight_shape_i[n]
                    if shapes:
                        np.add.at(Splus_D_jk, (shape_patch, ind_r, ind_pi), w_pairs * e_plus[mask])
                        np.add.at(Splus_D_jk,
                                  (pos_patches[pos_diff], ind_r[pos_diff], ind_pi[pos_diff]),
                                  (w_pairs * e_plus[mask])[pos_diff])
                    if shape_shape:
                        # raw (un-responsivity-divided), like Splus_D_jk: both samples'
                        # per-realisation responsivities are only known at reduction time
                        for grid, prod in ((Splus_Splus_jk, pp),
                                           (Scross_Scross_jk, xx),
                                           (Splus_Scross_jk, px)):
                            contrib = w_pairs * prod
                            np.add.at(grid, (shape_patch, ind_r, ind_pi), contrib)
                            np.add.at(grid,
                                      (pos_patches[pos_diff], ind_r[pos_diff], ind_pi[pos_diff]),
                                      contrib[pos_diff])
                    if want_ed:
                        # same union deletion as DD_jk; raw sums (no responsivity to defer)
                        for grid, prod in ((ED_D_jk, p_ed), (EE_jk, p_ee if want_ee else None)):
                            if grid is None:
                                continue
                            contrib = w_pairs * prod
                            np.add.at(grid, (shape_patch, ind_r, ind_pi), contrib)
                            np.add.at(grid,
                                      (pos_patches[pos_diff], ind_r[pos_diff], ind_pi[pos_diff]),
                                      contrib[pos_diff])
                    np.add.at(DD_jk, (shape_patch, ind_r, ind_pi), w_pairs)
                    np.add.at(DD_jk,
                              (pos_patches[pos_diff], ind_r[pos_diff], ind_pi[pos_diff]),
                              w_pairs[pos_diff])

                if per_galaxy:
                    # Same pairs, same weights, resolved on the shape-galaxy axis. Kept
                    # last and in its own branch so that nothing above changes when
                    # per_galaxy is off.
                    # the caller's galaxy id, not the visit position: the loop
                    # walks the sample in spatial order (see `order` above), so
                    # i + n would attribute each galaxy's row to a different one
                    gj = sel[n]
                    w_pairs_gal = weight[ind_rbin_i[n]][mask] * weight_shape_i[n]
                    if per_galaxy_proj is None:
                        np.add.at(DD_gal[gj], (ind_r, ind_pi), w_pairs_gal)
                        if shapes:
                            np.add.at(Splus_D_gal[gj], (ind_r, ind_pi),
                                      w_pairs_gal * e_plus[mask] / (2 * R))
                    else:
                        proj_gal = per_galaxy_proj[ind_r, ind_pi]
                        # DD_gal stays the plain pair count per radial bin: the projection
                        # belongs to the estimator (S+D), not to the design matrix.
                        np.add.at(DD_gal[gj], ind_r, w_pairs_gal)
                        if shapes:
                            np.add.at(Splus_D_gal[gj], ind_r,
                                      proj_gal * w_pairs_gal * e_plus[mask] / (2 * R))
                    if per_galaxy_jk:
                        # Decompose by the position partner's patch only: the shape
                        # galaxy's own patch is known from jk_shape, and delete-one drops
                        # such a galaxy wholesale. Reconstructing realisation n as
                        #   sum_{j: jk_shape[j] != n} (total_j - column_n_j)
                        # therefore reproduces the union deletion of DD_jk / Splus_D_jk.
                        # Splus_D_gal_jk is raw (not divided by 2R), matching Splus_D_jk.
                        pos_patches_gal = jk_pos[ind_rbin_i[n]][mask]
                        # dense target, or this chunk's buffer row when storing sparsely
                        target_DD = sp_buffer_DD[n] if per_galaxy_jk_sparse else DD_gal_jk[gj]
                        np.add.at(target_DD, (pos_patches_gal, ind_r), w_pairs_gal)
                        if shapes:
                            target_S = (sp_buffer_Splus[n] if per_galaxy_jk_sparse
                                        else Splus_D_gal_jk[gj])
                            np.add.at(target_S, (pos_patches_gal, ind_r),
                                      proj_gal * w_pairs_gal * e_plus[mask])

        if sp_buffer_DD is not None:
            patches_c, DD_c, Splus_c = _compress_jk_chunk(
                sp_buffer_DD, sp_buffer_Splus, i2 - i)
            sp_chunks_patches.append(patches_c)
            sp_chunks_DD.append(DD_c)
            if Splus_c is not None:
                sp_chunks_Splus.append(Splus_c)

    gal_jk_patches = DD_gal_jk_values = Splus_D_gal_jk_values = None
    if sp_buffer_DD is not None:
        gal_jk_patches = _pad_and_stack(sp_chunks_patches, fill=-1, dtype=np.int32)
        DD_gal_jk_values = _pad_and_stack(sp_chunks_DD, fill=0.0)
        if sp_chunks_Splus:
            Splus_D_gal_jk_values = _pad_and_stack(sp_chunks_Splus, fill=0.0)
        # The sparse arrays are built one chunk at a time and concatenated, so
        # their galaxy axis follows the *visit* order rather than the caller's.
        # The dense per-galaxy arrays do not need this because they are written
        # at gj = sel[n] as they go; these cannot be, so map them back here.
        # (order is the identity on the brute backend, where this is a no-op.)
        gal_jk_patches = _restore_galaxy_order(gal_jk_patches, order, fill=-1)
        DD_gal_jk_values = _restore_galaxy_order(DD_gal_jk_values, order, fill=0.0)
        if Splus_D_gal_jk_values is not None:
            Splus_D_gal_jk_values = _restore_galaxy_order(
                Splus_D_gal_jk_values, order, fill=0.0)

    return Grids(DD=DD, Splus_D=Splus_D, Scross_D=Scross_D, DD_jk=DD_jk, Splus_D_jk=Splus_D_jk,
                 Splus_Splus=Splus_Splus, Scross_Scross=Scross_Scross, Splus_Scross=Splus_Scross,
                 Splus_Splus_jk=Splus_Splus_jk, Scross_Scross_jk=Scross_Scross_jk,
                 Splus_Scross_jk=Splus_Scross_jk,
                 DD_gal=DD_gal, Splus_D_gal=Splus_D_gal,
                 DD_gal_jk=DD_gal_jk, Splus_D_gal_jk=Splus_D_gal_jk,
                 gal_jk_patches=gal_jk_patches,
                 DD_gal_jk_values=DD_gal_jk_values,
                 Splus_D_gal_jk_values=Splus_D_gal_jk_values,
                 ED_D=ED_D, EE=EE, ED_D_jk=ED_D_jk, EE_jk=EE_jk)


def _restore_galaxy_order(stacked, order, *, fill):
    """Put a visit-ordered galaxy axis back into the caller's order.

    ``stacked`` has its galaxy axis in the order the kernel visited the sample
    (``order``); the caller indexes galaxies by their position in the input
    catalogue. ``out[order] = stacked`` is the inverse permutation.

    The galaxy axis can be shorter than ``order`` when the final chunk was
    partially filled, so the output is allocated at full length and padded --
    which is why ``fill`` has to match the padding convention of the array being
    restored (-1 for patch ids, 0 for values).
    """
    if stacked is None:
        return None
    out = np.full((len(order),) + stacked.shape[1:], fill, dtype=stacked.dtype)
    out[order[:len(stacked)]] = stacked
    return out


def _compress_jk_chunk(buffer_DD, buffer_Splus, used):
    """Keep only the patches this chunk of galaxies actually has pairs in.

    A patch counts as occupied when its ``DD`` row is nonzero — ``DD`` is a pair count, so
    it is nonzero whenever the galaxy has any pair in that patch, whereas ``S+D`` can
    legitimately cancel to zero. Using ``DD`` as the occupancy mask therefore never drops a
    nonzero ``S+D`` entry.

    Returns ``(patches, DD_values, Splus_values)`` for this chunk, each with the chunk's own
    ``K`` (padded to a common ``K`` later).
    """
    occupied = buffer_DD[:used].any(axis=2)             # (used, num_box)
    counts = occupied.sum(axis=1)
    K = int(counts.max()) if used and counts.size else 0
    K = max(K, 1)
    num_bins_r = buffer_DD.shape[2]

    patches = np.full((used, K), -1, dtype=np.int32)
    DD_values = np.zeros((used, K, num_bins_r))
    Splus_values = np.zeros((used, K, num_bins_r)) if buffer_Splus is not None else None

    rows, cols = np.nonzero(occupied)                   # row-major, so rows are grouped
    if rows.size:
        # rank of each entry within its own row, to fill left-packed slots
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        slots = np.arange(rows.size) - np.repeat(starts, counts)
        patches[rows, slots] = cols
        DD_values[rows, slots] = buffer_DD[:used][rows, cols]
        if Splus_values is not None:
            Splus_values[rows, slots] = buffer_Splus[:used][rows, cols]
    return patches, DD_values, Splus_values


def _pad_and_stack(chunks, *, fill, dtype=None):
    """Concatenate per-chunk sparse arrays along the galaxy axis, padding each chunk's
    patch axis out to the largest ``K`` seen across chunks."""
    K = max(c.shape[1] for c in chunks)
    padded = []
    for c in chunks:
        if c.shape[1] == K:
            padded.append(c)
            continue
        pad_width = [(0, 0), (0, K - c.shape[1])] + [(0, 0)] * (c.ndim - 2)
        padded.append(np.pad(c, pad_width, constant_values=fill))
    out = np.concatenate(padded, axis=0)
    return out.astype(dtype) if dtype is not None else out


def compute_R_jk(e, weight_shape, jk_shape, num_box, responsivity_correction):
    """Per-realisation (delete-one) responsivity: ``R_jk[i]`` is the responsivity over
    the shapes **not** in patch ``i``.

    This is a standalone reduction over the shape sample (not part of the pair loop),
    so the multiprocessing path calls it once in the parent from the *full* shape
    sample rather than per batch. Reproduces the legacy inline computation verbatim
    (including the ``responsivity_correction``/empty-patch fallback to ``0.5``).
    """
    R_jk = np.zeros(num_box)
    for i in np.arange(num_box):
        jk_mask = np.where(jk_shape != i)
        R_jk[i] = sum(weight_shape[jk_mask] * (1 - e[jk_mask] ** 2 / 2.0)) / sum(weight_shape[jk_mask]) \
            if responsivity_correction and sum(weight_shape[jk_mask]) > 0 else 0.5
    return R_jk
