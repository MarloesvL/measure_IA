"""
test_3d_inputs.py
=================
Milestone 0 of the 3D alignment work (plans/3D_ALIGNMENT_PLAN.md): the input checks
and the option validation of ``MeasureIABox.measure_xi_3d``, before any counting.

- A catalogue with 3D (M, 3) axis directions is accepted, and needs neither axis
  ratios nor a line of sight (D9). Given anyway, they are still validated.
- Projected catalogues behave exactly as before: (M, 2) axes, q and LOS required.
- Density-sample axes must have the shape sample's dimension; in 3D their axis ratios
  are optional.
- One object holds one kind of axes: the projected methods refuse 3D axes, and
  measure_xi_3d refuses projected ones.
- measure_xi_3d validates corr_type (D7), density-sample shapes, num_jk and
  jk_edge_correction up front.
"""

import math
import h5py
import numpy as np
import pytest

from measureia import MeasureIABox, CheckInput
from measureia.measure_IA_base import CORR_TYPES, CORR_TYPES_3D, PRODUCTS_3D, SHAPE_SHAPE_CORR_TYPES_3D

BOXSIZE = 205.0
NAMES = ("Position", "Position_shape_sample", "Axis_Direction", "q", "LOS")


def _unit3(rng, n):
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1)[:, None]


def _box3d_catalog(N=60, seed=21, density_shapes=False):
    rng = np.random.default_rng(seed)
    cat = {
        "Position": rng.uniform(0.0, BOXSIZE, (N, 3)),
        "Position_shape_sample": rng.uniform(0.0, BOXSIZE, (N, 3)),
        "Axis_Direction": _unit3(rng, N),
    }
    if density_shapes:
        cat["Axis_Direction_density_sample"] = _unit3(rng, N)
    return cat


def _box2d_catalog(N=60, seed=11):
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0.0, 2.0 * math.pi, N)
    return {
        "Position": rng.uniform(0.0, BOXSIZE, (N, 3)),
        "Position_shape_sample": rng.uniform(0.0, BOXSIZE, (N, 3)),
        "Axis_Direction": np.column_stack([np.cos(theta), np.sin(theta)]),
        "LOS": 2,
        "q": rng.uniform(0.1, 1.0, N),
    }


def _obj(cat, tmp_path, **kw):
    return MeasureIABox(cat, str(tmp_path / "o.hdf5"), boxsize=BOXSIZE, **kw)


# ---------------------------------------------------------------------------
# CheckInput, unit level
# ---------------------------------------------------------------------------

class TestCheckTypeInputData3D:
    def test_3d_without_q_and_los_returns_3(self):
        assert CheckInput.check_type_input_data(_box3d_catalog(N=5), NAMES) == 3

    def test_2d_returns_2(self):
        assert CheckInput.check_type_input_data(_box2d_catalog(N=5), NAMES) == 2

    def test_3d_with_q_and_los_given_is_accepted(self):
        cat = _box3d_catalog(N=5)
        cat["q"] = np.full(5, 0.5)
        cat["LOS"] = 2
        assert CheckInput.check_type_input_data(cat, NAMES) == 3

    def test_3d_given_q_is_still_validated(self):
        cat = _box3d_catalog(N=5)
        cat["q"] = np.full(4, 0.5)
        with pytest.raises(ValueError, match="must match"):
            CheckInput.check_type_input_data(cat, NAMES)

    def test_3d_given_los_is_still_validated(self):
        cat = _box3d_catalog(N=5)
        cat["LOS"] = 7
        with pytest.raises(ValueError, match="must be 0, 1 or 2"):
            CheckInput.check_type_input_data(cat, NAMES)

    def test_axis_dimension_four_rejected(self):
        cat = _box3d_catalog(N=5)
        cat["Axis_Direction"] = np.ones((5, 4))
        with pytest.raises(ValueError, match=r"\(M, 2\) for projected axes or \(M, 3\) for 3D axes"):
            CheckInput.check_type_input_data(cat, NAMES)

    @pytest.mark.parametrize("key", ["q", "LOS"])
    def test_2d_still_requires_q_and_los(self, key):
        cat = _box2d_catalog(N=5)
        del cat[key]
        with pytest.raises(KeyError, match=f"does not contain {key}"):
            CheckInput.check_type_input_data(cat, NAMES)

    def test_3d_nan_axis_rejected(self):
        cat = _box3d_catalog(N=5)
        cat["Axis_Direction"][1, 2] = np.nan
        with pytest.raises(ValueError, match="NaN or infinite"):
            CheckInput.check_type_input_data(cat, NAMES)


class TestCheckDensitySampleShapes3D:
    DNAMES = ("Position", "Axis_Direction_density_sample", "q_density_sample")

    def test_3d_axes_alone_are_enough(self):
        cat = _box3d_catalog(N=6, density_shapes=True)
        assert CheckInput.check_density_sample_shapes(cat, self.DNAMES, "box", axis_dim=3) is True

    def test_3d_q_alone_is_partial(self):
        cat = _box3d_catalog(N=6)
        cat["q_density_sample"] = np.full(6, 0.5)
        with pytest.raises(KeyError, match="Axis_Direction_density_sample"):
            CheckInput.check_density_sample_shapes(cat, self.DNAMES, "box", axis_dim=3)

    def test_3d_given_q_is_still_validated(self):
        cat = _box3d_catalog(N=6, density_shapes=True)
        cat["q_density_sample"] = np.full(5, 0.5)
        with pytest.raises(ValueError, match="describes the density sample"):
            CheckInput.check_density_sample_shapes(cat, self.DNAMES, "box", axis_dim=3)

    def test_2d_density_axes_with_3d_shape_axes_rejected(self):
        cat = _box3d_catalog(N=6)
        cat["Axis_Direction_density_sample"] = np.ones((6, 2))
        with pytest.raises(ValueError, match=r"must have shape \(N, 3\), like the shape sample's 3D"):
            CheckInput.check_density_sample_shapes(cat, self.DNAMES, "box", axis_dim=3)

    def test_3d_density_axes_with_2d_shape_axes_rejected(self):
        cat = _box2d_catalog(N=6)
        cat["Axis_Direction_density_sample"] = np.ones((6, 3))
        cat["q_density_sample"] = np.full(6, 0.5)
        with pytest.raises(ValueError, match=r"must have shape \(N, 2\)"):
            CheckInput.check_density_sample_shapes(cat, self.DNAMES, "box")

    def test_2d_still_needs_both_keys(self):
        cat = _box2d_catalog(N=6)
        cat["Axis_Direction_density_sample"] = np.ones((6, 2))
        with pytest.raises(KeyError, match="q_density_sample"):
            CheckInput.check_density_sample_shapes(cat, self.DNAMES, "box")

    def test_bad_axis_dim_rejected(self):
        with pytest.raises(ValueError, match="axis_dim must be 2 or 3"):
            CheckInput.check_density_sample_shapes(_box3d_catalog(N=6), self.DNAMES, "box", axis_dim=4)


# ---------------------------------------------------------------------------
# MeasureIABox wiring
# ---------------------------------------------------------------------------

class TestBox3DConstruction:
    def test_3d_catalogue_builds_without_q_and_los(self, tmp_path):
        obj = _obj(_box3d_catalog(), tmp_path)
        assert obj.axis_dim == 3
        assert obj.has_density_sample_shapes is False

    def test_2d_catalogue_is_flagged_2d(self, tmp_path):
        assert _obj(_box2d_catalog(), tmp_path).axis_dim == 2

    def test_3d_density_shapes_flagged(self, tmp_path):
        obj = _obj(_box3d_catalog(density_shapes=True), tmp_path)
        assert obj.has_density_sample_shapes is True

    @pytest.mark.parametrize("key", ["q", "LOS"])
    def test_2d_catalogue_still_requires_q_and_los(self, tmp_path, key):
        cat = _box2d_catalog()
        del cat[key]
        with pytest.raises(KeyError, match=f"does not contain {key}"):
            _obj(cat, tmp_path)

    def test_missing_axis_direction_raises(self, tmp_path):
        cat = _box3d_catalog()
        del cat["Axis_Direction"]
        with pytest.raises(KeyError, match="does not contain Axis_Direction"):
            _obj(cat, tmp_path)

    def test_custom_names_remapped(self, tmp_path):
        cat = _box3d_catalog(density_shapes=True)
        cat["major_axis"] = cat.pop("Axis_Direction")
        cat["dens_axis"] = cat.pop("Axis_Direction_density_sample")
        obj = _obj(cat, tmp_path, axis_direction_name="major_axis",
                   axis_direction_density_sample_name="dens_axis")
        assert obj.axis_dim == 3 and obj.has_density_sample_shapes is True
        assert "Axis_Direction" in obj.data and "Axis_Direction_density_sample" in obj.data

    def test_data_none(self, tmp_path):
        obj = MeasureIABox(None, str(tmp_path / "o.hdf5"), boxsize=BOXSIZE)
        assert obj.axis_dim is None


class TestProjectedMethodsRefuse3D:
    def test_measure_xi_w(self, tmp_path):
        with pytest.raises(ValueError, match="measure_xi_w measures projected statistics"):
            _obj(_box3d_catalog(), tmp_path).measure_xi_w("d", "gg")

    def test_measure_xi_multipoles(self, tmp_path):
        with pytest.raises(ValueError, match="measure_xi_multipoles measures projected statistics"):
            _obj(_box3d_catalog(), tmp_path).measure_xi_multipoles("d", "gg")

    def test_measure_galaxy_contributions(self, tmp_path):
        with pytest.raises(ValueError, match="measure_galaxy_contributions measures projected statistics"):
            _obj(_box3d_catalog(), tmp_path).measure_galaxy_contributions("d")


class TestMeasureXi3DOptions:
    def test_corr_type_tables_are_consistent(self):
        assert set(PRODUCTS_3D) == set(CORR_TYPES_3D)
        assert set(SHAPE_SHAPE_CORR_TYPES_3D) <= set(CORR_TYPES_3D)
        assert sorted(PRODUCTS_3D["all"]) == sorted({g for v in PRODUCTS_3D.values() for g in v})
        # the projected list is untouched
        assert CORR_TYPES == ("g+", "gg", "both", "++", "all")

    def test_refuses_projected_axes(self, tmp_path):
        with pytest.raises(ValueError, match=r"needs 3D \(M, 3\) axis directions"):
            _obj(_box2d_catalog(), tmp_path).measure_xi_3d("d", "ED")

    @pytest.mark.parametrize("bad", ["ee", "+", "g+x", "multipoles"])
    def test_unknown_corr_type(self, tmp_path, bad):
        with pytest.raises(ValueError, match="Unknown corr_type"):
            _obj(_box3d_catalog(), tmp_path).measure_xi_3d("d", bad)

    @pytest.mark.parametrize("corr_type", ["++", "EE", "all"])
    def test_shape_shape_needs_density_shapes(self, tmp_path, corr_type):
        with pytest.raises(ValueError, match="density sample needs shapes"):
            _obj(_box3d_catalog(), tmp_path).measure_xi_3d("d", corr_type)

    @pytest.mark.parametrize("num_jk", [-1, 2.0, True, 10])
    def test_bad_num_jk(self, tmp_path, num_jk):
        with pytest.raises(ValueError, match="num_jk"):
            _obj(_box3d_catalog(), tmp_path).measure_xi_3d("d", "ED", num_jk=num_jk)

    def test_bad_jk_edge_correction(self, tmp_path):
        with pytest.raises(TypeError, match="jk_edge_correction"):
            _obj(_box3d_catalog(), tmp_path).measure_xi_3d("d", "gg", jk_edge_correction="yes")

    def test_edge_correction_needs_half_box_but_pair_means_do_not(self, tmp_path):
        """r_max beyond half the box: refused for the RR-normalised jackknife (edge-corrected),
        fine for the pair means, which have no randoms to correct."""
        obj = _obj(_box3d_catalog(), tmp_path, separation_limits=[0.1, 150.0])
        with pytest.warns(UserWarning, match="maximum separation exceeds"):
            with pytest.raises(ValueError, match="half"):
                obj.measure_xi_3d("d", "gg", num_jk=8, temp_file_path=False)
        with pytest.warns(UserWarning, match="maximum separation exceeds"):
            obj.measure_xi_3d("d", "ED", num_jk=8, temp_file_path=False)
        with pytest.warns(UserWarning, match="maximum separation exceeds"):
            obj.measure_xi_3d("d", "gg", num_jk=8, jk_edge_correction=False, temp_file_path=False)

    @pytest.mark.parametrize("corr_type", CORR_TYPES_3D)
    def test_valid_options_run_with_jackknife(self, tmp_path, corr_type):
        obj = _obj(_box3d_catalog(density_shapes=True), tmp_path)
        obj.measure_xi_3d("d", corr_type, num_jk=8, temp_file_path=False)
        with h5py.File(tmp_path / "o.hdf5", "r") as f:
            for group in PRODUCTS_3D[corr_type]:
                assert f"{group}/d_jackknife_cov_8" in f

    def test_temp_file_path_none_raises_like_the_other_methods(self, tmp_path):
        with pytest.raises(ValueError, match="temp_file_path"):
            _obj(_box3d_catalog(), tmp_path).measure_xi_3d("d", "gg")
