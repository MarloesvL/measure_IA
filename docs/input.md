# Input

MeasureIA has two entry points, which expect different input dictionaries:

- **`MeasureIABox`** — for periodic simulation boxes, using Cartesian positions and projected shapes
  (axis direction + axis ratio). See [Box input](#box-input) below. For the 3D alignment statistics the
  shapes are 3D axis directions instead; see [3D alignment (box)](#3d-alignment-box).
- **`MeasureIALightcone`** — for lightcone data, using sky coordinates and ellipticity/shear components,
  together with a random catalogue. See [Lightcone input](#lightcone-input) below.

Both accept optional per-object weights and allow you to rename the dictionary keys (see
[Custom key names](#custom-key-names)). The shape conventions common to both are described on the
[Conventions](conventions.md) page.

## Box input

The `MeasureIABox` object is initialised with a single `data` dictionary of the following structure:

```python
data_dict = {
	"Position": np.array([]),
	"Position_shape_sample": np.array([]),
	"Axis_Direction": np.array([]),
	"q": np.array([]),
	"LOS": 2,
	"weight": np.array([]),
	"weight_shape_sample": np.array([]),
	# only for shape-shape correlations (corr_type='++' or 'all'):
	"Axis_Direction_density_sample": np.array([]),
	"q_density_sample": np.array([]),
}
```

Here, the 'Position' key contains an array with the coordinates of the position sample
(see [Estimator definitions](estimator_definitions.md) for the definition of this sample), where each row corresponds
to an object and the columns are the $x,y,z,$ coordinates.
Note that the coordinates are assumed to be $\in$ \[0,boxsize\] and that the units need to be the same as those of the
given boxsize. When using an initialisation of MeasureIABox with the internal 'simulation' input option, the
boxsize will be in cMpc/$h$ (see [Included simulations](simulations.md) for the available presets).
In the same fashion, the 'Position_shape_sample' key contains the array with the coordinates of the shape sample,
or the second position sample in case only clustering is measured.

For a shape-shape correlation (`corr_type='++'` or `'all'`) the density sample needs shapes of its own as well,
given by the optional 'Axis_Direction_density_sample' and 'q_density_sample' keys. These hold the same
quantities as 'Axis_Direction' and 'q' described below, but with rows corresponding to objects in the
*position* sample, in the same ordering as 'Position'. Building them with the shape sample's length instead is
an easy mistake to make, so they are length-checked against the position sample and a mismatch raises.

The 'Axis_Direction' key contains an array with the components of the unit vector corresponding to the direction of the
projected axis with respect to which the measurement is done.
This is the axis direction vector used in the calculation of $\phi$, as defined
in [Estimator definitions](estimator_definitions.md).
Once again, the array rows correspond to objects in the shape sample, assuming the same ordering as '
Position_shape_sample'.
The columns are the two components of the unit vector, corresponding for example to $x$ and $y$ if the projection axis
is $z$.
Normalisation is assumed, but also enforced in case the vector given does not have a unit length.

The 'q' key contains an array with the axis ratios of the objects in the shape sample.
As described in [Estimator definitions](estimator_definitions.md), $q$ is defined as $q=b/a$ with $a,b$ (with $a>b$) the
projected axis
lengths of the object.
Again, the same ordering as 'Position_shape_sample' is assumed.

The 'LOS' key contains an integer corresponding to the index of the line-of-sight axis of the
'Position' and 'Position_shape_sample' arrays.
Note that this needs to be consistent with the axis used to project the shapes.
For example, if the shapes are projected over the $z$ axis and the 'Position' and 'Position_shape_sample' array columns
are ordered $x,y,z$, 'LOS' needs to have a value of 2 (if $x$, it would be 0 etc.).

The 'weight' and 'weight_shape_sample' keys are optional array inputs where a weight per object for the position and
shape
samples, respectively, can be added.
The ordering is assumed to be the same as in the 'Position' and 'Position_shape_sample' arrays. The weights need no
particular normalisation: pair counts are normalised by the samples' weight sums, so multiplying a sample's weights by a
constant leaves every correlation function unchanged. See the [Estimator definitions](estimator_definitions.md) page for how these weights are included in the
pair counts.

## Lightcone input

For lightcone data, use the `MeasureIALightcone` class instead. It is initialised with two dictionaries,
`data` and `randoms_data`, using sky coordinates rather than Cartesian positions.

The `data` dictionary has the following structure:

```python
data_dict = {
	"RA": np.array([]),                 # position (density) sample RA  [deg, 0-360]
	"DEC": np.array([]),                # position (density) sample DEC [deg, -90..90]
	"Redshift": np.array([]),           # position (density) sample redshift
	"RA_shape_sample": np.array([]),    # shape sample RA
	"DEC_shape_sample": np.array([]),   # shape sample DEC
	"Redshift_shape_sample": np.array([]),  # shape sample redshift
	"e1": np.array([]),                 # first ellipticity component of the shape sample
	"e2": np.array([]),                 # second ellipticity component of the shape sample
	"weight": np.array([]),                 # optional, position sample
	"weight_shape_sample": np.array([]),    # optional, shape sample
	# only for shape-shape correlations (corr_type='++' or 'all'):
	"e1_density_sample": np.array([]),      # first ellipticity component of the density sample
	"e2_density_sample": np.array([]),      # second ellipticity component of the density sample
}
```

The `RA`/`DEC`/`Redshift` keys describe the position (density) sample and the `*_shape_sample` keys the
shape sample, each row corresponding to one object with the same ordering within a sample. `RA` is expected
in degrees $\in [0, 360]$ and `DEC` in degrees $\in [-90, 90]$. Comoving distances are computed internally
from the redshifts using the cosmology passed to the measurement method (a default $\Lambda$CDM cosmology is
used if none is given). The measurement is done in full 3D on the curved sky, with a per-pair midpoint line of
sight; see [Lightcone geometry](conventions.md#lightcone-geometry) for the definitions and the default
cosmology.

Instead of the axis direction and axis ratio used in the box case, the shapes are provided directly as the
two ellipticity (or shear) components `e1` and `e2`. See the [Estimator definitions](estimator_definitions.md)
page for the sign/chirality convention and the `responsivity` option that controls the $2R$ shape
calibration. The `weight` and `weight_shape_sample` keys are optional, as in the box case.

For a shape-shape correlation (`corr_type='++'` or `'all'`) the position sample needs shapes as well, given by
the optional `e1_density_sample` and `e2_density_sample` keys. These follow the same convention as `e1`/`e2`,
with rows corresponding to objects in the position sample and the same ordering as `RA`/`DEC`/`Redshift`, and
are length-checked against it.

The `randoms_data` dictionary provides the random catalogues used for the pair counts:

```python
randoms_dict = {
	"RA": np.array([]),
	"DEC": np.array([]),
	"Redshift": np.array([]),
	# optionally also RA_shape_sample / DEC_shape_sample / Redshift_shape_sample
}
```

If only `RA`, `DEC` and `Redshift` are given, the same random sample is used for both the position and the
shape random terms; provide the `*_shape_sample` keys as well to use a separate random catalogue for the
shape sample.

## Shape-shape correlations

The density-sample shape keys described above are optional and ignored by every other `corr_type`; supplying
only some of them raises, since that is a typo rather than a request. Asking for `'++'` without them raises
before any pair counting, so a missing key costs seconds rather than a full measurement.

Putting the same catalogue in both sample slots gives the II auto-correlation, and putting two different
catalogues in gives a genuine cross correlation. Both are supported, and the overlap between the samples is
measured from the coordinates rather than assumed, so no extra bookkeeping is needed either way.

## 3D alignment (box)

`measure_xi_3d` (see [Estimator definitions](estimator_definitions.md#3d-alignment-box)) uses the 3D major axes
instead of projected shapes. The box data dictionary is the same, with three differences:

```python
data_dict = {
	"Position": np.array([]),
	"Position_shape_sample": np.array([]),
	"Axis_Direction": np.array([]),        # (M, 3): 3D major-axis direction of each shape object
	"weight": np.array([]),                 # optional
	"weight_shape_sample": np.array([]),    # optional
	# only for corr_type '++', 'EE' or 'all':
	"Axis_Direction_density_sample": np.array([]),   # (N, 3), rows as in 'Position'
}
```

- 'Axis_Direction' has **three** columns, the $x,y,z$ components of the major axis (for example the eigenvector
  of the largest eigenvalue of an inertia tensor). It is normalised internally, and its sign does not matter.
- 'q' and 'LOS' are **optional**: the 3D statistics use only axis directions, and every separation is 3D. If they
  are given, they are still checked.
- For the shape-shape statistics the density sample needs 3D axes too, in 'Axis_Direction_density_sample';
  'q_density_sample' is optional.

The shape of 'Axis_Direction' decides what the object can measure. With $(M, 3)$ axes, the projected methods
(`measure_xi_w`, `measure_xi_multipoles`, `measure_galaxy_contributions`) raise; with $(M, 2)$ axes,
`measure_xi_3d` raises. To measure both from one catalogue, create one object for each. `measure_xi_3d` is box
only.

## Three-point correlations (box)

`measure_3pcf` (see [Estimator definitions](estimator_definitions.md#projected-three-point-correlations-box))
takes the usual [box input](#box-input), with no new keys:
- **Shapes.** `'gg+'` needs projected $(M, 2)$ axes and `q`, as for $w_{g+}$. `'ggg'` uses only the
  positions and weights.
- **Line of sight.** `'LOS'` is required for both.
- **Bins.** It uses the object's separation bins and `pi_max`; `num_bins_pi` plays no role. The smallest bin
  edge must be above zero.
- **Box size.** Set `pi_max` explicitly: its default, half the box, is too large for `'ggg'`, which needs
  $r_\mathrm{max}$ and $\Pi_\mathrm{max}$ at most a quarter of the box (`'gg+'` allows half).

`measure_3pcf` is box only.

## Custom key names

The default key names above can be overridden at initialisation, so you can pass dictionaries that already
use your own naming without copying the arrays. Every key has a corresponding `*_name` constructor argument;
for example, for the box:

```python
mi = MeasureIABox(
	data=data_dict,
	output_file_name="./outfile.hdf5",
	boxsize=205.0,
	positions_density_sample_name="pos",
	axis_ratio_name="axis_ratio",
	line_of_sight_index_name="los",
)
```

The `MeasureIALightcone` constructor accepts the analogous `RA_density_sample_name`, `DEC_shape_sample_name`,
`redshift_density_sample_name`, `e1_name`, `e2_name`, `weight_shape_sample_name`, and so on. The same custom
names are also understood in the `masks` (and `masks_randoms`) dictionaries passed to the measurement methods.