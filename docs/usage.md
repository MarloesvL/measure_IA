# Usage & Examples

The two example notebooks are rendered with their output on this site - [simulation
box](examples/example_MeasureIA_box.ipynb) and [lightcone](examples/example_MeasureIA_lightcone.ipynb) - and
each page has a download link at the top. To run one without installing anything, open it in Google Colab:

[![Box example in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MarloesvL/measure_IA/blob/main/examples/example_MeasureIA_box.ipynb) simulation box &nbsp;
[![Lightcone example in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MarloesvL/measure_IA/blob/main/examples/example_MeasureIA_lightcone.ipynb) lightcone

Their first cell installs MeasureIA if it is missing, so nothing else is needed: the mock catalogues come with
the package, and cloning this repository is never required.

You can see the same examples, plus the plain scripts, in the repository under `examples/`:

- `example_measure_IA_box.py` / `example_MeasureIA_box.ipynb` — periodic simulation box
- `example_measure_IA_lightcone.py` / `example_MeasureIA_lightcone.ipynb` — lightcone
- `example_read_and_plot.py` — reading a result back with `ReadData` and plotting it with jackknife errors

They run as-is, without any simulation or survey data: each one builds a seeded mock catalogue with a known
radial-alignment signal from `measureia.mocks` (the same mocks the
[validation](validation.md) suite uses), so a full measurement takes about a second and produces a real,
non-null signal. Run them from the `examples/` directory and swap the data dictionary entries for your own
arrays to measure your own data.

See the [Input](input.md) page for a full description of the data dictionaries. Measurements run on multiple
cores by passing `num_nodes > 1` (see `num_nodes` in the box example); the `if __name__ == "__main__":` guard
is required in that case.

## Box

```python
from measureia import MeasureIABox
import numpy as np

data_dict = {
	"Position": np.array([]),
	"Position_shape_sample": np.array([]),
	"Axis_Direction": np.array([]),
	"LOS": 2,
	"q": np.array([])
}

mi = MeasureIABox(
	data=data_dict,
	output_file_name="./outfile.hdf5",
	boxsize=205.0,
)

mi.measure_xi_w(dataset_name="ds1", corr_type="both", num_jk=27, temp_file_path='./')
mi.measure_xi_multipoles(dataset_name="ds1", corr_type="both", num_jk=27, temp_file_path='./')
```

Beyond `measure_xi_w` and `measure_xi_multipoles`, the box also offers
`measure_galaxy_contributions`, which resolves the same estimator per shape galaxy in one pair traversal —
see [Per-galaxy contributions](galaxy_contributions.md).

## Lightcone

For lightcone data, use `MeasureIALightcone`, which takes a `data` and a `randoms_data` dictionary of sky
coordinates. The measurement methods take an additional `IA_estimator` argument (`"clusters"` or
`"galaxies"`) and the jackknife regions are supplied through `jk_patches` (or generated internally with
`num_jk`):

```python
from measureia import MeasureIALightcone
import numpy as np

data = {
	"RA": np.array([]), "DEC": np.array([]), "Redshift": np.array([]),
	"RA_shape_sample": np.array([]), "DEC_shape_sample": np.array([]),
	"Redshift_shape_sample": np.array([]),
	"e1": np.array([]), "e2": np.array([]),
}
randoms_data = {
	"RA": np.array([]), "DEC": np.array([]), "Redshift": np.array([]),
}

mi = MeasureIALightcone(data, randoms_data, output_file_name="./outfile.hdf5")

mi.measure_xi_w("clusters", dataset_name="ds1", corr_type="both", num_jk=27, temp_file_path='./')
mi.measure_xi_multipoles("clusters", dataset_name="ds1", corr_type="both", num_jk=27, temp_file_path='./')
```


## Shape-shape correlations

`corr_type="++"` correlates the shapes of both samples, giving $w_{++}$, $w_{\times\times}$ and the
parity-odd null $w_{+\times}$ in one run, plus the $(4,4)$ multipole of $\xi_{++}$ from
`measure_xi_multipoles`. It needs shapes on the density sample as well, which are supplied through
extra keys in the data dictionary (see [Input](input.md#shape-shape-correlations)):

```python
data_dict = {
	"Position": np.array([]),
	"Position_shape_sample": np.array([]),
	"Axis_Direction": np.array([]),
	"LOS": 2,
	"q": np.array([]),
	"Axis_Direction_density_sample": np.array([]),   # shapes of the density sample
	"q_density_sample": np.array([]),
}

mi = MeasureIABox(data=data_dict, output_file_name="./outfile.hdf5", boxsize=205.0)
mi.measure_xi_w(dataset_name="ds1", corr_type="++", num_jk=27, temp_file_path='./')
```

Use `corr_type="all"` to measure $g+$, $gg$ and $++$ together. `"both"` keeps its original meaning of
$g+$ and $gg$ only, so existing scripts are unaffected. The lightcone works the same way, with
`e1_density_sample` and `e2_density_sample` instead, except that `IA_estimator="clusters"` is not
defined for shape-shape and raises.

## 3D alignment (box)

`measure_xi_3d` measures the alignment of 3D major axes in bins of the 3D separation: the pair means $ED(r)$ and
$EE(r)$ (as halotools `ed_3d`/`ee_3d`) and the correlation functions $\xi_{gg}(r)$, $\xi_{ED}(r)$ and
$\xi_{EE}(r)$ (see [Estimator definitions](estimator_definitions.md#3d-alignment-box)). It needs 3D axis
directions; the axis ratio and line of sight may be left out (see [Input](input.md#3d-alignment-box)):

```python
data_dict = {
	"Position": np.array([]),
	"Position_shape_sample": np.array([]),
	"Axis_Direction": np.array([]),                  # (M, 3)
	"Axis_Direction_density_sample": np.array([]),   # (N, 3), only for '++', 'EE' or 'all'
}

mi = MeasureIABox(data=data_dict, output_file_name="./outfile.hdf5", boxsize=205.0,
				  separation_limits=[0.3, 30.0], num_bins_r=12)
mi.measure_xi_3d(dataset_name="ds1", corr_type="all", num_jk=27, temp_file_path='./')
```

`corr_type` is one of `'gg'`, `'g+'` ($\xi_{ED}$), `'++'` ($\xi_{EE}$), `'both'` (`'g+'` and `'gg'`), `'ED'`,
`'EE'` or `'all'`. The jackknife and its [edge correction](estimator_definitions.md#3d-statistics) work as for
`measure_xi_w`. The box example notebook has a 3D measurement on a mock with 3D axes,
`measureia.mocks.radial_alignment_box_mock_3d`.

## Three-point correlations (box)

`measure_3pcf` measures the projected 3PCFs $\Gamma_{gg+}$ (a shape at the vertex of each triangle, two positions
on its legs) and $\zeta_{ggg}$. They are measured as multipoles $n = -n_\mathrm{max}\dots n_\mathrm{max}$ in the
opening angle $\theta$, and optionally also binned in $\theta$ (see
[Estimator definitions](estimator_definitions.md#projected-three-point-correlations-box)). The input is the
usual box data dictionary:

```python
mi = MeasureIABox(data=data_dict, output_file_name="./outfile.hdf5", boxsize=205.0,
				  separation_limits=[0.3, 8.0], num_bins_r=8, pi_max=20.0, num_nodes=4)
mi.measure_3pcf(dataset_name="ds1", corr_type="both", n_max=20, num_bins_theta=16, num_jk=27,
				temp_file_path="./")
```

- **`corr_type`** is `'gg+'`, `'ggg'` or `'both'`.
- **Separation bins.** Both legs use the object's separation bins, so the output has $n_r^2$ entries per mode.
  Each leg is cut at $|\Pi| < $ `pi_max` from the vertex.
- **`n_max`** (default 20) sets the number of multipoles.
- **`num_bins_theta`** adds the statistic averaged over equal $\theta$ bins on $[0, 2\pi)$.
- **Jackknife.** `num_jk` adds the jackknife realisations and errors. There is **no edge correction**, so take
  the full-sample value as the estimate and the jackknife for its errors only; see the
  [caveat](estimator_definitions.md#three-point-correlations).
- **Responsivity.** The shapes are divided by $2\mathcal{R}$ unless `responsivity=False`.
- **Sign.** $\mathrm{Re}\,\Gamma$ is positive for radial alignment, as $w_{g+}$ is. To compare with V26 or
  Orpheus, see [Conventions](conventions.md#three-point-correlations).

**Cost.** The first call in a session also builds the kernel table of the $RDD$ term, once per binning and
$n_\mathrm{max}$. For 10 separation bins it takes about 30 s on one core at $n_\mathrm{max} = 20$, and about
7 minutes at $n_\mathrm{max} = 100$. It is built in parallel when `num_nodes > 1`, and later calls reuse it.
- **Number of bins.** The cost grows roughly with the cube of the number of separation bins: about 10× for 20
  bins and 100× for 40 bins, at $n_\mathrm{max} = 20$. Only `'ggg'` pays it; `'gg+'` does not use the table.
- **Memory.** A table above 500 MB (from about 20 bins at $n_\mathrm{max} = 20$, or 13 at
  $n_\mathrm{max} = 100$) is not kept: the kernel is computed one bin pair at a time instead. Memory then
  stays small, but every call computes the kernel again.

Rough timings are on [Performance](performance.md).

The box example notebook ends with a 3PCF measurement of the radial-alignment mock.
