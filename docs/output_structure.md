# Output file structure
Your output file with your own input of [output_file_name, snapshot, dataset_name, num_jk] will have the following structure:

```
[output_file_name]  
└── Snapshot_[snapshot]                                 Optional. If input [snapshot] is None, this group is omitted.
	├── w_gg
	│	├── [dataset_name]								w_gg values for each r_p bin
	│	├── [dataset_name]_rp							r_p mean bin values
	│	├── [dataset_name]_mean_[num_jk]				mean w_gg value of all jackknife realisations
	│	├── [dataset_name]_jackknife_cov_[num_jk]		jackknife estimate of covariance matrix
	│	├── [dataset_name]_jackknife_[num_jk]			sqrt of diagonal of covariance matrix (size of errorbars)
	│	└── [dataset_name]_jk[num_jk]					group containing all jackknife realisations for this dataset
	│		├── [dataset_name]_[i]						jackknife realisations with i running from 0 to num_jk - 1
	│		└── [dataset_name]_[i]_rp					r_p bin values of each jackknife realistation
	├── w_g_plus
	│	├── [dataset_name]								w_g+ values for each r_p bin
	│	├── [dataset_name]_rp							r_p mean bin values
	│	├── [dataset_name]_mean_[num_jk]				mean w_g+ value of all jackknife realisations
	│	├── [dataset_name]_jackknife_cov_[num_jk]		jackknife estimate of covariance matrix
	│	├── [dataset_name]_jackknife_[num_jk]			sqrt of diagonal of covariance matrix (size of errorbars)
	│	└── [dataset_name]_jk[num_jk]					group containing all jackknife realisations for this dataset
	│		├── [dataset_name]_[i]						jackknife realisations with i running from 0 to num_jk - 1
	│		└── [dataset_name]_[i]_rp					r_p bin values of each jackknife realistation
	└──  w
		├── xi_gg
		│	├── [dataset_name]							xi_gg grid in (r_p,pi)
		│	├── [dataset_name]_rp						r_p mean bin values
		│	├── [dataset_name]_pi						pi mean bin values
		│	├── [dataset_name]_RR_gg					RR grid in (r_p,pi)
		│	├── [dataset_name]_DD						DD grid in (r_p,pi) (pair counts)
		│	└── [dataset_name]_jk[num_jk]				group containing all jackknife realisations for this dataset
		│		├── [dataset_name]_[i] 					jackknife realisations with i running from 0 to num_jk - 1
		│		└── [dataset_name]_[i]_[x]				with x in [rp, pi, RR, DD] as above, plus RD and SR (box, jk_edge_correction)
		├── xi_g_plus
		│	├── [dataset_name]							xi_g+ grid in (rp_,pi)
		│	├── [dataset_name]_rp						r_p mean bin values
		│	├── [dataset_name]_pi						pi mean bin values
		│	├── [dataset_name]_RR_g_plus				RR grid in (r_p,pi)
		│	├── [dataset_name]_SplusD					S+D grid in (r_p,pi)
		│	└── [dataset_name]_jk[num_jk]				group containing all jackknife realisations for this dataset
		│		├── [dataset_name]_[i] 					jackknife realisations with i running from 0 to num_jk - 1
		│		└── [dataset_name]_[i]_[x]				with x in [rp, pi, RR, SplusD] as above, plus SplusR (box, jk_edge_correction)
		└── xi_g_cross
			├── [dataset_name]							xi_gx grid in (r_p,pi)
			├── [dataset_name]_rp						r_p mean bin values
			├── [dataset_name]_pi						pi mean bin values
			├── [dataset_name]_RR_g_cross				RR grid in (r_p,pi)
			├── [dataset_name]_ScrossD					SxD grid in (r_p,pi) (pair counts)
			└── [dataset_name]_jk[num_jk]				group containing all jackknife realisations for this dataset
				├── [dataset_name]_[i] 					jackknife realisations with i running from 0 to num_jk - 1
				└── [dataset_name]_[i]_[x]				with x in [rp, pi, RR_g_cross, ScrossD] as above

```

## Shape-shape (`corr_type='++'`)

A shape–shape run adds three more families, in exactly the shape of the ones above. The top level
gains `w_plus_plus`, `w_cross_cross` and `w_plus_cross` (or `multipoles_plus_plus` — only $\xi_{++}$
is decomposed, see [Estimator definitions](estimator_definitions.md#multipoles)), each with the same
`_rp`, `_mean_[num_jk]`, `_jackknife_cov_[num_jk]`, `_jackknife_[num_jk]` and `_jk[num_jk]` entries
as `w_g_plus`. Under `w` (or `multipoles`) the grids are:

```
	└──  w
		├── xi_plus_plus
		│	├── [dataset_name]							xi_++ grid in (r_p,pi)
		│	├── [dataset_name]_rp						r_p mean bin values
		│	├── [dataset_name]_pi						pi mean bin values
		│	├── [dataset_name]_RR						RR grid in (r_p,pi)
		│	├── [dataset_name]_SplusSplus				S+S+ grid in (r_p,pi)
		│	└── [dataset_name]_jk[num_jk]				group containing all jackknife realisations
		│		├── [dataset_name]_[i] 					jackknife realisations, i from 0 to num_jk - 1
		│		└── [dataset_name]_[i]_[x]				with x in [rp, pi, RR, SplusSplus] as above
		├── xi_cross_cross								as above, with ScrossScross in place of SplusSplus
		└── xi_plus_cross								as above, with SplusScross in place of SplusSplus
```

Note the random-pair grid is called `RR` here, not `RR_plus_plus`: all three products divide by the
same random pairs as $\xi_{g+}$, because they count the same pairs.

Unlike `xi_g_cross`, the parity null `xi_plus_cross` **does** get per-realisation jackknife entries
and a covariance, since it is produced by the same pass as the two signals rather than as a
full-sample-only extra.

The pair-count dataset names above (`RR_gg`, `RR_g_plus`, `RR_g_cross`, `DD`, `SplusD`, `ScrossD`) are the
**box** ones; the lightcone writes a different set, listed under [Box vs lightcone](#box-vs-lightcone) below.
The `xi_g_cross` group holds the parity null test $\xi_{g\times}$ and, unlike `xi_gg` and `xi_g_plus`, is
written for the full sample only - there are no per-realisation jackknife entries for it in either geometry.

If you choose to measure multipoles instead of wg+, all 'w' will be replaced by 'multipoles' - or both will appear, if you have measured both.
For the multipoles, all xi_g+, DD (etc) grids are in (r, mu_r), not in (r_p, pi) and the suffixes of the bin values are also replaced by '_r' and '_mu_r' accordingly.
In one file, multiple redshift (snapshot) measurements can be saved without being overwritten, as well as the jackknife
information for different numbers of jackknife realisations (num_jk) for the same dataset.

## 3D alignment (`measure_xi_3d`)

The 3D statistics are written under a `3d` group (below `Snapshot_[snapshot]` if a snapshot is given), one
subgroup per statistic. Which subgroups appear depends on `corr_type` (see
[Estimator definitions](estimator_definitions.md#3d-alignment-box)):

```
[output_file_name]
└── 3d
	├── xi_gg										corr_type 'gg', 'both', 'all'
	│	├── [dataset_name]							xi_gg(r) = DD / RR - 1
	│	├── [dataset_name]_r						r mean bin values
	│	├── [dataset_name]_DD						weighted pair counts
	│	├── [dataset_name]_RR						analytic random pairs of each shell
	│	├── [dataset_name]_mean_[num_jk]			as for w_gg, with jackknife
	│	├── [dataset_name]_jackknife_cov_[num_jk]
	│	├── [dataset_name]_jackknife_[num_jk]
	│	└── [dataset_name]_jk[num_jk]				jackknife realisations
	│		├── [dataset_name]_[i]					realisation i, from 0 to num_jk - 1
	│		└── [dataset_name]_[i]_[x]				x in [r, DD, RR], plus RD and SR (jk_edge_correction)
	├── xi_g_plus									corr_type 'g+', 'both', 'all': xi_ED(r) = S_ED D / RR
	│	├── ...										as xi_gg, with SD (= S_ED D) in place of DD;
	│	└── ...										realisations add SR (= S_ED R, jk_edge_correction)
	├── xi_plus_plus								corr_type '++', 'all': xi_EE(r) = S_EE S / RR, with SS in place of DD
	├── ED											corr_type 'ED', 'all': ED(r) = S_ED D / DD, with SD and DD
	└── EE											corr_type 'EE', 'all': EE(r) = S_EE S / DD, with SS and DD
```

Every subgroup has `[dataset_name]_r` and, with `num_jk > 0`, the `_mean_[num_jk]`,
`_jackknife_cov_[num_jk]`, `_jackknife_[num_jk]` and `_jk[num_jk]` entries. The realisations of `ED` and `EE`
hold their `_SD`/`_SS` and `_DD` sums; those of the three `xi_*` groups hold their numerator and `_RR`.
`ReadData.read_MeasureIA_output` does not read these groups yet: read them with `read_cat` and a `sub_group`
such as `"3d/ED/"`, or with `h5py`.

## Three-point correlations (`measure_3pcf`)

The 3PCFs are written under a `3pcf` group (below `Snapshot_[snapshot]` if a snapshot is given), with one
subgroup per statistic (see [Estimator definitions](estimator_definitions.md#projected-three-point-correlations-box)).
Throughout, $n_r$ is the number of separation bins, $N_n = 2n_\mathrm{max}+1$ the number of modes, and
$N_\theta$ = `num_bins_theta`. Multipole arrays are indexed `[n, r1, r2]` and run from
$n = -n_\mathrm{max}$ to $n_\mathrm{max}$, as listed in `_n`.

```
[output_file_name]
└── 3pcf
	├── gg_plus										corr_type 'gg+' or 'both'
	│	├── [dataset_name]							Gamma_n, (N_n, n_r, n_r) complex
	│	├── [dataset_name]_SDD						raw S D D_n, divided by 2R, (N_n, n_r, n_r) complex
	│	├── [dataset_name]_SRD						analytic S R D at n = +1, (n_r, n_r) complex
	│	├── [dataset_name]_SDR						analytic S D R at n = -1, (n_r, n_r) complex
	│	├── [dataset_name]_RRR						analytic R R R at n = 0, (n_r, n_r)
	│	├── [dataset_name]_SD						2-point sum SD(r) of the random-leg terms, (n_r,) complex
	│	├── [dataset_name]_n						mode indices n, (N_n,)
	│	├── [dataset_name]_r						separation bin centres, (n_r,)
	│	├── [dataset_name]_binned					with num_bins_theta: Gamma averaged over each theta bin,
	│	│											(n_r, n_r, N_theta) complex
	│	├── [dataset_name]_theta					with num_bins_theta: theta bin centres on [0, 2 pi)
	│	├── [dataset_name]_mean_[num_jk]			with num_jk: mean of the realisations (biased, see below)
	│	├── [dataset_name]_jackknife_[num_jk]		jackknife std, complex: std(Re) + i std(Im)
	│	├── [dataset_name]_jackknife_cov_[num_jk]	covariance of [Re, Im] of the modes |n| <= n_cov
	│	├── [dataset_name]_jackknife_cov_n_[num_jk]	the modes in that covariance
	│	├── [dataset_name]_binned_mean_[num_jk]		with num_bins_theta and num_jk: as above, for _binned
	│	├── [dataset_name]_binned_jackknife_[num_jk]
	│	└── [dataset_name]_jk[num_jk]				jackknife realisations
	│		└── [dataset_name]_[i][suffix]			realisation i, from 0 to num_jk - 1, with every suffix above
	└── ggg											corr_type 'ggg' or 'both'
		├── [dataset_name]							zeta_n, (N_n, n_r, n_r) complex
		├── [dataset_name]_DDD						raw D D D_n, (N_n, n_r, n_r) complex
		├── [dataset_name]_RDD						analytic random-vertex term, (N_n, n_r, n_r) complex
		├── [dataset_name]_DDR						analytic D D R at n = 0, (n_r, n_r)
		├── [dataset_name]_DRD						analytic D R D at n = 0, (n_r, n_r)
		├── [dataset_name]_RRR						analytic R R R at n = 0 (= Q), (n_r, n_r)
		├── [dataset_name]_DD						weighted pair counts DD(r) around the vertices, (n_r,)
		└── ...										_n, _r, _binned, _theta and the jackknife entries, as for gg_plus
```

Notes:
- **What is stored.** Every term is written, so the estimator can be rebuilt or changed, for example with
  explicit randoms. $\Gamma_n = (SDD_n - SRD\,\delta_{n,1} - SDR\,\delta_{n,-1})/RRR$ and
  $\zeta_n = [DDD_n - RDD_n - \delta_{n0}(DDR + DRD - 2RRR)]/RRR$.
- **Jackknife.** Use the full-sample `[dataset_name]` as the estimate, not `_mean_[num_jk]`: without an edge
  correction the mean of the realisations is biased (see
  [Covariance](estimator_definitions.md#three-point-correlations)).
- **Reading.** `ReadData.read_MeasureIA_output` does not read these groups. Use `read_cat` with
  `sub_group="3pcf/gg_plus/"` (or `"3pcf/ggg/"`), or `h5py`.

## Box vs lightcone

The structure above applies to both `MeasureIABox` and `MeasureIALightcone`. Two things differ:

- The `Snapshot_[snapshot]` group only appears for the box, when a `snapshot` label is given at initialisation;
  the lightcone has no snapshot grouping and this level is omitted.
- The random–random grids are computed **analytically** from the sample sizes and volume for the box, and
  counted from the **explicit random catalogues** for the lightcone. Bins with zero empirical random–random
  pairs are left as `NaN` (the estimator is undefined there) and trigger a warning advising more randoms —
  see the [Estimator definitions](estimator_definitions.md).
- **The pair-count datasets therefore differ by geometry.** The box stores one analytic grid per group, named
  after that group; the lightcone stores a single `RR` grid plus the density–random and shape–random terms of
  the Landy–Szalay estimators:

| group | box | lightcone |
|---|---|---|
| `xi_gg` | `[dataset_name]_DD`, `[dataset_name]_RR_gg` | `[dataset_name]_DD`, `[dataset_name]_RR`, `[dataset_name]_RD`, `[dataset_name]_SR` |
| `xi_g_plus` | `[dataset_name]_SplusD`, `[dataset_name]_RR_g_plus` | `[dataset_name]_SplusD`, `[dataset_name]_SplusR` |
| `xi_g_cross` | `[dataset_name]_ScrossD`, `[dataset_name]_RR_g_cross` | `[dataset_name]_ScrossD`, `[dataset_name]_ScrossR` |

## Per-galaxy contributions

`measure_galaxy_contributions` (box only, see [Per-galaxy contributions](galaxy_contributions.md)) writes to a
separate top-level `galaxy_contributions` group, under `w` or `multipoles` according to its `statistic`
argument. With `M` shape galaxies and `K` the largest number of jackknife patches any single galaxy has pairs
in:

```
galaxy_contributions
└── multipoles                                          'w' when statistic="w"
	├── [dataset_name]_Y							(M, num_bins_r)   per-galaxy contribution; sums over
	│												  galaxies to the ordinary estimator
	├── [dataset_name]_P							(M, num_bins_r)   pairs each galaxy contributed through
	├── [dataset_name]_r							(num_bins_r,)     r (or r_p) mean bin values
	└── [dataset_name]_jk[num_jk]					only when num_jk > 0
		├── Y_jk_values							(M, K, num_bins_r)  Y decomposed by the position partner's
		│											  patch, stored raw (no 2R, no RR amplitude)
		├── P_jk_values							(M, K, num_bins_r)  the same decomposition of P
		├── jk_patches							(M, K)              which patch each stored column is
		├── jk_shape							(M,)                the patch of each shape galaxy
		├── R_jk								(num_jk,)           delete-one responsivities
		├── rr_ratio							(num_jk,)           RR_jk / RR amplitude ratios
		└── attribute 'R'						full-sample responsivity
```

The jackknife arrays are sparse along the patch axis: only the patches a galaxy actually has pairs in are
stored, which is what `jk_patches` records. Use `delete_one_estimator` / `jk_columns` to read them rather
than indexing the patch axis directly.

## Reading the output file

The output file is a plain HDF5 file, so it can be read with `h5py` using the paths above. The package also
ships a [`ReadData`](api/ReadData.md) class that knows this structure and takes care of the optional
`Snapshot_[snapshot]` group for you:

```python
from measureia import ReadData

reader = ReadData(
    simulation=None,            # simulation tag used at measurement time (None if the boxsize was given directly)
    catalogue="example_IA_box",  # output file name *without* the .hdf5 extension
    snapshot=None,              # snapshot label; 99 would select the "Snapshot_99" group
    data_path="./",             # folder holding <catalogue>.hdf5
)
```

The file that is read is `data_path + catalogue + ".hdf5"`, and every dataset path is taken relative to
`Snapshot_[snapshot]/` when a `snapshot` is given (and relative to the file root when it is not).

### `read_MeasureIA_output(dataset_name, num_jk)`

The convenience route: it looks for every correlation function of one dataset and fills the corresponding
attributes on the object, leaving whatever is not in the file at `None`.

```python
reader.read_MeasureIA_output("mock", 27)   # dataset_name and num_jk of the run that wrote the file

plt.errorbar(reader.rp, reader.w_gp, yerr=reader.errors_w_gp)
```

| attribute | contents |
| --- | --- |
| `rp`, `r` | mean bin values of the projected (`w`) and 3D (`multipoles`) statistics |
| `w_gg`, `w_gp` | `w_gg` and `w_g+` per `r_p` bin |
| `multipoles_gg`, `multipoles_gp` | the monopole of `xi_gg` and the quadrupole of `xi_g+` per `r` bin |
| `w_pp`, `w_xx`, `w_px` | `w_++`, `w_xx` and the parity-odd null `w_+x` per `r_p` bin (shape-shape runs) |
| `multipoles_pp` | the hexadecapole of `xi_++` per `r` bin |
| `cov_*`, `errors_*` | jackknife covariance matrices and the sqrt of their diagonals (the error bars), one pair per attribute above — e.g. `cov_w_gp`/`errors_w_gp`, `cov_w_pp`/`errors_w_pp`, `cov_multipoles_pp`/`errors_multipoles_pp` |

Notes:

- `num_jk` must match the number of jackknife regions of the run that wrote the file, since it is part of the
  dataset names. Pass `num_jk=None` to read only the measurements and skip the covariance.
- The shape-shape attributes are filled only by a `corr_type='++'` or `'all'` run and stay `None` otherwise;
  `multipoles_xx` does not exist, since `xi_xx` is deliberately not decomposed (see
  [Estimator definitions](estimator_definitions.md#multipoles)).
- Statistics that were never measured (e.g. the multipoles, if only `measure_xi_w` was called) stay `None`,
  and so do the covariance attributes when the run used `num_jk=0`. All attributes are reset at the start of
  every call, so the same object can be reused for several datasets.
- The method reads the final correlation functions only. The pair-count grids under `w`/`multipoles` and the
  individual jackknife realisations are not touched; use `read_cat` for those.

### `read_cat(dataset_name, cut=None, indices=None)`

The direct route: it returns one dataset as an array, by name. The group it sits in is given with `sub_group`
at initialisation, which lets you reach anything in the file, including the terms of the estimators and the
individual jackknife realisations:

```python
reader = ReadData(None, "example_IA_box", None, sub_group="w_g_plus/", data_path="./")
wgp = reader.read_cat("mock")                      # w_g+ values
rp = reader.read_cat("mock_rp")                    # r_p bin values
wgp_error = reader.read_cat("mock_jackknife_27")   # error bars

grids = ReadData(None, "example_IA_box", None, sub_group="w/xi_g_plus/", data_path="./")
splusd = grids.read_cat("mock_SplusD")             # S+D pair counts on the (r_p, pi) grid
realisation_0 = grids.read_cat("mock_jk27/mock_0")  # first jackknife realisation
```

Pass `cut=[start, stop]` to read a slice, or `indices` to read a selection of elements, instead of the whole
dataset.

### `read_modelling_outputs(catalogue)`

A helper for the results of a subsequent modelling step: it reads `A_IA`/`b_g` amplitudes and their errors
that were stored as HDF5 attributes on the `w` and/or `multipoles` groups of `catalogue`, into
`w_A_IA`, `w_A_IA_err`, `w_b_g`, `w_b_g_err` and their `multipoles_` counterparts. These attributes are not
written by the measurement code itself.

A worked example of both reading routes is in `examples/example_read_and_plot.py` and in the example
notebooks — see [Usage](usage.md).
