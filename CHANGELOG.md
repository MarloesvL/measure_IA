# Changelog

All notable changes to MeasureIA are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and from 1.0.0 onwards
MeasureIA follows [semantic versioning](https://semver.org/spec/v2.0.0.html): breaking changes to the
public API mean a major version bump.

## [Unreleased]

### Added

- **Projected three-point correlations in periodic boxes: `MeasureIABox.measure_3pcf`.** Measures the
  position–position–shape $\Gamma_{gg+}$ (a shape at the vertex of each triangle, two positions on its legs; Vedder
  et al. 2026's $ggI$) and the position-only $\zeta_{ggg}$ (`corr_type` `'gg+'`, `'ggg'` or `'both'`).
  - **Geometry.** Both legs use the object's separation bins, with a $|\Pi| < \Pi_\mathrm{max}$ cut per leg.
  - **Output.** The statistics are multipoles $n = -n_\mathrm{max}\dots n_\mathrm{max}$ in the opening angle
    (`n_max`, default 20). With `num_bins_theta` they are also averaged over equal angle bins.
  - **Shape projection.** The vertex shape is projected on the bisector of the two legs (the ×-projection of
    Porth et al. 2024), with $\mathrm{Re}\,\Gamma > 0$ for radial alignment.
  - **Estimators.** $\Gamma_n = S\tilde D\tilde D_n/RRR_0$ and $\zeta_n = \tilde D\tilde D\tilde D_n/RRR_0$,
    with $\tilde D = D - R$, so both are the connected 3PCFs.
  - **Random terms.** All are analytic, so no random catalogue is needed. The random-vertex term $RDD$ of
    $\zeta$ depends on the data's clustering and is computed from the data's pair sum with a tabulated
    annulus-overlap kernel.
  - **Memory.** The kernel table of $RDD$ grows steeply with the number of separation bins: 41 MB for 10 bins
    and 7.5 GB for 40, at $n_\mathrm{max}=20$. Up to 500 MB it is built in full and kept for later calls. Above
    that, the kernel is computed one bin pair at a time and folded straight into $RDD$, so memory stays small.
  - **Jackknife.** `num_jk` gives a union-deletion jackknife with standard deviations, the covariance of the
    modes $|n| \le$ `n_cov`, and every realisation with all its terms. It has **no edge correction**, so the
    mean of the realisations is biased; use the full-sample value as the estimate.

  Output is written under a new `3pcf` group ([Output](output_structure.md#three-point-correlations-measure_3pcf));
  the definitions are on [Estimator definitions](estimator_definitions.md#projected-three-point-correlations-box)
  and the sign conventions, including how they compare with TreeCorr, Orpheus and Vedder et al. (2026), on
  [Conventions](conventions.md#three-point-correlations).

  Validation ([Validation](validation.md)):
  - **Raw multipoles** agree with TreeCorr 5.1.4 to $\le2\times10^{-7}$ and with Orpheus to machine precision.
  - **Random terms** agree with explicit random catalogues at realistic densities. The amplitude of $RDD$ is
    within $8\times10^{-4}$.
  - **Null tests and known answers.** The null tests pass, and catalogues with planted triangles return
    their known amplitude within 1%.

  A new class, `Measure3PCFBox`, and new modules `triplet_kernel` and `threept_analytic`. Nothing changes for the existing
  methods.

- **3D alignment in periodic boxes: `MeasureIABox.measure_xi_3d`.** Measures how 3D major axes align, in bins
  of the 3D separation $r$ (whole spherical shells, no projection). The input is 3D axis directions, an
  $(M, 3)$ `Axis_Direction`; the axis ratio `q` and the line of sight `LOS` are optional for it. `corr_type`
  selects the pair means $ED(r)$ (`'ED'`) and $EE(r)$ (`'EE'`), the definitions of halotools `ed_3d`/`ee_3d`,
  and the correlation functions $\xi_{gg}(r)$ (`'gg'`), $\xi_{ED}(r)$ (`'g+'`) and $\xi_{EE}(r)$ (`'++'`),
  which divide the same pair sums by the analytic random pairs. `'both'` gives `'g+'` and `'gg'`, `'all'` all
  five. $EE$ and $\xi_{EE}$ need 3D axes on the density sample (`Axis_Direction_density_sample`). Output is
  written under a new `3d` group ([Output](output_structure.md#3d-alignment-measure_xi_3d)); the definitions
  are on [Estimator definitions](estimator_definitions.md#3d-alignment-box).

    The jackknife (`num_jk`) uses the box sub-boxes and union deletion, with brute, tree and multiprocessing
    backends. With `jk_edge_correction=True` (the default) the realisations of the correlation functions get
    the analytic random terms of the existing box correction: the exact $RR_k$, $RD_k$ and $SR_k$ for
    $\xi_{gg}$, and a new $S_{ED}R_k$ for $\xi_{ED}$, minus the integral of $(\hat a\cdot\hat s)^2-1/3$ over
    the part of each shell inside the removed sub-box
    ([Estimator definitions](estimator_definitions.md#3d-statistics)). The pair means need no correction.

    Validated against halotools `ed_3d`, `ee_3d` and `tpcf` to $\le6\times10^{-14}$ (weighted and
    unweighted), against toy catalogues with a known answer, and, for $S_{ED}R_k$, against an explicit random
    catalogue ([Validation](validation.md)). New classes `Measure3DBox` and `Measure3DBoxJackknife`, a new mock
    `measureia.mocks.radial_alignment_box_mock_3d`, and `box_jk_analytic.analytic_ed_terms`.

    With 3D axes the projected methods (`measure_xi_w`, `measure_xi_multipoles`,
    `measure_galaxy_contributions`) raise a clear error, and `measure_xi_3d` raises with projected axes.
    Nothing changes for projected input: every existing output is bit-identical.

## [0.7.0] - 2026-11-06

### Changed

- **Box jackknife: edge correction, on by default (`jk_edge_correction=True`).** Rerun box
  jackknife covariances will change, mostly at large separations. With analytic randoms, a
  delete-one realisation had no random terms that follow the galaxies next to the removed
  sub-box, which inflated the large-scale jackknife errors: by up to $\sim1.5\times$ ($w_{g+}$)
  and $\sim2.4\times$ ($w_{gg}$) on sparse mocks, and $\sim4\times$ / $\sim6\times$ at a number
  density of $10^{-2}\,h^3\,\mathrm{Mpc}^{-3}$. Each realisation now gets the $RD$, $SR$ and $S_+R$
  terms of a uniform random catalogue in the limit of infinitely many randoms, plus the exact $RR$,
  and uses the full estimators $(DD-RD-SR+RR)/RR$ and $(S_+D-S_+R)/RR$
  ([Estimator definitions](estimator_definitions.md#box-jackknife-edge-correction)). The
  jackknife errors now agree with those of a 10$\times$ random catalogue run through MeasureIA
  to 0.95–1.04, for $w$ and the multipoles.

    The shape–shape realisations ($++$, $\times\times$, $+\times$) have no random term in the
    numerator, so for them the correction is the exact $RR$ alone. Without it their large-scale
    jackknife errors were too *small*: for $w_{++}$ out to $r_p = \Pi_\mathrm{max} = L/2$, by up
    to 12%, 4% and 1.6% at $N_\mathrm{jk}$ = 8, 27 and 64 (#90). With `corr_type='++'` the $g+$ / $gg$ realisation groups written as a by-product
    are left uncorrected (use `'all'` to correct everything).

    The full-sample measurement is unchanged, and so is the lightcone.
    `jk_edge_correction=False` reproduces the previous behaviour exactly. New
    per-realisation datasets: `_[i]_RD`, `_[i]_SR` (`xi_gg`) and `_[i]_SplusR` (`xi_g_plus`);
    `_[i]_RR` is now the exact union $RR$. With the correction on, every separation component
    must be at most half the box, or a `ValueError` is raised. `measure_galaxy_contributions`
    still rebuilds the uncorrected jackknife.

    Cost on a box with $n=10^{-2}\,h^3\,\mathrm{Mpc}^{-3}$ (34k galaxies, $N_\mathrm{jk}$ = 8–64):
    1–3% extra run time for $w$ and 9–11% for the multipoles on one core (2–8% with 5 workers:
    the correction uses `num_nodes`), with at most $\sim0.4$ GB extra peak memory.

### Fixed

- **Lightcone $g+$ now projects each shape in its own tangent frame.** `e1`/`e2` are defined
  on the shape galaxy's local (RA, DEC) axes, but the angle $\phi$ they were rotated by was
  measured in the (east, north) frame of the *position-sample* partner. On the curved sky the
  two bases differ by the convergence of the meridians between the two galaxies, so $\phi$
  was off by roughly $\Delta\alpha\,\sin\delta$. That rotated part of $e_+$ into $e_\times$
  and back. $\phi$ is now measured in the shape galaxy's own frame, the convention the
  shape–shape terms already used. It is also exactly treecorr's great-circle bearing (see
  [Conventions](conventions.md)), so the two codes now differ only in how they define the
  separation magnitude.

    Only $g+$ / $g\times$ outputs change ($S_+D$, $S_+R$, $S_\times D$, $\xi_{g+}$,
    $\xi_{g\times}$, $w_{g+}$, the $g+$ multipoles and their jackknife covariances), and only
    on the lightcone. $gg$, the shape–shape products and everything on the box are
    unchanged. Pairs that straddle east–west of each other get rotations of opposite sign, so
    the effect cancels to first order in $w_{g+}$: on the validation mock the change is
    $\lesssim 3\times10^{-4}$ relative per bin. In bins where no pairs migrate across a bin
    edge, the residual against treecorr drops from $\sim 10^{-6}$ to $\sim 10^{-9}$ relative.
    The error grows with declination and opening angle, and is larger in $g\times$.

## [0.6.0] - 2026-10-02

### Added

- **Linear separation bins** ([#78](https://github.com/MarloesvL/measure_IA/issues/78)).
  `MeasureIABox` and `MeasureIALightcone` take `binning='linear'` to space the $r$ / $r_p$
  bins linearly between `separation_limits`, e.g. for the BAO peak. The default stays
  `binning='log'`, so existing results are unchanged; the reported bin centres are the
  arithmetic midpoints of the edges in both schemes, as before.

- **Shape–shape (`++`) correlations, on both entry points.** `corr_type='++'` measures
  $w_{++}$, $w_{\times\times}$ and the parity-odd $w_{+\times}$, plus the $(\ell,s)=(4,4)$
  multipole of $\xi_{++}$; `corr_type='all'` adds $g+$ and $gg$ alongside. `'both'` keeps its
  original meaning — exactly $g+$ and $gg$ — so existing scripts are unaffected.

    The density sample carries its own shapes for this, through
    `Axis_Direction_density_sample`/`q_density_sample` (box) or
    `e1_density_sample`/`e2_density_sample` (lightcone), with matching constructor arguments.
    They are optional, validated only when present, and a shape-shape run without them is
    refused up front rather than after a full pair count. Both the auto case (one catalogue in
    both slots) and a genuine two-catalogue cross correlation are supported.

    Available on every backend — brute, tree and multiprocessing — with jackknife covariance,
    in both geometries. Each sample gets its own responsivity, so the box divides the products
    by $(2\mathcal{R})(2\mathcal{R}_\mathrm{pos})$ and the jackknife applies the
    retained-sample pair per realisation. On the lightcone $\xi_{++} = S_+S_+/RR$: the randoms
    carry no shapes, so there is no $S_+R$ analogue to subtract, and `IA_estimator='clusters'`
    is refused for `'++'` rather than given an invented definition. Shape–shape projects each
    galaxy in its own tangent frame while $g+$ keeps its partner-frame convention — see
    [Conventions](conventions.md).

    $\xi_{\times\times}$ has no published multipole convention, so only the $\xi_{++}$
    multipole is produced; adding the other means choosing a convention rather than filling in
    a number.

    **Cross-validated**: $w_{++}$ against halotools `ii_plus_projected` at a ratio of exactly 1.0
    in every bin, for the auto case *and* the genuine two-catalogue cross correlation (which is
    what pins the $(2\mathcal{R}_\mathrm{shape})(2\mathcal{R}_\mathrm{density})$ responsivity,
    rather than $(2\mathcal{R})^2$); and $w_{++}$/$w_{\times\times}$ against treecorr `GG` at
    $\le3.5\times10^{-3}$ / $\le7.1\times10^{-3}$. $w_{\times\times}$ needs treecorr
    specifically: halotools' `ii_minus_projected` cannot serve as its reference. It builds the
    second sample's marks from the first sample's orientations (reported upstream as
    [halotools_ia#3](https://github.com/duncandc/halotools_ia/issues/3)), and its output changes
    with the sign of the orientation vectors, which carries no physical meaning. Its kernel is
    compiled, so we cannot tell from the outside whether the latter is a defect or an unstated
    input convention; either way it leaves no single value of $w_{\times\times}$ to compare
    against. See `validation/README.md`.

    The mock generators gain `density_shapes=False`, which when set gives the density sample its
    own shapes for the cross case. The extra draws happen strictly after every existing one, so
    default catalogues are byte-identical and the pinned fingerprints are untouched.

- **Shape–shape (`++`) accumulation in the pair kernel.** `pair_kernel.accumulate` and both
  `prepare_*_samples` functions now take `shapes="both"` alongside `True`/`False`, in which
  case the *density* sample carries shapes too and every pair contributes three further
  products: `Splus_Splus` and `Scross_Scross` (the two II signals, $\xi_{++}$ and
  $\xi_{\times\times}$) and the symmetrised `Splus_Scross` (the parity-odd null), each with a
  union-deletion jackknife twin. The density sample's shapes are read from
  `Axis_Direction_density_sample`/`q_density_sample` on the box and
  `e1_density_sample`/`e2_density_sample` on the lightcone, and get their own responsivity, so
  the box divides by $(2\mathcal{R})(2\mathcal{R}_\mathrm{pos})$.

    On the lightcone the shape–shape products project **each galaxy in its own (east, north)
    tangent frame**, while the existing $g+$ terms keep their partner-frame convention
    unchanged — see [Conventions](conventions.md).

    This is internal groundwork: no public method requests it yet, and with `shapes` left at
    `True`/`False` the pair loop, its iteration order and its float summation order are
    untouched, so existing measurements are **bit-identical** (verified across the full
    2697-array, 45-configuration bit-identity matrix) and no slower. The new branch is covered
    by independent $O(N^2)$ references on both geometries and both binnings, and by the
    delete-one jackknife identity.

- `COLIBRE_L400` and `COLIBRE_L200` presets in `SimInfo`, so the box size and $h$ of the COLIBRE
  runs are filled in from the `simulation` tag like the other simulations.
- A documentation page for `measure_galaxy_contributions`, and the method is now shown on the
  `MeasureIABox` API page (it comes from a mixin, so it needed `inherited_members`); the same for
  `assign_jackknife_patches` on both class pages.

### Changed

- **Breaking (lightcone):** an unknown `corr_type` now raises `ValueError` rather than
  `KeyError`, and raises **before** any pair counting rather than at the reduction stage. The
  box has always raised `ValueError` here, via `_validate_measure_options`; the two entry
  points now agree, and a typo costs seconds instead of a full measurement. Code catching
  `KeyError` around `MeasureIALightcone.measure_xi_w` / `measure_xi_multipoles` for this case
  needs updating.

### Fixed

- **Weighted pair counts are now normalised by the weight sums, so every estimator is invariant
  under a constant rescaling of any sample's weights.** The counts were accumulated with
  $w_i w_j$ but divided by $N_a N_b$, which is only right when $\langle w\rangle = 1$ for every
  sample. Otherwise each term carried the product of its two samples' mean weights. For the
  lightcone `IA_estimator='galaxies'` that put $\xi_{g+}$/$w_{g+}$ off by the constant
  $\langle w_S\rangle\langle w_D\rangle / (\langle w_{R_D}\rangle\langle w_{R_S}\rangle)$ — 4.6 on a
  DESI LRG sample in the report that found it — while $\xi_{gg}$/$w_{gg}$ was wrong by a
  bin-dependent amount on both estimators. (The `'clusters'` $g+$ estimator was unaffected: its
  factors cancel.) The box analytic $RR$ had the same issue whenever the weights did not average to 1.
  Both geometries now divide by $W_a W_b$ with $W = \sum w$, removing the self-pairs by their weight
  product $w_D w_S$, matching pycorr, TreeCorr and Corrfunc. A box `num_overlap` override, being an
  object count, is scaled by both samples' mean weights. For unit weights nothing changes: the
  2697-array bit-identity matrix is identical apart from the jackknife fix below.

    **This changes results for any run with weights that do not average to 1.** Tests that had
    pinned the old behaviour (halving every weight quartering $w_{g+}$) now assert invariance, and
    new tests rescale every sample by a different factor, covariance included, on both geometries.

- **The lightcone jackknife used a wrong overlap count in every delete-one realisation.** The
  per-patch self-pair correction was `len(np.where(...))`, which is always 1, so each realisation
  subtracted one pair instead of the shared objects left outside the removed patch. This is a
  $1/N$-level shift in the normalisation, visible only in the realisations and the covariance built
  from them; full-sample outputs never used it. The per-patch sample sizes also counted every
  object, ignoring `masks`; they are now taken over the masked samples.
- **Lightcone jackknife covariances are now correct when `masks` are used.** The patch labels are
  given for the full catalogues, but they were passed unmasked into the masked pair counts, so
  objects were assigned to the wrong patches.
  The measurement itself was right, but its covariance was not (diagonal entries off by factors of up
  to ~50 in a small test). Masking is now exactly equivalent to pre-filtering the catalogues,
  covariance included, which a regression test pins. The box was not affected: it builds its
  regions from the masked positions.
- **The box cross component $e_\times$ no longer depends on the arbitrary sign of `Axis_Direction`.**
  The box pair loop recovered the projection angle with `arccos`, which folds $\phi$ into $[0,\pi]$
  and so maps the physically meaningless axis flip $\hat a\to-\hat a$ to $\phi\to\pi-\phi$.
  $\cos 2\phi$ survives that, but $\sin 2\phi$ changes sign, so the box parity null test
  $\xi_{g\times}$ inherited whichever sign convention the user's shape code happened to emit. It was
  null only when those signs were random; for a catalogue with canonicalised axes (the common case
  — eigenvectors normalised to a positive first component) the spurious signal grew to the size of
  the $g+$ signal itself. $\cos 2\phi$ and $\sin 2\phi$ are now built directly from the dot and 2D
  cross products of the two unit vectors, which are invariant under the flip.

    **This changes published `xi_g_cross` values from the box.** $w_{g+}$, $\xi_{g+}$ and $w_{gg}$ are
    unaffected in exact arithmetic; in floating point the new trig-free form shifts them by at most
    $3\times10^{-15}$ relative to the array scale (measured across the full 2697-array bit-identity
    matrix; the largest movers are jackknife covariances, which are quadratic in the signal). Every
    cross-code validation reference still passes at its existing tolerance. The lightcone path uses
    `arctan2` on true `e1`/`e2` and was never affected — no lightcone output changes at all.

    Locked by exact tests: canonicalising or randomly flipping the axis signs must leave every box
    output bit-identical; a catalogue built from mirrored $\pm\delta$ axis twins must cancel to zero
    in $S_\times D$; and $S_+D$/$S_\times D$ must match an independent $O(N^2)$ reference.
    `MeasureIABase.get_ellipticity_from_direction` is the new helper; `get_ellipticity` is unchanged.
    The new form is also trig-free, which makes a box `measure_xi_w` **~23% faster** (4.45 s vs
    5.75 s for 9600 shapes against 10800 positions on the tree backend).

- The box **parity null test** $\xi_{g\times}$ is written where the documentation says it is. With
  `num_jk > 0` the full-sample `xi_g_cross` datasets inherited the jackknife group name of the
  realisation loop above them, so they ended up in `xi_g_cross/[dataset]_jk[num_jk]/` instead of
  next to the full-sample `xi_g_plus` and `xi_gg` products. Affected `measure_xi_w` and
  `measure_xi_multipoles` on all three box backends (brute, tree, multiprocessing); the values were
  correct, only their location was wrong. Regression tests now pin the placement.
- The output-structure page named the box pair-count datasets as if they were universal; the
  lightcone's `RR`, `RD`, `SR`, `SplusR` and `ScrossR` datasets are now listed too.
- Stale simulation lists in the `ReadData` and `MeasureIABase` docstrings and in the box examples,
  which stopped at `FLAMINGO_L2p8` and omitted the COLIBRE presets.
- `PackageNotFoundError` is no longer re-exported from the `measureia` namespace.

## [0.5.0] - 2026-08-27

### Added

- `MeasureIABox.measure_galaxy_contributions`, which resolves the box estimators **per shape
  galaxy**: for each galaxy and radial bin it returns the projected alignment contribution `Y` and
  the pair count `P`, such that `Y.sum(axis=0)` is the ordinary `xi_g+,2(r)` (`statistic=
  "multipoles"`) or `w_g+(r_p)` (`statistic="w"`). Runs on `num_nodes` cores. With `num_jk > 0` it
  also returns both decomposed by the jackknife patch of the position-sample partner, which
  rebuilds every delete-one realisation without re-counting any pairs. This is the input needed to
  regress the alignment signal on per-galaxy properties: any number of properties can be fitted
  from one pair traversal instead of one correlation-function run per weighting.
- `per_galaxy_jk_sparse` on `pair_kernel.accumulate` (used by default from
  `measure_galaxy_contributions`), storing the per-galaxy jackknife decomposition only for the
  patches each galaxy actually has pairs in. A galaxy's neighbours span a ball of `r_max`, so it
  reaches only a few sub-boxes however many there are, and the rest of the patch axis is
  structurally zero. Pure change of representation — the stored values are identical and a test
  asserts bit-equality with the dense form. For a COLIBRE-L400-sized run (301k shape galaxies,
  125 patches, 12 bins) this is 3.6 GB -> 0.78 GB per array.
- `delete_one_estimator` and `jk_columns` helpers, which rebuild a delete-one realisation from
  the per-galaxy output without the caller needing to know the storage convention.
- `per_galaxy`, `per_galaxy_proj` and `per_galaxy_jk` options on `pair_kernel.accumulate`, which
  provide the above. All default to off, and when off the pair loop, its iteration order and its
  float summation order are unchanged, so existing measurements are bit-identical and no slower.
- A warning when the sky k-means fit does not converge within its iteration limit. The patches
  remain usable, but the regions are less settled than usual.

- `benchmarks/`, a cross-package speed comparison against halotools (periodic box) and TreeCorr
  (lightcone), plus measureia-only profiling. Repo-only, not shipped in the wheel, and it uses the
  existing `[validation]` extra, so no new dependencies. It reuses the binning and catalogue
  builders from `validation/` so a timed run measures the configuration whose cross-package
  agreement is already established, and every timing point is gated on reproducing the reference
  result before it is reported. `benchmarks/FINDINGS.md` records the measured results and, where a
  first analysis turned out to be wrong, says so.

### Changed

- **Pair counting is 1.4x - 1.7x faster.** `pair_kernel.accumulate` selected each galaxy's
  candidate partners with *two* KDTree queries — one at `r_min`, one at `r_max` — and a per-galaxy
  `np.setdiff1d` between them. The inner query was redundant: every `bin_pairs` already discards
  pairs below `r_bins[0]`, and `r_bins[0] == r_min` exactly, on the same metric its tree is built
  on. The set difference nevertheless sorted each galaxy's full candidate list twice (`setdiff1d`
  calls `unique` on both arguments), costing 20-30% of a box measurement to remove 0.6-5% of the
  candidates, while the actual grid accumulation (`np.add.at`) was 2%. Both branches now make a
  single query at the outer radius and let the existing mask do the work.

  Measured on a 12-core laptop, single thread: box `w` and multipoles 1.42x - 1.53x faster at
  `separation_limits=[0.5, 20]`, 1.56x - 1.62x at `[5, 20]`, up to 1.97x at 100k galaxies with one
  pi bin. The gain grows with catalogue size. Peak memory is unchanged or 12-19% lower — the old
  code held three chunk-level index structures at once where the new code holds one.

  Results are unchanged: 2,697 output arrays across 45 configurations — box and lightcone, `w` and
  multipoles, brute / tree / multiprocessing, jackknife on and off, `rp_cut`, masks,
  `measure_galaxy_contributions`, the lightcone `clusters` estimator — are bit-identical to the
  previous implementation, and the halotools and TreeCorr cross-validations reproduce their
  documented agreement exactly.

  **One edge case does change.** A pair whose separation is *exactly* `r_min` was previously
  dropped (`KDTree.query_ball_tree` is inclusive, so such a pair landed in the inner list and the
  set difference removed it) and is now counted, because the binning mask keeps
  `separation >= r_bins[0]`. With floating-point coordinates this is a measure-zero case and no
  test or validation moved. It is *not* measure-zero for gridded or quantised positions: if your
  catalogue sits on a lattice and `r_min` coincides with a lattice separation, pair counts in the
  first radial bin will differ slightly from 0.4.0. Choose an `r_min` that is not an exact lattice
  distance if this matters.

- **Multiprocessing on the lightcone now works, and is much faster where it already did.**
  Two defects, found by the new benchmark suite (`benchmarks/FINDINGS.md` F4):

  1. `MeasureIALightcone.measure_xi_w` and `measure_xi_multipoles` accepted `num_nodes > 1`
     on the **full-sample** path (no jackknife) and then silently ignored it — measured
     speedup at 2, 4 and 8 nodes was exactly 1.00x. Only the jackknife branch had a
     multiprocessing implementation; the full-sample branch dispatched to the tree or brute
     backend regardless. Both classes now have real `_multiprocessing` backends for the
     full-sample path, and the dispatch honours `num_nodes`.
  2. Every pair-count run created its own process pool. Under the `spawn` start method each
     worker re-imports numpy, scipy, h5py, pyccl and measureia, which costs ~0.9 s for a pool
     of 8 *per pool*. A lightcone `corr_type="both"` measurement performs six pair-count runs
     (S+D, S+R, DD, SR, RD, RR), so it paid that startup six times — about 5.5 s of fixed
     overhead, which is why multiprocessing measured **slower** than single-process below
     roughly 40,000 galaxies. A measurement now opens one pool and shares it across all of its
     pair-count runs (`measureia.worker_pool`).

  Effect on the lightcone jackknife path at 8 nodes: **0.19x -> 0.55x** at 9,600 galaxies and
  **0.85x -> 1.82x** at 38,400 — i.e. from *slower than one node* to genuinely faster. The box
  is unchanged, because it only ever performed one pair-count run and so only ever created one
  pool.

  **Numerical note.** Full-sample lightcone measurements run with `num_nodes > 1` now differ
  from 0.4.0 by ~1e-14 relative, in the `S+R` terms only. That is not a correction: it is the
  float summation order that comes from summing partial grids from separate position chunks,
  the same difference the jackknife multiprocessing path has always had against the tree
  backend. Results at `num_nodes = 1` are bit-identical to 0.4.0.

  Multiprocessing is still a net loss below roughly 40,000 galaxies — one pool costs ~0.9 s
  against less work than that — so `num_nodes > 1` is worth setting above that size and not
  below it.

- **Pair counting scales linearly again, and is up to 6x faster at large N.** The
  kernel chunks the sample 100 at a time, builds a KDTree of each chunk and queries it
  against the full tree of the other sample. A dual-tree query can only prune when the
  chunk occupies a small region, and nothing ordered the catalogue to make it so: a sample
  stored grouped by halo, or by id, or shuffled, gave chunks whose bounding box spanned
  essentially the whole volume, and the query degenerated towards brute force. On the
  package's own mock at 100,000 galaxies the chunk extent was 619 Mpc inside a 711 Mpc box.

  The kernel now visits the chunked sample in Morton (Z-order) spatial order, computed on
  the same coordinates the KDTree is built on. The pairs counted are identical; only the
  order in which they are visited changes.

  Effect at fixed number density, where the pair count is linear in N so the ideal scaling
  exponent is 1.0. Measured single-threaded, cumulative with the candidate-selection change
  above:

  | measurement | 9,600 | 38,400 | 100,000 | scaling exponent |
  |---|---:|---:|---:|---:|
  | box multipoles | 1.8x | 2.7x | **4.3x** | 1.28 -> **1.00** |
  | box `w` | 1.7x | 2.0x | **2.6x** | 1.25 -> 1.12 |
  | lightcone multipoles | 1.9x | 3.5x | **6.2x** | 1.46 -> **1.02** |
  | lightcone `w` | 1.3x | 1.8x | 2.8x | 1.37 -> **1.03** |

  (The lightcone `w` row is the effect of this change alone; unlike the other three its
  0.4.0 baseline was not captured, so no cumulative figure is quoted for it.)

  The gains grow with catalogue size because this fixes a scaling exponent rather than a
  constant. `measure_xi_w` on the box retains an exponent of 1.12: its KDTree is built on
  the 2D projection, so its query returns a cylinder through the full box depth and the
  number of candidate pairs genuinely grows as the box does. That is real pair work, not
  overhead, and is tracked separately (`benchmarks/FINDINGS.md` F2).

  **This also removes a performance trap.** Because the effect depended on how the input
  catalogue happened to be sorted, two users running identical science on identically sized
  catalogues could see very different runtimes — a spatially ordered file (some simulations
  store Peano-Hilbert ordered) was fast, a halo-ordered or shuffled one slow, with nothing
  to explain it. Runtime no longer depends on input ordering.

  **Numerical note.** Results are unchanged in content but not bit-for-bit: visiting
  galaxies in a different order changes the order in which their contributions are summed,
  so floating-point grids differ from 0.4.0 by ~1e-14 relative. Integer pair counts (`DD`,
  `SR`) are exactly unchanged, which is the check that the same pairs are being counted.
  Per-galaxy outputs from `measure_galaxy_contributions` are still indexed by the caller's
  galaxy order — the kernel maps its internal ordering back, and two tests assert this
  against an independent brute-force count and against a shuffled input, because the
  existing per-galaxy tests sum over the galaxy axis and so could not have caught a
  permutation.

### Removed

- `MeasureIABase.setdiff2D` and `MeasureIABase.setdiff_omit`. They existed only to serve the
  candidate-selection set difference removed above and had no remaining caller. They were generic
  nested-list helpers rather than part of the measurement API; if you were calling them,
  `np.setdiff1d` per row is the direct replacement.

- The analytic `RR` in the box is now normalised by `Num_position * Num_shape - num_overlap`, one formula
  replacing four ad-hoc branches, where `num_overlap` is the number of objects present in both samples. The
  two `get_random_pairs*` functions previously disagreed with each other about this: the (rp, pi) form
  assumed the samples were independent while the (r, mu_r) form assumed the shape sample was drawn from the
  position sample, so `w_g+` and `xi_g+,2` measured from one catalogue differed by `N/(N-1)` for no stated
  reason. The overlap is now measured from the coordinates instead of assumed, matching what the lightcone
  already did through `num_samples["D_S"]`. `MeasureIABox` gains a `num_overlap` argument to override it;
  `num_overlap=0` reproduces the convention of external codes such as halotools and corr_pc, and the
  cross-code validation runs now pass it explicitly rather than correcting for the difference afterwards.
  Box `w_gg`/`w_g+` values shift by `N/(N-1)` when the samples overlap; `xi_gg`/`xi_g+,2` are unchanged.

### Fixed

- Jackknife patch labels are now always computed against the centres the fit returns. When the
  k-means hit its iteration limit, `assign_jackknife_patches` mixed labels from two different
  centre sets across its four samples, so the delete-one jackknife removed non-corresponding sky
  regions and biased the covariance without raising anything. Reachable only on a non-converging
  fit, which the default of 100 iterations made rare.

## [0.4.0] - 2026-08-11

The first release that installs with a plain `pip install measureia`: every earlier published version
declared a dependency that is not on PyPI, so the resolver failed for everyone.

### Added

- `measureia.mocks`: the seeded radial-alignment mock catalogues now ship with the package, so the
  examples and the validation comparisons can be reproduced from a plain `pip install`.
- A warning when jackknife patch assignment leaves any sample with patches holding fewer than ten
  objects, naming the thin samples and advising more randoms or a lower `num_jk`.
- `LICENSE` (MIT). The licence was claimed in the README and `CITATION.cff` but the text was missing
  from the repository entirely.
- PyPI metadata: licence, classifiers, keywords and project URLs for the documentation, repository,
  issues, changelog and the Zenodo archive.
- Stored jackknife patch labels inside the committed validation reference files, so cross-code
  covariance comparisons no longer depend on how patches happen to be generated.

### Changed

- **Breaking:** `MeasureIALightcone.measure_xi_w` and `measure_xi_multipoles` no longer accept
  `measure_cov`. The jackknife covariance is measured when `jk_patches` is given or `num_jk > 0`, and
  skipped otherwise — the same rule the box already used. Migration is to delete the argument.
  The previous default (`measure_cov=True` with no patch information) raised, so no working code
  depended on it.
- Jackknife sky patches are now built by MeasureIA's own spherical k-means (`measureia.kmeans_sphere`)
  rather than `kmeans_radec`. Patch assignments differ slightly from previous versions, so jackknife
  covariances shift correspondingly; the signal itself is unaffected.
- `assign_jackknife_patches` requires `num_jk` to be no larger than the number of position randoms.
  The previous "at least ten randoms per patch" limit was an artefact of the old backend's sampling.
- `assign_jackknife_patches` no longer touches the global NumPy or stdlib random state.

### Removed

- The `kmeans-radec` dependency. It was not on PyPI, which made `pip install measureia` fail to
  resolve for every published version, and it is GPL-2 licensed.

### Fixed

- `pip install measureia` now works in one command, with every dependency available from PyPI.
- `requirements.txt` listed pre-NumPy-2 pins (`numpy~=1.26.2`) and `pathos`, which is no longer a
  dependency.
- The example scripts and notebooks ran against test fixtures that had been deleted, or against empty
  placeholder arrays; they now run as-is on the bundled mocks.
- The lightcone example passed `rp_cut` to `measure_xi_multipoles`, which that method does not accept.

## [0.3.0] - 2026-01-09

- Lightcone methods and their cross-code validation against halotools, treecorr and corr_pc.
- Multiprocessing for the lightcone `w` and multipole measurements.
- Optional responsivity factor for the shape calibration.
- NumPy 2 support, with the supported range widened to Python 3.10 – 3.14 and tested across all of
  them in CI.
- Documentation site (mkdocs + mkdocstrings) covering input, output, conventions, estimator
  definitions and validation.

## [0.2.1] - 2025-10-27

## [0.2.0] - 2025-10-24

## [0.1.0] - 2025-10-02

Initial release: `MeasureIABox` with the projected correlations `w_gg` and `w_g+`, the multipole
moment estimator, and sub-box jackknife covariances.

<!--
  0.1.0 - 0.2.1 are listed for completeness; their entries were reconstructed from the tags rather
  than kept at the time. Fill in the 0.2.x lines if the detail is worth having.
-->

[Unreleased]: https://github.com/MarloesvL/measure_IA/compare/v0.7.0...HEAD
[0.7.0]: https://github.com/MarloesvL/measure_IA/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/MarloesvL/measure_IA/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/MarloesvL/measure_IA/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/MarloesvL/measure_IA/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/MarloesvL/measure_IA/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/MarloesvL/measure_IA/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/MarloesvL/measure_IA/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/MarloesvL/measure_IA/releases/tag/v0.1.0
