# Cross-package validation

This directory validates measureia's correlation-function estimators against
independent, publicly available implementations. It complements the unit and
analytic tests in `tests/` (which check internal consistency and brute-force
expectations) by checking full pipelines against external codes.

## How it works

- **Mock data** (`measureia.mocks`): all comparisons run on a seeded
  synthetic catalogue with a strong, non-null IA signal — centrals placed
  uniformly in a periodic box, satellites scattered around them with a
  Gaussian profile, and satellite projected major axes pointing at their own
  central plus Gaussian angle noise ("radial alignment"). Both codes read
  byte-identical inputs, so ratios are meaningful in every bin.
- **Runnable scripts** (`run_*.py`): one script per comparison. Each script
  always computes the measureia side. If the external package is installed,
  it also computes the external side and writes it to
  `reference_outputs/*.hdf5`; otherwise it compares against the committed
  reference file.
- **Reference outputs** (`reference_outputs/`): small committed HDF5 files
  holding the *external* package's results (plus version metadata). The
  pytest layer (`tests/test_validation_references.py`) compares measureia
  against these, so CI and reviewers get a genuine cross-package check
  without installing the external packages.

To install the external packages:

```bash
pip install measureia[validation]   # halotools + treecorr
```

## Comparisons and known convention differences

### Box w_gg / w_g+ vs halotools (`run_box_halotools.py`)

Compares `MeasureIABox.measure_xi_w` against
`halotools.mock_observables.ia_correlations.gi_plus_projected` (w_g+) and
`halotools.mock_observables.wp` (w_gg), both with analytic randoms in a
periodic box, distant-observer LOS along z.

- **Responsivity**: measureia divides the S+D sum by 2R with
  R = 1 − ⟨e²⟩/2; halotools does not. Therefore
  `w_g+^measureia × 2R = w_g+^halotools`. This is the only expected
  difference; the agreement is exact up to floating-point noise because both
  codes use analytic RR counts (verified: the RR volume factors match
  analytically).
- **Result** (halotools 0.9.4, 2026-07-16): with the 2R factor applied,
  w_g+ agrees to a maximum relative difference of 2×10⁻¹³ and w_gg to
  4×10⁻¹⁵ across all bins — machine precision. Enforced at rtol=1e-10 in
  `tests/test_validation_references.py`.

### Box w_++ / w_xx vs halotools (`run_box_shape_shape_halotools.py`)

Compares `MeasureIABox.measure_xi_w(corr_type='++')` against
`halotools.mock_observables.ia_correlations.ii_plus_projected` and
`ii_minus_projected`, on the **II auto-correlation of the shape (satellite)
sample**: the same catalogue goes into both sample slots, which is what
halotools does with `sample2=sample1`, and which carries a real signal because
satellites of a shared central are aligned with each other through it. This
also exercises measureia's auto path (`num_overlap` detects the full overlap;
`num_overlap=0` is passed to state halotools' N₁·N₂ convention explicitly).

- **Responsivity**: a shape-shape product carries one factor per sample, and
  both slots hold the same catalogue, so
  `w_++^measureia × (2R)² = w_++^halotools`. halotools applies none.
- **Result** (halotools 0.9.4, 2026-09-04): `w_++` agrees with a ratio of
  **exactly 1.0 in all ten bins** — machine precision, as for the g+ leg, both
  codes using analytic RR. Enforced at `rtol=1e-10` in
  `tests/test_validation_references.py` (`TestBoxShapeShapeAgainstHalotools`).
  The parity-odd `w_+x` comes out below 25% of `w_++` and is pinned there.

- **The genuine two-catalogue cross correlation is checked too**, not only the
  auto case: the density sample (centrals + satellites, carrying their own
  shapes via `radial_alignment_box_mock(density_shapes=True)`) against the shape
  sample. The two samples then have *different* responsivities, so the factor is
  `(2R_shape)(2R_density)` rather than `(2R)²` — the part of the estimator the
  auto case cannot pin down. Ratio again **exactly 1.0 in all ten bins**, with
  guards that the cross result really differs from the auto one and that the two
  responsivities really differ.

- **A second halotools defect, distinct from the sign dependence.** As of 0.9.4,
  `ii_minus_projected` builds the second sample's marks from the *first*
  sample's orientations — `marks2[:, 1] = orientations1[:, 0]` where
  `ii_plus_projected` correctly uses `orientations2`. It raises outright when the
  two samples differ in length (which is how it was found here) and would
  silently use the wrong orientations if they happened to match. So the cross
  leg calls only `ii_plus_projected`.

- **`w_xx` is deliberately NOT enforced against halotools.** halotools' cross
  component is defined as `e_-(j|i) = e_j sin(2φ)` with `cos φ = ô_j · r̂`, and
  its value depends on the *sign* of the orientation vectors — a degree of
  freedom that carries no physical meaning, since `ô` and `−ô` describe the
  same shape. halotools documents no required sign convention, and none of the
  ones tried here reconciles the two codes, so `ii_minus_projected` has no
  single value for `w_xx` to be compared against. (This is not a claim about
  halotools' internals, which are compiled; it is what the outputs do.)

  Four other explanations were tested and ruled out on this mock:

  | Alternative | Evidence against |
  |---|---|
  | different pair set or binning | `w_++` agrees at ratio 1.0 on the same pairs |
  | a global sign / handedness convention | no uniform ±1; ratios span −1.04 to +6.44 |
  | `ii_minus` is really ξ₋ = ξ₊₊ − ξ_×× | ratio to `w_++ − w_xx` scatters (−2.98, +13.8, −0.67, …) |
  | a particular input orientation convention | raw, +x, +y and −x canonicalisations all scatter (±x agree, as a *global* flip cancels in a product) |

  What is left is the sign dependence, measured directly:

  | | identical under a per-galaxy axis flip? |
  |---|---|
  | measureia `w_++` | yes (bitwise) |
  | measureia `w_xx` | yes (bitwise) |
  | halotools `ii_plus` (`weight_func_id=5`) | yes (bitwise) |
  | halotools `ii_minus` (`weight_func_id=6`) | **no — 113% change** |

  measureia's own box `e_x` had the same sensitivity until the axis-direction
  sign fix (see that CHANGELOG entry), which is what prompted looking for it
  here.

  The invariance above is necessary but not sufficient — a statistic can be
  convention-independent and still wrong in sign or amplitude — so `w_xx` is
  validated separately against treecorr GG, below.

  Both halves of the table are pinned by
  `TestShapeShapeOrientationSignInvariance`, whose halotools half is written to
  **fail** if `ii_minus` ever becomes sign-invariant — at which point it could
  be enforced and the exclusion removed.

  The `orientations1` slip is reported upstream as
  [halotools_ia#3](https://github.com/duncandc/halotools_ia/issues/3). That report deliberately covers only that
  defect, which is unambiguous. The sign dependence is recorded here but not
  reported upstream: halotools' counting kernel is compiled, so we cannot tell
  from the outside whether it is a defect or an unstated input convention, and
  either way it does not change our conclusion — `ii_minus_projected` has no
  single value for `w_xx` to be compared against. For completeness, the sign
  dependence also affects `ii_minus_3d` and `gi_minus_projected`, while the
  `orientations1` slip is confined to `ii_minus_projected`.

### Box 3D ED / EE / ξ_gg vs halotools (`run_box_3d_halotools.py`)

Compares `MeasureIABox.measure_xi_3d(corr_type='all')` against
`halotools.mock_observables.ia_correlations.ed_3d` and `ee_3d` (the pair means
ED(r), EE(r)) and `halotools.mock_observables.tpcf` (ξ_gg(r), cross term only,
natural estimator with analytic randoms), on the 3D radial-alignment mock
(`measureia.mocks.radial_alignment_box_mock_3d(density_shapes=True)`: the same
positions as the projected mock, satellites' 3D major axes pointing at their
central plus isotropic noise). Shape sample = satellites, density sample =
centrals + satellites with their own 3D axes.

- **No conversion factor.** Both codes define
  ED = Σ w_i w_j (â_i·r̂_ij)² / Σ w_i w_j − 1/3 and likewise EE, so they
  are compared directly, unweighted and with per-galaxy weights on both samples.
  `num_overlap=0` states halotools' N₁·N₂ RR convention for ξ_gg (it does not
  touch the pair means). The satellites' self-pairs, at zero separation, are
  outside every bin in both codes.
- **Result** (halotools 0.9.4, 2026-12-11): ED, EE (unweighted and weighted)
  and ξ_gg agree to ≤ 6×10⁻¹⁴ absolute in all twelve bins — machine
  precision. Enforced at `rtol=1e-10` in `tests/test_validation_references.py`
  (`TestBox3DAgainstHalotools`), with guards that the weights change the result,
  that ED and EE are clearly positive on one-halo scales, and that
  ξ_ED = ED (1 + ξ_gg).
- Toy catalogues with an exactly known answer (perfectly aligned
  central-satellite pairs for ED, "twins" for EE), an isotropic null and the
  jackknife significance of the signal are in
  `tests/test_box_measure_xi_3d_validation.py`.

### Lightcone w_gg / w_g+ vs treecorr (`run_lightcone_treecorr.py`)

Compares `MeasureIALightcone.measure_xi_w` ('galaxies' estimator) against
the same estimator reconstructed from raw treecorr `NN`/`NG` counts, one
treecorr run per signed pi slab (`min_rpar`/`max_rpar`, `metric='Rperp'`,
`bin_slop=0`), on the lightcone radial-alignment mock.

- **Ellipticity convention**: measureia's lightcone e1/e2 input follows
  the standard survey shear-catalogue convention — the same components
  treecorr and lensfit/metacal-style catalogues use — and returns
  radial-positive w_g+ (the IA-literature sign, opposite to the lensing
  tangential shear: e_+ = −γ_t). The treecorr comparison therefore only
  needs the single, standard IA flip **`g1 = −e1, g2 = −e2`**, after
  which the ratio is +1. Beware when experimenting with conventions:
  getting the *chirality* (relative sign of e1 vs e2) wrong does not
  flip w_g+ — it washes the signal out to incoherent noise (the
  projection becomes cos(2(φ_axis+φ_sep)) instead of
  cos(2(φ_axis−φ_sep))), which is easy to misdiagnose as a code bug.
- **Separation definitions**: treecorr's `Rperp` (FisherRperp) and signed
  r_par differ from measureia's midpoint-LOS definitions by curvature
  terms, so a few pairs near bin edges migrate bins. The shear
  *projection* is identical: both codes project each shape in its own
  (east, north) frame along the great-circle bearing (see the shape-shape
  section below for the proof).
- **Result** (treecorr 5.1.3, 2026-07-16; measureia re-run 2026-10-09
  after the g+ own-frame fix): w_g+ agrees to ≲2×10⁻⁵ (relative) in
  all high-signal bins, and to ~10⁻⁹ in bins where no pair migrates
  (before the fix, ~6×10⁻⁷ there: the residual came from the partner-frame
  projection). w_gg is exact in most bins and within 0.4% in the
  smallest-rp bins (bin migration). The near-zero outer w_g+ bins differ
  by <0.04 in absolute terms. Enforced at rtol=5e-3, atol=0.05 in
  `tests/test_validation_references.py`.

### Box vs treecorr (planned)

treecorr has no periodic-boundary support, so measureia must be run without
analytic randoms and the estimator reconstructed from separate DD/RR/SD
runs; only one pi bin is practical.

### Plane-parallel consistency (`run_plane_parallel.py`)

The identical radial-alignment box catalogue is measured with
`MeasureIABox` (periodic, analytic randoms; halotools-anchored) and, after
exact embedding at comoving distance 12000 Mpc, with `MeasureIALightcone`
('galaxies' estimator, empirical randoms filling the embedded cube). The
mock uses a margin so no periodically wrapped pair enters the measured
separation range.

**Result** (2026-07-16), reported at three levels which fully attribute
every difference:

1. **Raw pair counts**: DD grids agree to <1%; S+D grids agree to <1%
   after dividing by the responsivity 2R. This is the actual
   plane-parallel test — geometry, binning, and the survey-convention
   e1/e2 shape projection are consistent between the two pipelines.
2. **w with matched RR**: rebuilding the lightcone estimator with the
   box's analytic RR gives w_gg within ~1% and w_g+ within ~2% (bins
   with adequate pair counts).
3. **w as measured**: differs additionally by a few % at rp ≳ 5 Mpc/h
   because analytic RR assumes a periodic box while empirical randoms
   live in a bounded window (boundary pair loss grows with separation) —
   an understood estimator-design difference, not an error.

**Convention finding**: the box estimator divides S+ terms by the
responsivity 2R; the lightcone estimator does not (its e1/e2 are treated
as calibrated shear estimates). This cross-pipeline difference was
discovered by this check. Both `measure_xi_w` and `measure_xi_multipoles`
now expose it as the `responsivity` parameter (box default `True`,
lightcone default `False`); toggling it rescales w_g+ by exactly 2R
(enforced by tests) and leaves w_gg untouched. Set `responsivity=True`
on the lightcone when feeding raw distortions rather than calibrated
shears.

### Box multipoles vs corr_pc (`run_box_multipoles_corrpc.py`)

Compares `MeasureIABox.measure_xi_multipoles` against
[corr_pc](https://github.com/sukhdeep2/corr_pc) ([Singh
2021](https://ui.adsabs.harvard.edu/abs/2021MNRAS.508.1632S/abstract)), the
C++ code used for the original multipole validation of this package.
corr_pc's periodic-box mode with `coordinates=7` measures ξ_gg(r, μ) and
ξ_g+(r, μ) on the identical log-r / linear-μ grid with the same natural
estimators and analytic RR; measureia's own associated-Legendre integration
is then applied to the corr_pc grid, so the comparison covers both the grid
and the multipole integration.

- **Responsivity**: as with halotools, measureia divides S+ terms by 2R,
  corr_pc does not: `ξ_g+^measureia × 2R = ξ_g+^corr_pc`.
- **Analytic RR normalisation**: measureia's `get_random_pairs_r_mur`
  uses (N_pos − 1) · N_shape while corr_pc uses N_pos · N_shape — a
  deterministic (N_pos − 1)/N_pos factor applied in the comparison.
- **Ellipticity chirality**: corr_pc rotates components as
  e+ = cos(2θ)e1 − sin(2θ)e2, i.e. its expected input convention is
  e1 = e·cos(2φ_axis), **e2 = −e·sin(2φ_axis)** (opposite chirality to
  the survey shear convention used by measureia's lightcone pipeline and
  treecorr). With that input its e+ is radial-positive, matching
  measureia. As with treecorr, getting the chirality wrong washes the
  signal out rather than flipping its sign.
- **Result** (2026-07-16): ξ(r, μ) grids agree to ≤5×10⁻⁶ in every bin
  and the multipoles ξ_g+,2 / ξ_gg,0 to ~10⁻⁶ (a few ×10⁻⁵ in near-zero
  bins) — limited purely by corr_pc's 6-significant-digit text output,
  i.e. machine-precision agreement. Enforced at rtol=1e-4 in
  `tests/test_validation_references.py`.

### Lightcone w_gg / w_g+ vs corr_pc (`run_lightcone_corrpc.py`)

A second, independent lightcone cross-check besides treecorr: corr_pc's
sky mode (`coordinates=0`) implements *exactly* measureia's 'galaxies'
estimator — ξ_g+ = S+D/RR − S+R/RR and the Landy–Szalay
ξ_gg = (SD − SR − DR)/RR + 1 with explicit randoms — so the same mock and
configuration as the treecorr comparison are reused and the enforced
comparison is w_g+ / w_gg.

- **Separation definitions**: corr_pc uses rp = great-circle angle ×
  pair-mean comoving distance and π = difference of radial comoving
  distances (plane-parallel), vs measureia's midpoint-LOS projections —
  the same class of curvature-term/bin-migration differences as
  treecorr's Rperp. corr_pc also looks distances up from a tabulated
  z-grid with floor (no interpolation) lookup; the table is generated
  from the same CCL cosmology at dz=2×10⁻⁶ so the ~0.01 Mpc quantisation
  is negligible.
- **Ellipticity components**: corr_pc's rotation
  e+ = cos(2θ)e1 − sin(2θ)e2 applied to the raw survey-convention e1/e2
  reproduces measureia's radial-positive e+ directly — no sign flip
  (empirically verified; a single-component flip washes w_g+ out to
  noise, both-component flip only changes the overall sign). The e2 flip
  in corr_pc's HSC example notebook belongs to that catalogue, not to
  survey-convention inputs. Note this differs from the *box* comparison
  (`run_box_multipoles_corrpc.py`), where the inputs are built from
  raw axis angles and corr_pc's chirality requires e2 = −e·sin(2φ).
- **Signed-π orientation**: corr_pc reorders each pair-count run by
  sample size, so different terms can carry mirrored signed-π
  conventions; this cancels in w (symmetric π range), which is why the
  comparison is enforced at the w level. The ξ(rp, π) grids are stored
  in the reference file for inspection only.
- **Result** (2026-07-17): w_g+ agrees to ≤0.15% in every bin (most
  ≤0.03%), w_gg to ≤0.4% (near-zero outer bins within atol). Enforced at
  rtol=5e-3, atol=0.05 in `tests/test_validation_references.py` — the
  same tolerances as the treecorr comparison.

### Lightcone multipoles vs corr_pc (`run_lightcone_multipoles_corrpc.py`)

Compares `MeasureIALightcone.measure_xi_multipoles` against corr_pc's sky
r–μ mode (`coordinates=1`) — identical 'galaxies' estimator and randoms
handling as the w comparison above, with measureia's associated-Legendre
integration applied to the corr_pc ξ(r, μ) grid. The even-in-μ Legendre
weights cancel corr_pc's internal signed-π reordering exactly, so the
multipole level is the meaningful comparison (grids stored for
inspection only).

- **Randoms density**: the (r, μ) grid dilutes the randoms over many more
  cells than the π-integrated w, so this comparison uses r ≥ 2 Mpc and a
  5× larger randoms factor than the w scripts — with the defaults the
  smallest cells have empty empirical RR (ξ undefined) on the measureia
  side.
- **Result** (2026-07-17): ξ_g+,2 agrees to ≤0.2% and ξ_gg,0 to ≤0.3% in
  all signal bins (near-zero outer bins within atol) — the same
  separation-definition-limited agreement as the w comparison. Enforced
  at rtol=5e-3, atol=0.05 in `tests/test_validation_references.py`.

**Building corr_pc without MPI**: corr_pc's Makefile asks for `mpic++`,
but its only MPI usage is `MPI::Init/Finalize` and
`MPI::COMM_WORLD.Get_size/Get_rank` via the deprecated C++ bindings. The
single-process stub header in `corrpc_mpi_stub/mpi.h` replaces the whole
dependency. The sky-mode (lightcone) run additionally needs the one-line
patch in `corrpc_patches/drs_pair_count.patch`: for shape-density
correlations corr_pc dispatches the D×R_s pair count to the
shape-rotating kernel even though neither sample has ellipticities
(randoms never read them), dereferencing an unallocated pointer — it
happens not to crash on some platforms (and the stray sums are never
used), but it segfaults reproducibly on macOS. The patch routes that
term to the plain pair counter; it changes no numbers. The covariance
legs additionally want `corrpc_patches/outp_2dbins_precision.patch`,
which re-enables the (commented-out) `setprecision` call in the 2D bin
writer so the outputs are not truncated to 6 significant digits — a
formatting-only change. On macOS with homebrew gsl + libomp:

```bash
git clone https://github.com/sukhdeep2/corr_pc && cd corr_pc
git apply /path/to/measure_IA/validation/corrpc_patches/drs_pair_count.patch
git apply /path/to/measure_IA/validation/corrpc_patches/outp_2dbins_precision.patch
make compiler=clang++ \
  CFLAGS="-c -I/path/to/measure_IA/validation/corrpc_mpi_stub \
          -I/opt/homebrew/opt/gsl/include -Xpreprocessor -fopenmp \
          -I/opt/homebrew/opt/libomp/include" \
  LDFLAGS="-L/opt/homebrew/opt/gsl/lib -lgsl -lgslcblas \
           -L/opt/homebrew/opt/libomp/lib -lomp"
CORR_PC_BIN=$PWD/corr_pc python run_box_multipoles_corrpc.py
CORR_PC_BIN=$PWD/corr_pc python run_lightcone_corrpc.py
CORR_PC_BIN=$PWD/corr_pc python run_lightcone_multipoles_corrpc.py
```

### Lightcone w_++ / w_xx vs treecorr GG (`run_lightcone_shape_shape_treecorr.py`)

**This is the leg that validates the cross-cross signal.** treecorr works with
spin-2 shear components, for which

    xi_+ = xi_tt + xi_xx        xi_- = xi_tt - xi_xx

are well defined and free of the orientation-sign ambiguity that makes
halotools' `ii_minus` unusable as a reference. The raw sums measureia
accumulates are recovered from a `GGCorrelation` as
`S_+S_+ = (xip + xim)·weight/2` and `S_xS_x = (xip - xim)·weight/2`, one
treecorr run per signed π slab (`min_rpar`/`max_rpar`, `metric='Rperp'`,
`bin_slop=0`), on the same II auto-correlation of the shape sample as the box
halotools leg.

The comparison is made at the level of those **raw pair sums**, which isolates
the projection itself — no RR, no estimator and no Π integral in between.

- **No shear sign flip is applied, and none is needed.** measureia's IA
  convention has `e_+ = -γ_t`, but a shape-shape product carries two such
  factors so the flip cancels exactly. The script checks this rather than
  assuming it, by running treecorr both ways: the two agree to
  **7×10⁻¹⁶ relative** (floating-point noise; treecorr rotates the shears
  internally, so the runs are not bitwise identical).
- **Convention difference — and there is only one.** Both codes project each
  shear in *its own* (east, north) tangent frame; treecorr's
  `ProjectHelper<Sphere>` is explicit that "the angles aren't equal" at the two
  ends of a pair. But the projection direction is NOT one of them: measureia's
  midpoint-LOS-perpendicular direction and treecorr's great-circle bearing are
  the *same* direction, exactly, in each galaxy's own tangent frame. Proof: at
  galaxy i the tangential part of the separation s = r_j n_j - r_i n_i is r_j
  times the tangential part of n_j, since n_i has no tangential component at i
  by construction -- so the radial separation drops out of the direction. And
  n_mid is proportional to r_i n_i + r_j n_j, hence lies in span(n_i, n_j), so
  its tangential part at i is along that same direction; subtracting a multiple
  of it rescales but cannot rotate, and a sign change is irrelevant to a spin-2
  quantity (phi -> phi + pi leaves cos 2phi and sin 2phi fixed). Verified
  numerically over separations of 0.3-179.4 deg and distance ratios up to 18.7:
  cos 2phi and sin 2phi agree to 3e-13.

  So the whole residual below comes from the **separation magnitude**: treecorr
  bins on `Rperp` (FisherRperp), measureia on its midpoint-LOS definition, and
  pairs near a bin edge land in different bins. Nothing in it is a projection
  disagreement. (Adopting treecorr's great-circle bearing would therefore be a
  no-op — measured, not assumed.)
- **Result** (treecorr 5.1.3, 2026-09-04):

  | rp bin | rp (Mpc) | DD pairs | dev. S₊S₊ | dev. S_×S_× |
  |---:|---:|---:|---:|---:|
  | 0–5 | 0.65 – 6.5 | 526 – 7802 | ≤ 3.5×10⁻³ | ≤ 1.3×10⁻³ |
  | 6 | 10.3 | 3014 | 3.4×10⁻³ | 7.1×10⁻³ |
  | 7 | 16.3 | 7200 | 5.3×10⁻² | 4.3×10⁻² |

  Note the residual grows with **angular separation, not sparseness**: the
  outermost bin has the *most* pairs and the worst agreement, because the
  curvature terms distinguishing the two codes' separation and projection
  definitions scale with the pair opening angle. Enforced in
  `tests/test_validation_references.py`
  (`TestLightconeShapeShapeAgainstTreecorr`) at `rtol=1e-2` for rp ≲ 10 Mpc and
  `rtol=1e-1` for the outermost bin, with a guard that the ξ_×× signal is
  non-null *and changes sign* across the bins — otherwise a sign error could
  hide.

**Validation status of the three shape-shape products:**

| product | external reference | agreement |
|---|---|---|
| `w_++` | halotools `ii_plus_projected` (box) | ratio exactly 1.0, machine precision |
| `w_++` | treecorr `GG` (lightcone) | ≤ 3.5×10⁻³ inner bins |
| `w_xx` | treecorr `GG` (lightcone) | ≤ 7.1×10⁻³ inner bins |
| `w_+x` | none — it is the parity null | pinned below 10% of `w_++` |

### Jackknife covariance vs treecorr (`run_lightcone_treecorr_cov.py`)

The identical seeded kmeans patch assignment (from measureia's
`assign_jackknife_patches`) is supplied to both codes on the lightcone
mock, so both compute the same deterministic delete-one-patch statistic
with the standard (N−1)/N formula. Because measureia's RR-normalised
w_g+ estimator is not what treecorr's compensated NG `calculateXi`
computes, treecorr's built-in covariance machinery cannot reproduce it
directly; instead the jackknife loop is explicit — each patch-deleted
sample is re-processed with treecorr and the estimator rebuilt from raw
counts, mirroring measureia's internal definition exactly.

- **Result** (treecorr 5.1.3, 2026-07-16, 9 patches): jackknife standard
  deviations agree to ≤5×10⁻⁵ for w_g+ in all high-signal bins (≤2% in
  the near-zero outer bins) and ≤0.6% for w_gg; full correlation-matrix
  elements agree to ≤0.02 absolute. Enforced at rtol=3%, atol=0.05 in
  `tests/test_validation_references.py`.

### Box jackknife covariance (`run_box_cov_bridge.py`)

Two-level validation of the box jackknife (subbox partition, delete-one
reconstruction by count subtraction, analytic RR rescaled to the retained
counts and volume). No external package is needed — the reference here is
measureia's own validated full-sample estimators.

1. **Delete-one identity (machine precision, the rigorous test)**: every
   reconstructed realisation is compared against an independent direct
   measurement in which the subbox galaxies are physically removed and the
   plain (non-jackknife) box estimator is rerun. The retained DD grids
   match exactly, S+D (including the per-realisation responsivity 2R_i)
   to ≤10⁻¹², the jackknife RR equals the direct analytic RR times exactly
   V/V_del = L³/(L³−1), and the per-realisation w vectors follow to
   ≤10⁻¹³. This locks the count-subtraction machinery: pairs are removed
   when *either* member is in the deleted subbox, identical to physically
   deleting the patch from both samples. Enforced at <10⁻¹⁰ in
   `tests/test_validation_references.py` (runs in CI, no reference file
   needed).

2. **Cross-pipeline bridge (loose by expectation)**: the identical subbox
   partition is fed as `jk_patches` to the treecorr-validated lightcone
   jackknife on the plane-parallel embedding (`responsivity=True`).
   Jackknife std ratios come out at 0.68–1.05 and correlation-matrix
   elements differ by up to ~0.7 — and this is the *expected* result, not
   a defect. Realization-level forensics (2026-07-16) attributed it fully:
   rebuilding the box-style estimator from the lightcone run's own
   retained counts reproduces the *lightcone* stds to ~0.8–1.1, so the
   jackknife machinery is consistent and the residual comes from
   (a) plane-parallel-vs-sky geometry migrating ~0.1–1% of pairs per
   realisation between bins — amplified because 8-patch delete-one
   deviations are only a few % of the mean; (b) genuinely different
   estimator definitions (box: natural DD/RR−1, S+D/RR_analytic,
   per-realisation responsivity; lightcone: LS-compensated
   (DD−RD−SR)/RR+1, (S+D−S+R)/RR_empirical, full-sample responsivity) —
   different estimators have different covariances; and (c) the
   analytic-RR-under-deletion approximation, whose count/volume amplitude
   is exact and whose missed hole-boundary bin-shape is ~2% (moving stds
   ≲15%). The committed reference file stores both covariances, the
   box-style reconstruction, and these metrics; the tests enforce the
   documented bands.

**Known approximation (by design)**: under deletion the analytic RR is
rescaled by retained counts and volume but keeps the full-box bin shape;
the ~2% hole-boundary shape effect above shrinks as the number of patches
grows (the deleted hole gets smaller). Users needing that last few percent
should use more patches or the lightcone pipeline with explicit randoms.

### Box jackknife covariance vs corr_pc (`run_box_corrpc_cov.py`)

External covariance validation of the box jackknife, for **w and
multipoles**. corr_pc does have a built-in periodic-box jackknife, but it
assigns each galaxy a *random* `jk_prob` (read_dat.cpp) so cross-region
pairs are tallied stochastically (≈exclusive deletion in expectation) —
a different jackknife definition from measureia's deterministic union
deletion, so it is *not* used. Instead the delete-one loop is explicit:
each of the L³ subboxes is physically removed from both samples and
corr_pc's full pipeline is run on every deleted catalogue, in rp–π mode
(`coordinates=6` → w; this doubles as the box-w signal validation against
corr_pc, previously halotools-only) and r–μ mode (`coordinates=7` →
multipoles, via measureia's Legendre integration as in the signal leg).

The delete-one identity (`run_box_cov_bridge.py`) states that measureia's
jackknife realisations equal direct measurements on the physically
deleted catalogues up to the exact volume factor VF = V/V_del: ξ_jk =
ξ_direct/VF (g+) and ξ_jk+1 = (ξ_direct+1)/VF (gg). The corr_pc
realisations are mapped through this affine relation (per realisation, so
covariances map exactly too) and compared realisation by realisation.

- **Conventions**: measureia runs with `responsivity=False` (corr_pc has
  no responsivity), and the r–μ-mode-only (N−1)/N analytic-RR factor is
  applied with the retained N per realisation. The rp–π mode has no such
  factor: full-sample w agrees to ~10⁻⁶ with no adjustment at all.
- **Result** (2026-07-17, 8 subboxes, full-precision corr_pc output):
  delete-one realisations match to ≤5×10⁻⁵ (all four channels), jackknife
  stds to ≤5×10⁻⁷ and correlation matrices to ≤10⁻⁷ after the exact
  affine mapping. Enforced in `tests/test_validation_references.py`
  (`TestBoxJackknifeAgainstCorrPC`).
- **Found by this comparison**: the box jackknife backends computed the
  per-realisation responsivity R_jk unconditionally, so
  `responsivity=False` was ignored inside the jk realisations (they came
  out exactly 2R too small while the full-sample vector was correct).
  Fixed in `measure_w_box_jk.py` / `measure_m_box_jk.py` (all six
  brute/tree/multiproc sites) and locked by
  `TestResponsivityOption::test_box_jackknife_realisations_honour_flag`.

### Lightcone jackknife covariance vs corr_pc (`run_lightcone_corrpc_cov.py`)

Fully independent end-to-end jackknife validation: unlike the treecorr
leg (where the estimator had to be rebuilt externally in an explicit
loop), corr_pc's sky-mode built-in jackknife (`do_jk=1`) implements the
whole chain itself — per-galaxy jk-region files for all four samples,
pair tallies into both members' regions (once if shared), subtraction
from the full-sample counts (union deletion, the same semantics as
measureia), its own compensated estimator per delete-one sample, and the
(N−1)/N delete-one formula. The identical seeded kmeans patches as the
treecorr covariance leg are used, so all three codes' covariances are
mutually comparable.

Two genuine convention differences were found and are held fixed in the
enforced comparison:

- **Normalisation**: corr_pc normalises every delete-one sample by the
  *full-sample* weight products (`final_calc` uses the global S/D/R
  weights), measureia by the *retained* sample sizes.
- **Empty-cell policy**: corr_pc zeroes a ξ_g+ (rp, π) cell whenever its
  SD, SR or RR term has zero raw pairs (`final_calc_bins`), measureia
  only needs RR > 0. In sparse cells of delete-one realisations this
  moves single bins substantially.

- **Result** (2026-07-17, 9 patches): retained pair counts match corr_pc's
  exactly (±1–2 boundary pairs; DD/RD/SR identically zero difference,
  π-summed) — the union-deletion count subtraction is locked externally.
  With corr_pc's convention rebuilt from measureia's own retained counts,
  delete-one w realisations agree to ≤3×10⁻⁴ (g+) / ≤1.4×10⁻³ (gg) and
  jackknife stds to ≤10⁻³ in every bin. Each code's own convention
  differs by the documented normalisation/empty-cell effects (std ratios
  0.68–1.31, banded at 0.5–1.5 in the tests).

### Lightcone multipole jackknife covariance vs corr_pc (`run_lightcone_multipoles_corrpc_cov.py`)

The multipole-level version of the previous leg (`coordinates=1`, sky
r–μ mode, same mock/config as the multipole signal leg: r ≥ 2 Mpc, 25×
randoms; measureia's even-in-μ Legendre weights cancel corr_pc's internal
signed-μ mirroring). Tolerances are wider than the w leg because the two
codes' r and μ definitions differ at the curvature level, migrating
~10⁻³ of pairs across (r, μ) cell edges — the w-level rp binning is
identical between the codes, the r–μ binning is not.

- **Result** (2026-07-17, 9 patches): matched-convention delete-one
  multipole realisations agree to ≤0.6%, jackknife stds to ≤3.5% (worst
  bin); pair counts to ≤2×10⁻³. Own-convention std ratios are banded at
  0.3–2.0 (the empty-cell policy bites harder on the sparser r–μ grid).

## Projected 3PCF: analytic random terms (`run_3pcf_randoms.py`)

`measure_3pcf` uses no random catalogue. Every random term of Γ_n (`gg+`) and
ζ_n (`ggg`) is analytic: the random-*leg* terms are closed-form volumes times
data counts, and the random-*vertex* term RDD of the connected ggg is a pair
sum against a tabulated annulus-overlap kernel. This section tests every one of
them against explicit random catalogues at realistic densities and box sizes
(plans/3PCF_PLAN.md §7a). No external package is needed.

- **Independent engine** (`threept_randoms_lib.explicit_multipoles`): a
  separate multipole accumulator that takes explicit vertex and leg catalogues
  and shares no code with `triplet_kernel.py`. It matches the package kernel to
  10⁻¹⁵ on data-only catalogues.
- **Catalogues.** The radial-alignment mock (`radial_alignment_box_mock`,
  clustered satellites around centrals) at L = 205 cMpc/h and n̄ = 10⁻³,
  3×10⁻³ and 10⁻² (cMpc/h)⁻³, and at L = 450 cMpc/h and n̄ = 3×10⁻³.
  - The shape sample is the same as the position sample, a subset of it, or
    disjoint from it.
  - Weights are uniform or random.
  - Binning: 10 log bins from 0.1 to 20 cMpc/h (`B10`), 4 log bins up to
    L/4 (`BL4`), or 5 bins from 0.01 to 1 cMpc/h (`Bsmall`).
  - Π_max is 20 or 60; n_max is 20 or 100.
- **Scores.** For each entry (real and imaginary parts separately) the residual
  explicit − analytic is divided by its scatter between independent random
  catalogues. With n catalogues that z follows t(n − 1), and the summary quotes
  the same statistics for t draws as a control.
  - The entries of one catalogue share its randoms, so they are correlated. The
    goodness-of-fit p-value therefore comes from a **sign-flip permutation
    test**: whole catalogues flip sign, which keeps the correlation.
  - With few catalogues p can take only a few values: with n catalogues the
    smallest non-zero p is 1/(2^(n−1) − 1).
  - Two further checks: the **amplitude bias**, the residual projected on the
    expected term, with its error from the catalogue scatter; and the shrinking
    of the residual as 1/√N_R.
- **Outputs**: `validation/3pcf_randoms/<stage>.json` (summaries) and `.npz`
  (arrays: the explicit catalogues of the rdd stage, the null realisations, the
  estimator residuals, the jackknife realisations). Run
  `python validation/run_3pcf_randoms.py <stage>`, or add `--quick` for a
  minutes-long check of the script.

### Random-leg terms (stage `legs`)

SRD, SDR and SRR (gg+) and DRD, DDR, DRR, RDR, RRD and RRR (ggg) are tested from
a random subsample of vertices with explicit random legs. Each is compared with
its analytic expectation given those vertices.

There are five configurations: n̄ = 10⁻³ to 10⁻², L = 205 and 450, Π_max 20 and
60, n_max 20 and 100, uniform and random weights, and shape samples that are
the same, a subset or disjoint. Each runs at two or three of 1×, 4× and 16×
randoms, with 6 catalogues. Entries are scored only if each leg bin holds at
least 30 expected random legs.

- **Result** (2026-12-15): every term is consistent with the random noise.
  - The fraction of |z| > 3 is 0.023–0.041, against 0.030 expected.
  - Sign-flip p values spread over 0–1, with no more small ones than chance
    gives across 99 (term, configuration, size) tests. Pairs such as SRD and
    SDR are mirror images, so about 70 of them are independent.
  - Amplitude biases are within 2.8σ of zero (largest: SRD at n̄ = 10⁻³,
    −4×10⁻³ ± 1.5×10⁻³ of the term).
  - The residuals shrink about 2× for each 4× in randoms.

### Random-vertex term RDD (stages `rdd`, `rddgrid`, `kernel`)

RDD_n = n̄ Σ_s H(s) K_n(s): H is the data pair histogram in projected separation
s on a fixed s grid (linear cloud-in-cell weights, line-of-sight overlap
2Π − |Δz|). K_n^{ab}(s) is the annulus-overlap kernel, from Gauss–Legendre
quadrature in polar coordinates.

- **The s grid** holds every kink of the kernel, s = |x ± y| for bin edges x and
  y. Each interval between kinks has 16 steps, and a 2% log grid is added on
  top. A plain log grid misses a narrow bin next to a wide one, by up to 3×10⁻³
  of RDD.
- **Quadrature nodes** scale with n_max: (24 + n_max/4) × (64 + 2 n_max).
  Doubling them changes ζ by ≤ 10⁻⁶. The exception is the small-scale
  binning at n_max 100, where ζ changes by up to 3×10⁻⁵, which is still
  ≤ 6×10⁻⁴ of the Poisson error (stage `kernel`).
- **Normalisation of the table.** Linear interpolation between grid nodes still
  misses about 10⁻⁴ of RDD near the kinks. RDD enters ζ at order one, so that is
  a bias of about 10⁻⁴ in ζ. The `ggg` null test caught it: a constant −8×10⁻⁵ in
  the largest bins at both densities, up to 4.4σ of one realisation.
  - Almost all of that error is in the *unclustered* part of the pair
    distribution. For that part the table's integrals are known exactly:
    ∫K₀ d²s = A_a A_b and ∫K_{n>0} d²s = 0.
  - `measure_3pcf` therefore rescales the table so that these hold exactly in
    the histogram's own weights (`rdd_histogram_weights`). The rescaling is a
    one-off pass over the cached table and costs nothing measurable.
  - Against an 8× finer grid, the largest error per entry in units of one
    realisation's σ (Cox null, n̄ = 10⁻²) falls from 4.4 to 0.004. A 2× finer
    grid without the rescaling would leave 0.74, a 4× finer one 0.21.
  - **Stage `kernel`** covers all three binnings at n_max 20 and 100, on
    clustered data with n̄ = 10⁻² (2026-12-16):
    - After rescaling, the identities hold to ≤ 1.2×10⁻¹⁵; before it they were
      off by up to 1.8×10⁻⁴.
    - Against a 4× finer grid, the largest change in ζ per entry is
      ≤ 0.46 of its Poisson error 1/√Q (BL4 at n_max 100; ≤ 0.19 otherwise).
      Without the rescaling it is up to 45 (BL4) and 8.2 (B10).
    - 1/√Q is a lower bound on the real error, so in units of a
      realisation's σ these numbers are smaller still.
- **Result against explicit random vertices** (10×, 40× and 160× N_D; five
  configurations including n_max 100, L = 450 with Π_max 60, and random weights;
  2026-12-16, normalised table):
  - **Amplitude bias:** between −1×10⁻⁴ and +8×10⁻⁴ of RDD in all 13 tests, at
    most 2.5σ (+0.8 ± 0.3×10⁻⁴, BL4 at 160×).
  - **Entry z-scores** match the t control: the fraction of |z| > 3 is 0.050–0.069
    against 0.058 (0.090–0.107 against 0.095 with 3 catalogues), and sign-flip p is
    0.33–1.0. The one exception is n̄ = 10⁻³ at n_max 100 with 160× (p < 1/7): a
    sparse configuration with low-count entries, with rms z 1.67 against a control
    of 1.68.
  - **Mean residual** (stage `rddgrid`): with the normalised table it equals the
    residual against a 4× finer grid to within 3% in every configuration (for
    example 9.5 vs 9.8×10⁻⁶ of RDD). So what is left is noise, not grid error.
    With the raw table it was up to 3× larger.
  - With the raw (unnormalised) table, the largest random catalogues already
    resolved the interpolation error. Their mean residual correlates at 0.96
    with the change the 4× finer grid makes. Measured against the finer grid
    it falls to the noise (2.9×10⁻⁵ → 1.0×10⁻⁵ of RDD, B10 at n̄ = 10⁻²).

### Full estimator (stage `estimator`)

Γ_n and ζ_n from `measure_3pcf`'s analytic terms are compared with the
explicit-random estimator S D̃ D̃ / RRR and D̃ D̃ D̃ / RRR, where D̃ = D − R. The
randoms carry weight −W_D/N_R, and the legs (and ggg vertices) are drawn from
D ∪ R. Configurations: n̄ = 3×10⁻³ with a subset shape sample, 10⁻² with the
same sample, and 10⁻³ with a disjoint sample. Each uses 6 random catalogues of
10× (40× at 10⁻³).

- **Result** (2026-12-16):
  - gg+: sign-flip p 0.65–0.87; the fraction of |z| > 3 is 0.028–0.035
    against 0.030; amplitude bias ≤ 0.5σ.
  - ggg: sign-flip p 0.45 and 0.87; the fraction of |z| > 3 is 0.028 against
    0.030; amplitude bias 0.0 ± 0.25% and −0.03 ± 0.23%.

### Null tests (stage `nulls`)

There are 40 realisations per configuration, measured through `measure_3pcf`
at L = 205, n̄ = 3×10⁻³ and 10⁻². The comparison is against a t(39) control, and
the p-value comes from sign flips sampled over realisations.

- **gg+**: Poisson positions, with shapes linearly aligned with their
  neighbours. That gives a two-point signal but no connected three-point one.
  The connected Γ_n is consistent with zero at both densities:
  - rms z is 1.03 and 1.01, against 1.03 for the control;
  - the largest |z| is 4.0 and 5.1, against a 99th-percentile control of 4.6;
  - sign-flip p is 0.84 and 0.35.

  The raw SDD / RRR, without the random terms, is clearly non-zero (rms z 2.0
  and 6.4), so the test has power.
- **ggg**: Poisson samples of a Gaussian intensity field, which has no
  connected three-point function. The connected ζ_n is consistent with zero at
  both densities:
  - rms z is 1.02 and 1.015, against 1.03 for the control;
  - the largest |z| is 4.1 and 3.7, against a 99th-percentile control of 4.6;
  - sign-flip p is 0.38 and 0.98.

  Before the table normalisation the n̄ = 10⁻² case failed (rms z 1.53, largest
  |z| 27.6), which led to the normalisation. The raw DDD / RRR is
  strongly non-zero (rms z ~ 10²).

### Jackknife without an edge correction (stage `jackknife`)

Per realisation k, the package's union-deletion jackknife is compared with the
explicit-random estimator of the same realisation. The analytic terms use
V(1 − 1/N) and the retained weights, with no edge correction. On the explicit
side, the randoms are deleted with sub-box k, and each realisation's random
weight is set by its retained data weight (the λ-polynomial in the script).
RRR_k comes from an independent random catalogue.

There are two explicit random catalogues (10× N_D). Their difference sets the
noise floor. The mock is at n̄ = 3×10⁻³, B10, n_max 4, and N_jk is 8, 27 or 64.

- **Result** (2026-12-16, with the normalised RDD table):
  - **The jackknife std is unbiased on average:** the analytic std over the
    explicit one has a median of 0.97–0.99 (gg+) and 0.96–0.98 (ggg) across
    N_jk 8–64.
  - **Per entry it scatters beyond the noise floor:** at N_jk 64 the 5–95%
    range is 0.88–1.22 for gg+ (floor 0.94–1.06) and 0.82–1.19 for ggg (floor
    0.92–1.07). This is the hole
    boundary that the analytic terms do not model, as for the 2-point box
    jackknife without its edge correction.
  - **The mean of the realisations is biased.** In ggg at n = 0 in the largest
    bins the bias is 32, 9.5 and 4.2 jackknife-σ at N_jk 8, 27 and 64. In gg+
    it is at most 3.1, 1.4 and 1.2. The median entry is 0.1–0.2σ, and 1–6%
    (ggg) or 0.2–3% (gg+) of entries are above 1σ.
  - So the full-sample measurement is the estimate. `_jackknife_` and
    `_jackknife_cov_` give its error, and `_mean_` should not be used as an
    estimate.

### Limits of validity (stage `limits`)

- **r_max = Π_max = L/4** (the largest the ggg allows; `measure_3pcf` refuses
  beyond it). L = 100, n̄ = 3×10⁻³, r_max = Π_max = 25, against 40× explicit random
  vertices: consistent. rms z is 1.76 against a control of 1.70, the fraction of
  |z| > 3 is 0.060 against 0.058, and sign-flip p is 1.0.
- **Very small bins** (0.01–1 cMpc/h at n̄ = 10⁻²): the expected random-vertex
  triplet weight per entry is ~0.1. The explicit counts are then a handful of
  triplets, so the z-scores are not Gaussian (11% of |z| > 3). The statistic carries no information there either.

### Timing (stage `timing`)

Single core, N = 86 148 (L = 205, n̄ = 10⁻²), B10. The kernel table is cached
per binning and n_max and is built in parallel when `num_nodes > 1`.

| Π_max, n_max | triplet pass | RDD pair histogram | kernel table | explicit 40× random vertices (estimate) |
|---|---|---|---|---|
| 20, 20 | 19 s | 38 s | 27 s | 2 150 s |
| 20, 100 | 53 s | 38 s | 403 s | 11 060 s |
| 50, 20 | 74 s | 243 s | 27 s | 6 420 s |

The analytic RDD costs about one to three triplet passes, against about 100
for explicit random vertices. At large Π_max the pair histogram dominates,
because its neighbour search covers a cube rather than the cylinder it needs.

## Projected 3PCF: external codes and known answers (M4)

Three independent checks of `measure_3pcf`: two external codes, TreeCorr and
Orpheus, and toy catalogues whose answer is known in advance
(plans/3PCF_M4_DESIGN.md). Results are in `validation/3pcf_treecorr/`,
`validation/3pcf_orpheus/` and `validation/3pcf_toys/`. Every script takes
`<stage> [--quick] [--threads N]`.

### Raw multipoles vs TreeCorr (`run_3pcf_treecorr.py`, stage `raw`)

TreeCorr (5.1.4) has no periodic box with a line-of-sight window, so the
comparison is set up as follows:

- **On the sky.** The box is placed at distance 10⁹ on the sky. Box (x, y, z)
  maps to sky (D + z, −x, y), so box x points west, and g₁ + i g₂ = ε holds with
  no sign change.
- **Images.** The leg catalogue is padded with the periodic images within
  r_max (in x, y) and Π_max (in z).
- **Per-leg Π cut.** `metric='Rperp'` with `min_rpar = −Π`, `max_rpar = +Π`
  applies the cut to the two vertex–leg pairs only, which is exactly
  measureia's cut.
- **Statistics.** GNN gives gg+ and NNN gives ggg, both with `LogMultipole`,
  `bin_slop = 0` and `angle_slop = 0`. The vertex catalogue comes first.
- **Edge ties.** Placing the box on the sky moves separations by about 10⁻⁶.
  So a pair within 10⁻⁵ of a bin edge, or of the Π cut, can fall on different
  sides in the two codes. The galaxies in such pairs are dropped from both
  samples first: 0.1–0.3% of them. Without this, one mode differed by 10⁻³.
- **TreeCorr version.** Use TreeCorr ≥ 5.1.4. In 5.1.3 `Periodic` with
  `LogMultipole` was wrong for n ≠ 0 on wrapped pairs (up to 70×); 5.1.4 fixes
  it. The comparison here does not use `Periodic`.

All runs use L = 205 cMpc/h, the B10 binning (10 log bins, 0.1–20 cMpc/h),
TreeCorr's sign (each triplet carries ε e^{−2iζ} = e₊ − i e×) and every mode
n = −n_max..n_max. "Overall" is the largest difference over all modes, relative
to the largest |value| of any mode; "per mode" scales each mode by its own
largest |value|.

| n̄ | Π_max | n_max | shapes, weights | gg+: overall / per mode | ggg: overall / per mode |
|---|---|---|---|---|---|
| 3×10⁻³ | 20 | 20 | subset, uniform | 5×10⁻⁸ / 2.5×10⁻⁶ | 8×10⁻¹⁰ / 2.5×10⁻⁸ |
| 3×10⁻³ | 60 | 20 | disjoint, random | 2×10⁻⁷ / 4.8×10⁻⁶ | (ggg needs Π ≤ L/4) |
| 10⁻² | 20 | 20 | same, random | 3×10⁻⁸ / 3.2×10⁻⁶ | 6×10⁻¹⁰ / 2.0×10⁻⁸ |
| 3×10⁻³ | 20 | 100 | subset, random | 9×10⁻⁸ / 2.1×10⁻⁵ | 1×10⁻⁹ / 3.5×10⁻⁵ |

At n_max 100 the per-mode figure grows because the highest modes are small, so
rounding is relatively larger; the overall agreement does not change. The
remaining differences come from placing the box on the sky, not from either
code.

**Reference test.** Stage `reference` writes
`reference_outputs/box_3pcf_treecorr.hdf5`: L = 100, n̄ = 3×10⁻³, 8 log bins
from 0.5 to 20, n_max 8, random weights. `TestBox3PCFAgainstTreecorr` in
`tests/test_validation_references.py` checks every mode against it to 10⁻⁵ of
that mode's scale, without TreeCorr installed. The measured agreement is
5×10⁻⁸ for gg+ and 4×10⁻⁹ for ggg.

### Explicit-random RDD with TreeCorr (stage `rdd`)

This is an independent check of the analytic random-vertex term RDD. TreeCorr's
NNN is run with explicit random vertices, weighted W_D/N_R, and the padded data
as legs, at n̄ = 10⁻², B10, n_max 20, with 10× and 40× random catalogues (4 of
each). It is scored as in M3b.

| randoms | amplitude bias | rms z (control) | max \|z\| (control median) | fraction \|z\| > 3 (expected) | sign-flip p |
|---|---|---|---|---|---|
| 10× | 0.00 ± 0.03% | 1.71 (1.69) | 19 (24) | 0.055 (0.058) | < 1/7 |
| 40× | −0.01 ± 0.01% | 1.57 (1.69) | 11 (24) | 0.050 (0.058) | 0.43 |

These are consistent with noise. With 4 catalogues only 7 sign patterns exist,
so p < 1/7 at 10× means only p < 0.14.

### θ output

TreeCorr's `toSAS()` is not compared, because it computes a different quantity
from `num_bins_theta`:

| | `num_bins_theta` | `toSAS()` |
|---|---|---|
| value in a bin | the truncated series averaged over the bin | the series read at the bin centre |
| angle range | [0, 2π) | [0, π] only |
| normalisation | divided by RRR₀ | divided by the data's own triplet weight per bin |
| shear projection | ×-projection | TreeCorr's natural projection |

Reading the series at the bin centre smooths over about 2π/(2n_max + 1),
whatever the bin width, with negative side lobes. So once n_max is above the
number of bins, the centre value is noisier than the bin and is not a bin
count:

- ggg, 16 bins over 2π: the median error on 1 + ζ is 1.1σ (n_max 20) and 2.9σ
  (n_max 100) of the bin's Poisson error.
- The two agree only near 2·n_max bins over 2π, which is TreeCorr's default
  (n_max bins on [0, π]).

The θ output is instead tested against the exact θ-binned triplet sums of the
brute-force reference (`test_theta_bins_converge_to_binned_triplets`). This is
user decision M4-6.

### Timing (stage `timing`)

Idle 12-core laptop, L = 205, B10 (0.1–20 cMpc/h), random weights, 2026-12-16.
The raw-count columns are one core on both sides; the TreeCorr 5.1.4 macOS
wheel has no OpenMP. TreeCorr counts the padded legs, 1.7–2.1 N.

| n̄, Π_max, n_max | N | raw gg+: ours / TreeCorr | raw ggg: ours / TreeCorr | full `measure_3pcf`, both statistics, 10 cores |
|---|---|---|---|---|
| 3×10⁻³, 20, 20 | 25 848 | 1.9 s / 0.73 s | 1.9 s / 0.52 s | 12.4 s (includes the table build and JIT) |
| 10⁻², 20, 20 | 86 148 | 19.4 s / 5.5 s | 19.0 s / 4.6 s | 7.6 s (table cached) |
| 3×10⁻³, 20, 100 | 25 848 | 5.0 s / 2.4 s | 4.9 s / 1.5 s | 160 s (mostly the n_max 100 table) |
| 3×10⁻³, 50, 20 | 25 848 | 7.3 s / 1.3 s | 7.2 s / 1.0 s | 13.8 s (table cached) |

- **Raw counting:** TreeCorr is 2–7× faster per core, even with 1.7–2.1×
  as many legs. Our kernel parallelises over vertices, so on 10 cores it
  overtakes single-threaded TreeCorr. TreeCorr with OpenMP (Linux wheels)
  was not tested.
- **The full measurement** includes the analytic random terms. TreeCorr has
  nothing comparable without explicit random catalogues: about 10–100× N_D
  randoms, so 10–100× the counting.
- **The RDD kernel table** costs about 10 s at n_max 20 and about 160 s at
  n_max 100 on 10 cores. It is cached in memory per binning and n_max, so a
  jackknife or a second call reuses it. A new session rebuilds it.

**Full estimator, one core** (stage `fullcost`; L = 205, B10, Π_max 20,
n_max 20, 2026-12-18).

TreeCorr is run as one would run it on a box without its periodic mode,
following V26 (which does not state its random fraction):
- **gg+:** S D̃D̃ in one pass, with legs from D ∪ R and the randoms weighted
  −W_D/N_R.
- **ggg:** D̃D̃D̃, with both vertices and legs from D ∪ R.
- **RRR:** the normalisation, from random vertices and random legs.

Ours is `measure_3pcf('both')` with the kernel table cached. Building the
table adds 27 s once per session.

| n̄ | N | ours, both | TreeCorr, f = 3: S D̃D̃ / D̃D̃D̃ / RRR | TreeCorr, f = 10: S D̃D̃ / D̃D̃D̃ / RRR |
|---|---|---|---|---|
| 3×10⁻³ | 25 848 | 4.6 s | 2.3 / 7.9 / 3.7 s | 5.2 / 48 / 34 s |
| 10⁻² | 86 148 | 48.5 s | 21 / 75 / 35 s | 50 / 479 / 347 s |

- The TreeCorr times use `bin_slop = 0`. At TreeCorr's default
  (`bin_slop ≈ 0.19`) they are 15–30% shorter.
- At fixed density, both codes scale with volume. At n̄ = 3×10⁻³ and
  10⁻² the f = 10 TreeCorr estimator for both statistics costs 18–19× ours
  (14–16× at the default `bin_slop`).
- Nearly all of that difference is in the terms with random *vertices*:
  D̃D̃D̃ and RRR. The gg+ pass alone (S D̃D̃) costs about 2.6× TreeCorr's raw
  SDD at f = 10, because its vertices are still only the shapes.
- Our random terms are exact expectations. TreeCorr's explicit ones add noise
  that falls only as the randoms grow (§ M3b).
- **Extrapolated to L = 400 cMpc/h** by volume (× 7.4), one core:

  | n̄ | N | ours, both | TreeCorr f = 10, gg+ (S D̃D̃ + RRR) | TreeCorr f = 10, both |
  |---|---|---|---|---|
  | 3×10⁻³ | 1.9×10⁵ | ~1 min | ~5 min | ~11 min |
  | 10⁻² | 6.4×10⁵ | ~6.5 min | ~50 min | ~1.8 h |

  - "Ours" includes the 27 s table build.
  - TreeCorr is 15–25% faster at its default `bin_slop`.
  - Without periodic mode, TreeCorr's vertices near a face have fewer
    neighbours. That fraction is smaller in a larger box, so TreeCorr's
    extrapolation may be about 5–10% low.
### Orpheus (`run_3pcf_orpheus.py`)

Orpheus (`orpheus-npcf` 0.7.1, Porth et al.; GPLv3, so it is not a dependency)
is installed in the validation environment only.

- **gg+, `3dbox` mode** (stage `gplus`). Orpheus's window is per leg,
  |Δz| < Π, around the shape vertex, the same as ours. It does not wrap, so the
  leg and random catalogues are padded with images.
  - **Raw SDD:** it equals ours × (−1) for n = 0..n_max. The −1 is Orpheus's
    tangential basis. The match is to 10⁻¹⁵ in both runs:
    - n̄ = 3×10⁻³, subset shapes, uniform weights, 23k shapes;
    - disjoint shapes, random weights.
  - **Random terms:** Orpheus's explicit SRD, SDR and SRR, from 6 random
    catalogues at 10×, against measureia's analytic terms, with both sides
    using measureia's analytic RRR₀.
    - Orpheus's own RRR cannot be used here. It takes its vertices from the
      random catalogue, so the padded images would count as vertices with
      cut-off neighbourhoods; it comes out 1.55× too large.
    - Every term and the full Γ are consistent with the control: rms z
      1.25–1.33 against 1.28, fraction above 3 about 0.03 as expected, p
      0.10–0.90.
    - Amplitude bias −0.32 ± 0.20% (subset) and −0.65 ± 0.29% (disjoint).
      With 20 catalogues the disjoint setup gives −0.30 ± 0.17% and rms z 1.06
      against 1.06. Any coherent bias is therefore below about 0.6% of Γ (2σ),
      far below the 10× random catalogues' own noise.
- **ggg** (stage `ggg`). Orpheus's NNN has no `3dbox` mode and is an
  auto-correlation, so images would also act as vertices. The galaxies are kept
  in x, y < L − 2 r_max (no pair wraps) and z < 15 < Π (no leg is cut, no
  pair wraps in z), and Orpheus's exact mode is used (`tree_resos=[0]`).
  - DDD agrees to 10⁻¹⁶ overall and 2×10⁻¹⁵ per mode: n̄ = 10⁻², 4024
    galaxies, n_max 20.
  - n = 0..n_max map directly, with no conjugation.

### Planted triangles: a known answer (`run_3pcf_toys.py`, stage `planted`)

**The catalogue.** A uniform background (n̄ = 3×10⁻³, L = 205, 26k galaxies
with random shapes) plus 2000 planted triangles. Each triangle has:

- a vertex v;
- legs at the centres of bins 5 and 6 of B10, with opening angle 2.2 rad;
- the vertex's major axis at δ = 0.3 rad from the bisector of its legs,
  distortion 0.4;
- a random rotation, and |Δz| < Π/2.

**The expected answer.** Everything outside a triangle is uncorrelated with
it, so in expectation:

- ζ_n = Z_n/Q, where Z_n sums the triplets inside each triangle, every vertex;
- Γ_n = N_t e₀ e^{2iδ} e^{∓inθ₀} / (2R RRR₀) at (r₁, r₂) and (r₂, r₁).

These are computed from the geometry and the stated convention alone, with no
package or test-reference code. So the test checks end to end:

- the sign of θ;
- e₊ − i e× (radial positive);
- 2R, Q and RRR₀;
- the connected subtraction (DDR, DRD, RDD);
- the random legs (SRD, SDR).

**Results.** 40 independent realisations per weighting. A is the fitted complex
amplitude, which should be 1; the residual is measured − expected over all
entries.

| weights | ggg A | gg+ A | residuals (ggg / gg+): rms z (control 1.03), sign-flip p |
|---|---|---|---|
| uniform | 0.998 ± 0.007 | 1.005 − 0.002i ± 0.004 | 1.03 / 1.04, p 0.94 / 0.66 |
| random | 0.987 ± 0.008 | 1.003 − 0.005i ± 0.004 | 1.00 / 1.03, p 0.12 / 0.78 |

Wrong conventions are rejected clearly:

| convention | fitted A |
|---|---|
| θ reversed or conjugated | 0.00–0.04 |
| sign flipped | −1.0 |
| 2R left out | 0.54 |
| e₊ + i e× instead of e₊ − i e× | 0.37 + 0.94i |

Smaller runs during development showed 3% (gg+) and 2% (ggg) excesses at about
3σ; more realisations showed both were noise. The amplitude does not change
with the number of triangles (500, 2000 or 8000).

A fast version is `test_planted_triangles_known_answer` in
`tests/test_box_measure_3pcf.py` (L = 60, 1000 triangles, 1 s). Its tolerances
come from 40 seeds: |A − 1| < 0.25 (ggg) and < 0.2 (gg+), with the wrong
conventions at least 0.54 and 0.38 away.

### Radial-alignment example (stage `radial`)

This is a qualitative example, not a test. It measures Γ_n of the
radial-alignment mock (n̄ = 3×10⁻³, L = 205, subset shapes), with 27 jackknife
sub-boxes for the errors. Satellites point at their central, and the other
satellites sit around the same central, so the bisector of a satellite's two
legs usually lies near the radial direction. Re Γ₀ should therefore be
positive (radial positive) at satellite scales.

On the diagonal r₁ = r₂ it is positive at 2.4, 11.5, 22.5, 22.7 and 7.8σ
from 0.3 to 4 cMpc/h, and consistent with zero beyond. The imaginary
(parity-odd) part is consistent with zero everywhere: rms z 0.88, and no entry
has |z| > 3.
