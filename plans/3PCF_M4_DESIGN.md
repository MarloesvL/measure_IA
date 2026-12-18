# 3PCF M4: validation against external codes and toy catalogues (design note)

Status: **2026-12-16; decisions M4-1 to M4-5 taken (§7).** Plan: `plans/3PCF_PLAN.md` §5 (M4)
and §7. Branch `feature/threept`.

## 1. What M4 adds

Earlier milestones already established three things:

- **M1–M2:** the multipoles equal brute-force triplets to 1e-13, including weights, the per-leg Π
  window, wrapping and self-terms.
- **M0:** TreeCorr's GNN multipoles equal ours to 1e-8, in 2D on a slab without wrapping.
- **M3b:** every analytic random term agrees with explicit randoms, from an independent engine, at
  realistic densities, and the nulls pass.

M4 adds what those leave out:

1. **An external code on the full 3D problem at realistic size:** the periodic box, the per-leg Π
   window, n_max up to 100, weights, and shape samples that are the same, a subset or disjoint.
2. **Known answers for the full estimator:** the normalisation (RRR₀, Q), the connected
   subtraction, the sign and the n-structure, on catalogues whose Γ_n and ζ_n are known in advance.
   The nulls only test zero.
3. **The θ output** (`num_bins_theta`) against an independent multipole-to-angle conversion.
4. **Timing** against TreeCorr on the same catalogue and core count.

## 2. Probes done for this note (2026-12-16)

Scripts are in the session scratchpad, and are to be moved into the M4 validation script.

- **TreeCorr's 3-point line-of-sight cut is measureia's.** With `metric='Rperp'` and
  `min_rpar=-Π, max_rpar=Π`, TreeCorr 5.1.3 cuts only the two vertex–leg pairs and leaves the third
  side free, exactly as `measure_3pcf` does. NNN `LogMultipole` n = 0 weights equal brute-force
  counts under that rule exactly. Cutting all three sides, or none, disagrees. This holds for 3D
  Cartesian input and for (ra, dec, r) input with the box 10⁹ cMpc/h from the origin. At 10⁴ the
  curvature shows (~1%).

  §7 of the plan assumed TreeCorr had no Π cut and planned a thin slab. That is no longer needed.
- **gg+ on the sky.** Place the box at distance D = 10⁹ along the sky x axis, mapping box
  (x, y, z) → sky (D + z, −x, y). The box z is then the line of sight, box x points west (−ra) and
  box y north. With g₁ + i g₂ = ε, TreeCorr's raw GNN multipoles equal measureia's brute-force ggI
  to **1.4e-8** (TreeCorr's accumulation precision, as in M0):
  - with the per-leg Π cut and weights on both samples;
  - with no sign change, conjugation or n → −n.

  Without the mirror in x, TreeCorr's frame gives ε* instead.
- **Bin edges:** TreeCorr's `LogMultipole` bins are log-spaced between `min_sep` and `max_sep`. That
  matches `binning='log'` with the same limits; a linear binning cannot be compared.
- **TreeCorr's periodic metric** (`metric='Periodic'`) returned ~1e19 for `LogMultipole` in M0. A
  minimal reproducer (2026-12-16; since deleted) showed:
  - in 5.1.3 the n = 0 weights are exact, but every n ≠ 0 multipole is wrong for wrapped pairs
    (NNN and GNN);
  - **5.1.4 fixes it** (agreement to 1e-12), and the environment now uses 5.1.4 (`uv.lock`).

  The 3D comparison pads with images regardless, because the Π cut needs `metric='Rperp'`, which
  takes no period.

## 3. TreeCorr comparison (`validation/run_3pcf_treecorr.py`)

### 3.1 Geometry

- **Vertex catalogue:** the original box. **Leg catalogue:** the box plus periodic images, shifted
  by ±L in x and y for galaxies within r_max of a face, and by ±L in z within Π_max of a face (plus
  the corners and edges).
  - With r_max < L/2 and Π_max < L/2, at most one image of a galaxy lies within the window of a
    vertex. That is the nearest-image wrap `measure_3pcf` uses.
  - A galaxy and its own image can never both be legs of one vertex, so the j = k exclusion
    carries over.
  - The padding grows the leg catalogue by about (1 + 2 r_max/L)²(1 + 2Π/L), about 1.7× for
    L = 205, r_max = Π = 20.
- **Processing:** `GNNCorrelation.process(shapes, padded positions)` for gg+, and
  `NNNCorrelation.process(positions, padded positions)` for ggg. The first catalogue is the vertex.
  The NNN cross semantics (cat1 one corner, cat2 the other two) are to be checked on a small case
  first, as was done for GNN.
- **Compared:** the raw sums before any normalisation.
  - gg+: SDD_n (our ε is divided by 2R, so compare `SDD × 2R` or pass ε/2R to TreeCorr). This
    includes the weights and the same, subset and disjoint shape samples.
  - ggg: DDD_n.
  - TreeCorr normalises its random terms by their own counts, so the estimators are not compared.
    M3b covers the random terms.
- **Configurations:** L = 205.
  - n̄ = 3×10⁻³ and 10⁻² (86k galaxies), with B10.
  - Π_max 20 and 60, n_max 20 and 100 (V26 uses 100).
  - Uniform and random weights.
- **Tolerance:** 1e-6 relative to max|X_n| per mode. The probe gives 1.4e-8; the margin is for
  bin-edge ties at realistic N.

### 3.2 Optional: an independent explicit RDD (decision M4-2)

`NNNCorrelation.process(random vertices, padded data)` gives RDD_n from explicit random vertices
with a third engine. RDD is the delicate term: the term that M3b's null test caught and the table
normalisation fixed. One configuration (n̄ = 10⁻², B10, n_max 20, 10× and 40× randoms, 4
catalogues each) would confirm the analytic RDD independently of both our kernel and our explicit
engine. Cost: TreeCorr is multithreaded C++, so at most minutes per catalogue.

### 3.3 θ output

TreeCorr's `toSAS()` is **not** like-for-like with `num_bins_theta`, on four counts (its source,
5.1.4):
- it evaluates the truncated sum at the bin centre, where ours averages it over the bin;
- it covers φ ∈ [0, π] only, where ours covers [0, 2π);
- it divides by the data's own triplet weight per bin, where ours divides by RRR₀;
- it turns the ×-projection into TreeCorr's natural one.

A comparison would measure those differences, not correctness. Instead, a test
(`test_theta_bins_converge_to_binned_triplets`, 2026-12-16) checks the θ output against the exact
θ-binned triplet sums of the brute-force reference as n_max grows. The bin average of the
truncated sum tends to (2π / bin width) × the bin's triplet sum:
- ggg converges from 6e-3 (n_max 10) to 1e-3 (n_max 640);
- gg+ converges from 6e-2 to 2e-2. The convergence is slow, as expected for point masses near bin
  edges.

A reversed θ, a conjugate or a one-bin shift is off by 0.5–2.

**How much bin centre vs bin average matters (2026-12-16).** The test used the n_max 100 raw sums of
the TreeCorr comparison catalogue (25.8k galaxies), with our n_max 100 bin average as the reference
(converged to about 1e-3).
- Evaluating at the bin centre smooths with the Dirichlet kernel of width ≈ 2π/(2n_max+1), set by
  n_max and not by the bin. The kernel also has negative side lobes.
- So the centre value is not a bin count. Once n_max is above the number of bins over 2π, it is
  noisier than the bin:
  - ggg, 16 bins: median error on 1 + ζ is 8.6e-3 at n_max 20 and 2.4e-2 at n_max 100. That is
    1.1σ and 2.9σ of the bin's Poisson error; the median |ζ| is 3e-2.
  - gg+: the median error is 10–26% of the rms signal over θ.
- At about 2·n_max bins over 2π (TreeCorr's default: n_max bins on [0, π]) the two agree to the
  truncation level (0.4–0.5σ).

The bin average is the quantity a theory curve should be averaged to. PHS21 (arXiv:2108.01670,
§IV and App. A) apply the same principle in radius: bin-averaged Bessel kernels, because the data
are bin averages. User-facing docs (M5) should state that `num_bins_theta` gives bin averages, and
that comparing with TreeCorr's `toSAS()` needs about 2·n_max bins.

### 3.4 Timing

TreeCorr GNN and NNN `LogMultipole` against `measure_3pcf('both')` on the same catalogue and core
count. Settings: n̄ = 10⁻², Π_max 20 and 60, n_max 20 and 100. Our time includes the analytic
random terms; TreeCorr's is the raw sums only, so its random catalogues would come on top.

**Done (2026-12-16; `validation/README.md`, Timing).** The configurations ran were n̄ 3×10⁻³ and
10⁻², Π_max 20 and 50, n_max 20 and 100. Raw counting, one core each:
- TreeCorr is 2–7× faster per core, even though it counts 1.7–2.1× as many legs (the padded
  images).
- On 10 cores our kernel overtakes single-threaded TreeCorr; the macOS wheel has no OpenMP.

The full `measure_3pcf` (both statistics, 10 cores) takes 7.6–14 s at n_max 20 with the table
cached. At n_max 100 it takes 160 s, mostly the kernel table.

### 3.5 Reference outputs and CI

As for the other comparisons:
- A small HDF5 file in `validation/reference_outputs/` holds TreeCorr's raw multipoles for one
  moderate configuration (n̄ = 3×10⁻³, n_max 20: 41 × 10 × 10 complex per statistic), plus version
  metadata.
- `tests/test_validation_references.py` gets a class that recomputes measureia's side and compares
  at 1e-6.

## 4. Known-answer toy catalogues (`validation/run_3pcf_toys.py`)

**Planted triangles.** A Poisson background of density n̄, plus N_t planted triangles. Each has a
vertex at a uniform position and two points at fixed projected distances r₁, r₂ (bin centres) with
opening angle θ₀. The triangle has a uniform random rotation about the line of sight, and its
|Δz| < Π_max.

- **ggg.** The planted points' within-triangle pairs are a two-point function, which the connected
  estimator removes in expectation (RDD, DDR, DRD). Cross-triangle and background triplets are
  uncorrelated. So E[ζ_n] = Z_n^planted / Q, where Z^planted is the brute-force multipole sum over
  the planted triangles alone (all vertex choices). That is a sharp line in θ, with known
  amplitude, sign and n-dependence (∝ e^{−inθ₀}), on top of the background noise. M3b's null σ
  sets N_t for, say, a 50σ amplitude.
  - This tests the normalisation by Q, the connected subtraction and the sign of θ, end to end.
- **gg+.** The same triangles, with the vertex shape at a fixed angle β to the bisector of its two
  legs. Then E[Γ_n] = Z_n^planted / RRR₀ in the ×-projection, a known complex phase per n.
  - This tests the sign convention (ε e^{−2iζ} = e₊ − i e×), the 2R division, the random-leg
    subtraction (the planted pairs give a two-point g+ signal that SRD/SDR must remove) and the RRR₀
    normalisation, end to end.
- **Radial-alignment mock** (`radial_alignment_box_mock`): Γ_n has the expected sign and is
  significant against its jackknife error. This is a qualitative, documented example rather than a
  test.
- **Nulls and randoms only:** done in M3b, referenced rather than repeated.

The planted-triangle checks are fast enough for `tests/` at a small size (a few thousand points)
as well as the full-size version in `validation/`.

## 5. Other references

- **Orpheus** (Porth et al. 2025): `orpheus-npcf` 0.7.1 from PyPI, installed in the project
  environment with `uv pip` (not added to `pyproject.toml`: it is GPLv3+, while measureia is MIT).
  It has a **'3dbox' geometry for GNN**: `GNNCorrelation.process(source, lens, cat_random=R, Pi=Π)`
  with `method='Discrete'`. That is the projected estimator S(D − R)²/(f_S f² RRR) with explicit
  randoms, presumably V26's setup.
  - **Probe (2026-12-16):** its raw `_SDD` equals measureia's brute-force ggI to **1.2e-15**, with
    the per-leg cut |Δz| < Π. The only difference is an overall factor −1, its documented
    tangential-basis convention γ_t + iγ× = −γ e^{−2iφ} (one polar leg). Orpheus's n = 0..n_max
    are ours, and there is no conjugation.
  - It does not wrap periodically (the probe matched our unwrapped sum), so periodicity again
    comes from padded images, for the data legs and the randoms.
  - **gg+, raw:** SDD_n against ours, as for TreeCorr (exact, double precision).
  - **gg+, full estimator:** it also returns SDR, SRD, SRR and RRR from explicit randoms. Its Γ_n
    against our analytic one, within the random noise (as in M3b), is the end-to-end check of the
    estimator V26 used.
  - **ggg:** `NNNCorrelation` has no 3dbox mode (flat 2D or the sky only). The raw DDD_n is
    compared on a thin slab (thinner than Π_max, so every leg passes), padded in x and y. Its
    Landy–Szalay ζ needs a slab random catalogue, which our analytic box terms do not describe, so
    the estimator is not compared.
  - Threads: Orpheus defaults to 16; set `nthreads` explicitly. It warns about two OpenMP runtimes
    (healpy, scikit-learn), which is harmless with two.
- **V26 (arXiv:2601.17914) uses FLAMINGO, which is public.** After the TreeCorr and Orpheus
  comparisons comes an estimate of what reproducing one V26 figure would take (M4-4). The estimate
  covers:
  - data access and size;
  - V26's selection, shape definition and binning;
  - the 2R division (D12);
  - their random-term normalisation against our analytic RRR₀;
  - their Π treatment;
  - our run time at that size.

  Then the user decides whether to do it.

### 5a. V26 reproduction estimate (2026-12-16)

The V26 paper and the FLAMINGO data pages were read by a sub-agent (from the paper's v2 HTML and
the data service's listings).

**Which figure.**
- Only Figs 3 and 4 show the 3PCF itself; the others show aperture masses, EFT fits or bias
  parameters. No figure shows ggg, so our connected ggg has nothing to compare against.
- The cheapest is **the ggI panel of Fig. 4**: the real (tangential) part of the connected ggI
  against φ ∈ [0°, 180°], for isosceles triangles d₁ = d₂ = 22 Mpc, with galaxies and haloes as
  the positions. Fig. 3 (a 2D map around pairs at d₃ = 40 Mpc, connected and disconnected) needs
  many cells plus the disconnected term.

**V26's setup.**
- **Sample:** L2p8_m9 (2.8 Gpc) at z = 0. Centrals with ≥ 300 stellar particles and DM bound mass
  ≥ 10¹³ M☉: about 3×10⁶ objects, n̄ ≈ 1.4×10⁻⁴ Mpc⁻³.
- **Shapes:** SOAP's non-iterative inertia tensors within the half-mass radius (stars for
  galaxies, DM for haloes), projected along z using only xx, yy and xy. ε = (1−q)/(1+q), so
  `ellipticity='ellipticity'`.
- **Estimator:** Π = 20 Mpc per leg, S D̃ D̃ / RRR, ×-projection, tangential positive (−1 × ours).
- **Binning:** TreeCorr multipoles converted with Orpheus. Log bins of width 0.1 from 0.41 to
  560 Mpc, n_max 100, 200 angular bins; this is stated for the aperture analysis, and Fig. 4's
  φ grid is not stated.
  - With 200 bins over 2π ≈ 2·n_max, bin-centre and bin-average values agree (§3.3), so our θ
    output is comparable.
- **Errors:** jackknife with 192 slabs (4×4×12). We only offer cubic N³, e.g. 125 or 216.

**Data.**
- Public over HTTPS, or `hdfstream` for slices, with no login. A known SOAP bug (tensors missing
  below 4×10¹¹ M☉ bound mass) does not affect this sample.
- The L2p8_m9 z = 0 SOAP file is about 865 GB (393M subhalos). The columns needed are the
  selection, positions and two tensors: roughly 10–40 GB to transfer if the selection columns are
  read first.
- L1_m9 (37 GB file, about 1.4×10⁵ objects, errors about 4.7× larger) suits a pilot.

**Compute.** Our kernel at V26's density (timed on a 1/10 volume, single core, n_max 100):
- about 1 min for one bin at 22 Mpc over the full box;
- about 10 min for 50 bins over 0.41–60 Mpc.

**Effort:** about 1–2 days, dominated by data transfer and building the sample (cuts, 2D tensors,
q, ε); the measurement itself takes minutes.

**Open:**
- Fig. 4's exact bin edges and φ grid.
- Whether V26 used responsivity (probably not).
- ~~Whether their TreeCorr run used `Periodic`.~~ Settled (user, 2026-12-18): they did not.
- Number of randoms: V26 §3.1.3 defines D̃ = D − R and normalises by RRR, but does not say how
  many randoms.

**Decision M4-8 (user, 2026-12-18): we do not reproduce V26 ourselves.** The V26 authors have
the data and will run measureia themselves. What they need from us is the convention mapping,
which goes into the M5 docs:
- **sign:** V26 = −1 × ours;
- **ε:** (1−q)/(1+q) → `ellipticity='ellipticity'`;
- **responsivity:** V26 does not divide by 2R;
- **θ:** bin average here vs bin centre there; this agrees at about 2·n_max bins over 2π;
- **projection:** none to convert. V26 measures ggI in the ×-projection (Eq. 5, Eq. 17: the
  vertex shape is projected on the bisector of its legs), the same as ours (D3). Their
  centroid projection is only for the III auto-correlation, which we do not measure;
- **jackknife:** only cubic N³ regions.

## 6. Deliverables

- `validation/run_3pcf_treecorr.py`: geometry and padding, raw-sum comparison, optional explicit
  RDD, θ output, timing.
- `validation/run_3pcf_orpheus.py`: the gg+ raw sums and full estimator in its 3dbox mode, and the
  ggg raw sums on a slab. Plus a reference file and a test class, as for TreeCorr.
- `validation/run_3pcf_toys.py`: planted triangles for ggg and gg+, and the radial-alignment example.
- `validation/reference_outputs/3pcf_treecorr.hdf5`, plus a class in
  `tests/test_validation_references.py`.
- Fast planted-triangle tests in `tests/test_box_measure_3pcf.py`.
- A section in `validation/README.md`, and rows in `docs/validation.md`.
- No source changes are expected. If one turns out to be needed, ask first.

## 7. Decisions

| # | Question | Decision (2026-12-16) |
|---|---|---|
| M4-1 ✅ | TreeCorr geometry | **3D on the sky with the `rpar` cut and padded images** (tests the Π window); not the 2D thin slab |
| M4-2 ✅ | Independent explicit RDD with TreeCorr | **yes, at one configuration** (n̄ = 10⁻², B10, n_max 20, 10× and 40×, 4 catalogues each) |
| M4-3 ✅ | Orpheus | **install it and compare the raw multipoles,** in whatever geometry it supports |
| M4-4 ✅ | V26 comparison | V26 uses **FLAMINGO** (public). **After the code comparisons, estimate what reproducing one V26 figure takes;** the user then decides |
| M4-5 ✅ | TreeCorr `Periodic` + `LogMultipole` (~1e19 in 5.1.3) | **make a minimal reproducer:** done. It is fixed in TreeCorr 5.1.4, so there is nothing to report. The lock file and environment were upgraded to 5.1.4 |
| M4-6 ✅ | Checking the θ output | **the brute-force θ test (`test_theta_bins_converge_to_binned_triplets`); no `toSAS()` comparison.** `toSAS()` reads the series at bin centres, which is a different quantity (§3.3) |
| M4-7 ✅ | Edge ties and the Π 60 configuration | **drop galaxies in pairs within 1e-5 of a bin edge or the Π cut** (the sky placement shifts separations by about 1e-6); **gg+ only at Π 60** (ggg needs Π ≤ L/4; other configurations cover Π) |
| M4-8 ✅ | Reproduce a V26 figure? | **no:** the V26 authors have the data and will run measureia themselves. We document the convention mapping (§5a) in M5. V26 did not use TreeCorr `Periodic` |
