# Projected three-point correlations (position–position–shape) for periodic boxes: plan

Status: **December 2026; M0–M3b done, M4 and M5 done (V26: the authors run it themselves, M4-8); D1–D13 decided.** Branch `feature/threept`
(off `dev`). The prototype is on `feature/threept-prototype`.
Background: the prototype and design notes in `prototypes/threept/` (method, timings, the case for
box-only). This plan turns them into milestones and lists the decisions that are still open (§6).
Nothing below is settled until those decisions are made.

**Reference measurement.** Vedder, Bakx, Chisari, Hoekstra & Schaller (2026), "Three-point
intrinsic alignments of galaxies and haloes in the FLAMINGO simulations", arXiv:2601.17914
(called V26 below). It measures the same statistic in a periodic box and is the closest published
analogue. It was read from the arXiv HTML (v2) via a sub-agent; equation numbers refer to that
version. §3 says what V26 fixes and what it leaves open.

## 1. Goal

A box-only projected 3PCF with one shape and two positions (V26's **ggI**), measured with the
Fourier-multipole method. Its cost scales as N · K · n_modes, like the existing pair code, instead
of N · K² for naive triplets. At TNG300-like density the prototype took 22 s against 5 minutes
naive (Π_max = 20).

Also produced along the way, at almost no extra cost:
- the raw position-only triplet multipoles DDD_n (ggg);
- the analytic random terms.

The **connected** ggg is not free: it needs a random-vertex term RDD that depends on the data's
clustering. M0 §4 derives it analytically as a two-point pair sum against a tabulated kernel (no
randoms) and passes toy-box checks; it must pass M3b before it ships.

## 2. Geometry and definitions

- **Line of sight** is a box axis (`LOS`), as in the projected 2-point methods.
- **Triangles:** the shape galaxy i is the vertex. Two density galaxies j and k are at projected
  separations r₁ = r_p(i, j) and r₂ = r_p(i, k), both within the r_p bins, and |Π_ij|, |Π_ik| <
  Π_max. The third side (j–k) is unconstrained. This is V26's Eq. 18, with Π = 20 Mpc there. The
  per-leg cut is also what makes the multipole factorisation work: a cut on Π_jk would couple the
  two legs.
- **Angles:** φ_j is the position angle of j around i in the projected plane, and θ = φ_k − φ_j.
- **Shape:** ε_i is the complex projected ellipticity, from `Axis_Direction` and `q` as now.
  Whether it is divided by the responsivity 2R (as for g+) or not (as in V26) is decision D12.
- **Shape projection (proposed, D3): the ×-projection** of Porth et al. (2024), as used by V26
  (Eq. 5 and Eq. 17). The vertex shape is projected on the bisector of the two legs, with phase
  e^{−i(φ_j+φ_k)}. V26 calls this "naturally aligned with the multipole basis", and it is
  converted to the centroid projection by a phase factor (Porth et al. 2024).
- **Sign (decided after M0): TreeCorr's.** Each triplet carries **ε e^{−2iζ} = e₊ − i e×**
  about the bisector, with ε = e e^{2iβ} and the package's 2-point e₊ = e cos 2(ζ − β) (radial
  positive) and e× = e sin 2(ζ − β). So:
  - Re Γ is the + component, with the sign of w_g+; radial alignment gives Re Γ > 0;
  - Im Γ is **minus** the × component, opposite to the package's w_g× sign;
  - our multipoles equal TreeCorr's GNN `LogMultipole` multipoles with g = ε exactly (tested);
  - V26 / P24 (−ε e^{−2iζ}, tangential positive, V26's b_K < 0) are −1 times ours.

  Full table: `plans/3PCF_M0_DERIVATION.md` §1a. The sign is stated in the kernel docstring, locked
  by tests, and documented for users in M5.

With the ×-projection the multipoles factorise per vertex as

    W_m(i, r) = Σ_{j ∈ r} w_j e^{i m φ_j}                         (per vertex, per r bin)
    G_n(r₁, r₂)   = Σ_i w_i ε_i W_{n−1}(i, r₁) W_{−n−1}(i, r₂)   −  [j = k terms, r₁ = r₂ only]
    DDD_n(r₁, r₂) = Σ_i w_i W_n(i, r₁) W_{−n}(i, r₂)         −  [j = k terms]

The prototype used the leg-j projection, where the indices are (n−2, −n). It checked those
multipoles against brute-force triplets to 1.5e-15. The ×-projection only moves the mode indices
and is checked the same way in M1.

## 3. Estimator and random terms

**M0 confirmed everything in this section numerically; see `plans/3PCF_M0_DERIVATION.md`.**

**From V26 (Eq. 16):** Γ_ggI = S D̃ D̃ / RRR, with D̃ = D − R ("a Landy and Szalay (1993) like
estimator"). Expanded:

    Γ_ggI = (SDD − SDR − SRD + SRR) / RRR

V26 says the random terms are there to subtract the disconnected contributions (Schneider & Watts
2005; Philcox et al. 2021a = Philcox, Hou & Slepian 2021, arXiv:2108.01670, "PHS21" in
`plans/3PCF_M0_DERIVATION.md`), but it does not write out the subtraction. That S D̃ D̃ is the
connected part follows from D̃ and the density-weighted shape field both having zero mean: the third
moment of zero-mean fields is the connected third cumulant. (This is our argument, not V26's.)

**Analytic random terms in a box (derived here; to be checked in M0).** In a periodic box with
uniform randoms, a random leg contributes W^R_m(i, r) = n̄ V_cyl(r) δ_{m0}, with
V_cyl(r) = π(r_hi² − r_lo²) · 2Π_max: only the monopole survives. In the ×-projection:

- **SRD** (random on leg 1) survives only at **n = +1**. It equals n̄ V_cyl(r₁) SD(r₂), with
  SD(r) = Σ_i w_i ε_i W_{−2}(i, r) = S+D − i S×D in one Π slab.
- **SDR** (random on leg 2) survives only at **n = −1**. It equals n̄ V_cyl(r₂) SD(r₁).
- **SRR** is zero (it would need n = +1 and n = −1 at once).
- **RRR** has only n = 0: W_S n̄² V_cyl(r₁) V_cyl(r₂). Dividing by it therefore acts multipole by
  multipole (on a lightcone it would mix multipoles: the coupling matrix of P24 Eqs. 35–37, and of
  PHS21 Eqs. 13–14 for the 4PCF, whose box limit is PHS21 Eq. 15).

Σ_i ε_i W_{−2}(i, r) is the two-point shape–density sum, the numerator of w_g+ in one Π slab. So the
connected 3PCF is the raw multipoles with a two-point correction at n = ±1, and the existing pair
code already computes that correction.

**Not fixed by V26, so to settle in M0:**
- whether j = k triplets are excluded, and the matching N(N−1) vs N² factors in the random terms
  (V26 does not discuss self-terms);
- the RRR normalisation (V26: the randoms are "rescaled to have the same amount of galaxies as our
  sample"; no formula);
- weights, the overlap of the samples and `num_overlap`;
- the conversion between the ×-projection and the centroid projection (deferred by V26 to Porth et
  al. 2024).

M0 reads Porth et al. (2024) for the ×-projection, the self-terms and the projection conversion,
then checks every term above against an explicit random catalogue. The analogous terms for DDD
(ggg) follow the same way.

## 4. Reuse

- **From the projected 2-point code:** `prepare_box_samples` (positions, projected axes, e, R,
  weights, masks); the periodic cylinder neighbour query of `BoxRpPi` (with one Π slab); the
  shape–density pair sum for the n = ±1 random terms; the worker pool and shared-memory
  scaffolding; HDF5 writing; jackknife sub-box labels and `_combine_jackknife_information`.
- **From the 3D alignment work:** the module layout, i.e. a new method on `MeasureIABox`, a
  non-jackknife module plus a jackknife module, brute / tree / multiprocessing backends, a
  `_validate_*_options` helper and output under its own group. Also the testing pattern:
  hand-built exact cases, brute == tree == mp, a reference implementation, and the
  bit-identity matrix for everything existing.
- **New:**
  - the multipole accumulation (W_m per vertex and per r bin, then products over modes);
  - the self-term correction;
  - the random terms of §3, and the analytic RDD for the connected ggg (M0 §4, `rdd_analytic.py`):
    a pair sum within s < 2 r_max, |Δz| < 2Π, against a tabulated annulus-overlap kernel;
  - the jackknife reduction (D7);
  - the conversion from multipoles to binned θ (if D5 asks for it).

  Whether the accumulation lives in `pair_kernel.py`, next to every other counting loop (the
  kernel refactor's rule), or in its own module is decision D10.

## 5. Milestones (draft; depend on §6)

| M | Content | Done when |
|---|---|---|
| 0 ✅ | **Derivation note** (`plans/` or `docs/`): read Porth et al. (2024); projection, estimator and random terms in multipole space, normalisation, j = k terms; a scratch check against an explicit random catalogue on a small box | every term of §3 confirmed numerically or corrected |
| 1 ✅ | Kernel: W_m accumulation, G_n and DDD_n with self-terms, brute-force triplet reference | multipole == brute triplets to ~1e-13 on hand-built and random cases; bit-identity matrix green. **Done:** `src/measureia/triplet_kernel.py` (new; no existing file changed), `tests/test_triplet_kernel.py` + `tests/triplet_reference.py` (35 tests: sign locked, equal to TreeCorr GNN multipoles); 19 s single-core for gg+ at TNG300 density (86k, Π_max 20, n_max 20, 10 bins). `both` runs two neighbour searches (39 s); sharing one when the samples coincide is an M2 option |
| 2 ✅ | Full-sample method: options validation, reduction (raw sums, analytic random terms, estimator), writer, brute / tree / mp | mp == tree == brute; output layout tests. **Done:** `MeasureIABox.measure_3pcf` (`measure_3pcf_box.py`), the analytic terms and the RDD kernel table in `threept_analytic.py`, kernel options `vertex_range`, `rdd_s_grid` and the shared search; `tests/test_box_measure_3pcf.py` (28: brute-force reductions, random terms against explicit randoms, gg+ and ggg nulls, backends, θ bins, responsivity, masks, validation) + 8 kernel tests. Timing at TNG300 density (86k, Π_max 20, n_max 20, 10 bins): `both` 68 s single-core (gg+ and ggg 20 s with the shared search, RDD pair histogram ~30 s, kernel table 18 s, cached per bins and n_max), 15 s on 4 workers with the table cached |
| 3a ✅ | Jackknife: union deletion, no edge correction (D7) | realisation k == full measurement without sub-box k; brute == tree == mp. **Done:** `measure_3pcf(num_jk=x^3, n_cov=2)`. The kernel accumulates, in the same pass, what each deleted sub-box removes (a vertex's whole contribution goes to its own box; the triplets with a leg in another box b go to b, as f[W^b W + (W − W^b) W^b] − f S^b); the RDD pair histogram likewise. Each realisation uses its own R, weight sums and volume V(1 − 1/N). Writes every realisation with all its terms, the mean, the std (complex: std Re + i std Im), and the covariance of [Re, Im] for |n| ≤ n_cov. Tests: realisation k == the catalogue without sub-box k (kernel: exact; method: raw sums exact, analytic terms rescaled to V(1 − 1/N)), combination, backends, per-realisation R (+7 method, +5 kernel). Timing at TNG300 density, `both`, n_max 20: N_jk 64 adds ~20 s to the ~50 s run (39 MB output); 24 s on 4 workers |
| 3b ✅ | **Validation of every analytic random term at realistic densities** (§7a): explicit randoms, null tests, convergence and accuracy of the RDD kernel, limits of validity, timing | every criterion of §7a met; results in `validation/` with a reproducible script and reference outputs. **Done:** `validation/run_3pcf_randoms.py` + `threept_randoms_lib.py`, outputs in `validation/3pcf_randoms/`, write-up in `validation/README.md`. The RDD table is now kink-aware and normalised (see "At M3b"). Every random term, the full estimators and the null tests are consistent with explicit randoms; RDD's amplitude bias is ≤ 8×10⁻⁴. The jackknife std is right on average (median 0.96–0.99), but the mean of the realisations is biased (no edge correction), so the docs must say to use the full-sample ζ |
| 4 ✅ | Validation against external codes and toy catalogues: TreeCorr (padded periodic images), possibly Orpheus, radial-alignment mocks (§7) | agreement at the level set in §7. **Done** (`plans/3PCF_M4_DESIGN.md`):
- TreeCorr raw multipoles ≤ 2×10⁻⁷, with a reference file and test class.
- TreeCorr explicit RDD consistent.
- Orpheus raw SDD and DDD to machine precision; Orpheus random terms consistent.
- Planted triangles: amplitude 1 within 1%, wrong conventions rejected; fast test added.
- θ output tested against brute-force θ bins.

Timing done: raw counting is 2–7× slower per core than TreeCorr; the full measurement takes 8–14 s on 10 cores at n_max 20. Radial example done. V26: no reproduction here (M4-8); the convention mapping goes into the M5 docs |
| 5 ✅ | Docs: estimator definitions (including the derivation of the analytic terms), input / output, usage, example, CHANGELOG; the jackknife caveat (no edge correction) | strict docs build. **Done (2026-12-18):** new sections in estimator_definitions (triangles, ×-projection, multipoles, estimators with every analytic term including RDD, angle bins, symmetries, limits; jackknife caveat under Covariance), conventions (sign and the TreeCorr / Orpheus / V26 mapping), input, usage, output_structure, performance (timing and the full-estimator comparison), API page `Measure3PCFBox`, a 3PCF section in the box example notebook, CHANGELOG, roadmap. Strict build passes; the sandbox cannot start a Jupyter kernel, so the notebook was run as a script |

## 6. Open decisions

Each has a recommendation, but none is settled until the user decides.

**Decided** (December 2026). Before M0:

- **D1: ggI (`gg+`) + ggg, both connected.** The ggg uses the analytic RDD (M0 §4), no randoms
  passed in. If it fails M3b and cannot be fixed, ggg is parked. gII and III later.
- **D2 + D4: projected legs, per-leg |Π| < Π_max integrated in one slab, third side unconstrained.**
- **D3: the ×-projection.**

After M0:

- **D6: Γ_n plus the raw sums** (SDD_n, the n = ±1 random terms, RRR₀; DDD_n, RDD_n, the DD
  terms for ggg).
- **D7: union-deletion jackknife without an edge correction.** Documented as a caveat; an
  edge-corrected version is a later piece of work.
- **D12: divide ε by 2R,** as the 2-point g+.
- **corr types work as for the 2-point methods:** `gg+` (V26's ggI), `ggg`, and `both`. The name
  `gg+` follows the package's `g+`: the shape is projected relative to a separation direction (here
  the bisector). Γ_n is complex; in the ×-projection the real part of Γ(θ) is the + component and
  the imaginary part the × component. Final names are part of D8.

At M1–M2:

- **D10: a new module, `triplet_kernel.py`,** reusing `pair_kernel`'s sample preparation.
- **D8: `MeasureIABox.measure_3pcf(dataset_name, corr_type, ...)`,** corr types `gg+` / `ggg` /
  `both`, output groups `3pcf/gg_plus` and `3pcf/ggg` under the snapshot group.
- **D9: the object's bins only** (`r_bins`, `pi_max`, `binning`); no per-method overrides.
- **D5: multipoles, plus optional θ bins** (`num_bins_theta`, bin averages on [0, 2π) from the
  truncated multipole sum; `n_max` defaults to 20).
- **D11: worker pool plus a shared neighbour search** for `both` when the shape and position
  samples coincide.
- **Sign: TreeCorr's,** ε e^{−2iζ} = e₊ − i e× (see §2).

At M3a:

- **Jackknife covariance: only for the modes |n| ≤ `n_cov`** (default 2), as the covariance of
  [Re X, Im X]; mean and std for every mode. Others can be built from the stored realisations.
- **Each realisation stores the statistic and all its raw terms** (as D6).

At M3b:

- **The RDD s grid holds every kernel kink** (|x ± y| for all bin edges x, y, and 0). It has 16
  equal steps between consecutive kinks plus a 2% log grid. Quadrature is (24 + n_max/4) ×
  (64 + 2 n_max) nodes. The kernel table is built with the worker pool when `num_nodes > 1`. The
  old 1% log grid missed a narrow bin next to a wide one, by up to 3e-3 of RDD.
- **The kernel table is normalised** so that it is exact for an unclustered pair distribution:
  Σ h K₀ = A_a A_b and Σ h K_{n>0} = 0, in the histogram's own weights h. The grid's remaining
  interpolation error (~1e-4 of RDD, so ~1e-4 in ζ) gave up to 4.4σ per realisation in the ggg
  null; the normalisation leaves ≤ 0.004σ at no cost. A finer grid instead was not taken (2× finer
  + normalisation: 0.001σ for twice the table time).

At M5: D13, aperture-mass statistics, is out of scope for this plan.

After M5 (2026-12-18):

- **The RDD kernel table is streamed above 500 MB** (`RDD_TABLE_MAX_MB`; user decision). The table
  holds (n_max + 1) n_r² values per s node, and the s grid grows with n_r² because it holds every kink.
  So it takes 41 MB at 10 bins and 7.5 GB at 40 bins (n_max 20), and its cost grows with about n_r³.
  - Above the limit, `rdd_terms` computes the kernel per bin pair, contracts it with every histogram
    (the full sample and all jackknife realisations in one call) and discards it.
  - The normalisation is linear, so it is applied to the contracted sums. The result equals the table
    to 1e-12; tests cover both routes, serial and on the pool.
  - The in-memory cache is bounded by the same 500 MB.
  - Measured: 20 bins, n_max 20, N_jk 27: peak memory 369 MB for the whole measurement, where the table
    alone would be 518 MB.
- **Not taken: adaptive per-pair Chebyshev interpolation of the kernel.** Its accuracy was ~1e-6. It
  needed 1.9–4.1× fewer kernel evaluations at 20–40 bins (n_max 20), but 2.4× more at 10 bins and
  n_max 100, where the kernel oscillates in s. That speed-up, in one regime only, did not justify a new
  approximation and its revalidation. Making each kernel evaluation cheaper is a separate, later
  optimisation.

| # | Decision | Options | Recommendation |
|---|---|---|---|
| D1 ✅ | Which statistics | (a) ggI, shape at the vertex; (b) also ggg (DDD) as a product; (c) also gII and III, as in V26 | (a) + (b). gII and III factorise just as well in the ×-projection (a leg-end shape is projected on its own leg, which shifts that leg's mode index), but their random terms (RSS, RRS) are overlap integrals, not a δ_{m0}, so they are a later step |
| D2 ✅ | Separations | projected (r_p legs, Π cut per leg) only, or also 3D-separation triangles | projected only, as V26 |
| D3 ✅ | Shape projection | ×-projection (V26, Porth et al. 2024); relative to leg j (the prototype); triangle centroid (TreeCorr's GGG choice, Schneider & Lombardi 2003) | ×-projection: it matches V26, makes the random terms symmetric (n = ±1), and converts to the centroid projection by a phase factor |
| D4 ✅ | Line of sight | per-leg |Π| < Π_max, integrated (one slab); or binned in Π | per-leg, integrated, as V26 |
| D5 ✅ | Output | multipoles; binned θ; or both | multipoles as the native output, optionally converted to θ bins. V26 uses n_max = 100 and 200 θ bins; the conversion needs n_max well above the number of θ bins (Gibbs, §3 of the prototype README) |
| D6 ✅ | What is written | the connected estimator Γ_n only; also the raw sums (SDD_n, DDD_n, the n = ±1 random terms, RRR) for recombination; also a triangle mean G/DDD (like ED) | Γ_n plus the raw sums, so users can recombine (e.g. after jackknife or for other estimators) |
| D7 ✅ | Jackknife | none at first; union deletion without edge correction; or with an edge correction for the triplet random terms | union deletion without edge correction first (V26 also uses a plain jackknife, 192 sub-volumes thinner along the line of sight). An edge-corrected version would be new mathematics and can follow |
| D8 ✅ | API | method name, `corr_type` names, output group | to choose (e.g. `measure_zeta_box`, corr types `ggI` / `ggg`, group `3pt/`) |
| D9 ✅ | Binning | reuse the object's r_p bins and `pi_max`, or separate arguments on the method | defaults from the object, overridable on the method (the 3PCF grid is n_r², so fewer bins are typical) |
| D10 ✅ | Where the kernel lives | `pair_kernel.py` (kernel refactor rule: every counting loop in one place), or a new `triplet_kernel.py` reusing its query helpers | a new module that reuses `pair_kernel`'s sample preparation and neighbour query; it is a different accumulation, not another pair weight |
| D11 ✅ | Performance scope | plain numpy (as the prototype) plus the worker pool; or also look at the neighbour search (50–75% of the prototype's time) | numpy plus the worker pool first; the neighbour search is shared with the 2-point code and is a separate piece of work |
| D12 ✅ | Responsivity | divide ε by 2R, as measureia's g+; or not, as V26 | divide by 2R, for consistency with the package's 2-point g+ (then a V26 comparison needs the factor) |
| D13 ✅ | Aperture-mass statistics | out of scope; or a later conversion from the multipoles (V26's ⟨NNM_ap⟩, via Orpheus) | **out of scope for this plan** (user, 2026-12-18); the multipole output is what such a conversion needs |

## 7. Validation plan (proposed)

- **Exact:** multipoles against brute-force triplets (hand-built and random catalogues, with
  weights), in the chosen projection. Also the multipole-to-θ conversion against a binned
  brute-force histogram as n_max grows.
- **TreeCorr 5.1.3** (installed). `GNNCorrelation` puts the shear at the vertex (SAS point 1), its
  `LogMultipole` binning gives multipoles directly, and its `Periodic` metric handles periodic
  boundaries. V26 computed its multipoles with TreeCorr but gives no configuration.
  - TreeCorr has no Π cut, but a **thin slab** gets around that. If every galaxy lies in a slab
    thinner than Π_max (and L − thickness > Π_max), every pair passes measureia's per-leg cut.
    TreeCorr can then run in 2D with x / y periods on the same triangles.
  - M0 result: its raw GNN multipoles are in the ×-projection with the same sign and
    convention as ours (g1 + i g2 = ε, no flips), exclude j = k, and agree to 1e-8 without
    wrapping. With `metric='Periodic'`, `LogMultipole` returned values around 1e19 (broken in
    5.1.3?), so the periodic comparison pads the leg catalogue with periodic images instead.
  - Its random-term estimator normalises each term by its own triplet count, unlike RRR, so
    only the raw multipoles are compared directly.
- **Orpheus** (Porth et al. 2025, https://github.com/lporth93/orpheus), which V26 used to convert
  multipoles: a possible second reference, not installed.
- **Toy catalogues:**
  - satellites radially aligned with their central (the existing mocks) should give a G with a
    known sign and n-structure;
  - isotropic axes should give a G consistent with zero;
  - a random-only catalogue should give the analytic RRR and random terms.
- **Random terms:** see §7a (M3b), and TreeCorr's random-catalogue estimator for the raw terms.

## 7a. Validation of the analytic random terms (M3b)

Every analytic random term (SRD, SDR, SRR and RRR for `gg+`; DDR, DRD, DRR, RDR, RRD, RRR and the
analytic RDD for `ggg`) is tested at **realistic densities and box sizes**, not only on the toy
boxes of M0. It runs on the implemented code, not the M0 scratch code.

- **Configurations.** At least:
  - TNG300-like: L = 205 cMpc/h, n̄ = 1e-3, 3e-3 and 1e-2 (cMpc/h)⁻³;
  - a larger box: L ≈ 400–500 cMpc/h, n̄ = 1e-3–1e-2;
  - binning: log r_p bins from ~0.1 to 20 cMpc/h (10 bins) and one set reaching r_max ≈ L/4;
  - Π_max = 20 and 60;
  - n_max = 20 and 100 (V26 uses 100);
  - uniform and non-uniform weights;
  - shape sample = position sample, a subset of it, and disjoint from it.
- **Catalogues.** Clustered mocks with radial alignment (`radial_alignment_box_mock` and the 3D
  mock), and a clustered catalogue with a strong small-scale signal (to stress RDD). If available,
  one realistic simulation-like catalogue.
- **Explicit randoms.** Each analytic term against the same term from explicit random catalogues,
  for several random catalogues of increasing size (e.g. 10×, 40×, 160× N_D):
  - the residual must be consistent with the random-catalogue noise (z-scores from the scatter
    between independent random catalogues);
  - it must shrink as 1/√N_R;
  - n ≠ (predicted) modes must vanish to noise.
- **Full estimator.** Γ_n and ζ_n with analytic terms against Γ_n and ζ_n from explicit randoms,
  within the random noise.
- **Null tests, many realisations.** For `gg+`, Poisson positions with linear alignment (a 2-point
  signal and no connected 3-point signal). For `ggg`, Poisson samples of a Gaussian intensity field.
  Both at realistic n̄ and N, with z-scores per entry (real and imaginary parts separately) and a
  Gaussian control for the expected rms.
- **RDD kernel accuracy.**
  - Convergence in quadrature nodes (ρ and α, especially at n_max = 100), in the s-grid spacing
    and in the cloud-in-cell assignment;
  - the normalisation identities (∫K₀ d²s = A_a A_b, ∫K_n d²s = 0 for n ≠ 0) at every
    configuration;
  - a target accuracy, e.g. 1e-4 relative, set well below the statistical error of ζ_n.
- **Limits of validity.**
  - Behaviour as r_max approaches L/4 and 2Π approaches L/2. Either the code refuses outside the
    valid range or a test shows the error;
  - small bins with few pairs;
  - shape and position samples that differ.
- **Jackknife (no edge correction).** The volume-scaled analytic terms per realisation against
  explicit randoms per realisation, for N_jk = 8, 27 and 64. This quantifies the bias that the
  missing edge correction leaves, which then goes in the documentation as the caveat.
- **Timing.** The analytic RDD (kernel table and pair sum) against the triplet pass and an explicit
  random-vertex pass, at the realistic configurations.
- **Outputs.** A script in `validation/`, reference outputs, a section in `validation/README.md`
  and `docs/validation.md`, and fast versions of the key checks in `tests/`.

## 8. Out of scope (for now)

Lightcones (random catalogues dominate a lightcone 3PCF's cost; §4 of the prototype README); gII
and III (D1; the RDD construction with spin-weighted kernels would give their RSS); 3D shapes; Π-binned output; aperture-mass statistics (D13); an edge-corrected
jackknife (D7: a documented caveat for later); speeding up the neighbour search.
