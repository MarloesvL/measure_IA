# Projected 3-point (position–position–shape) correlations: prototype and design notes

Status: **exploratory, December 2026.** This folder is not part of the `measureia` package.
Nothing in `src/` imports it, and nothing in `src/` was changed for it. It records what we
found when asking two questions:

1. Can measureia be extended (easily) to 3D correlations?
2. Can it be extended (easily) to projected 3-point correlations, e.g. position–position–shape,
   and would the runtime be prohibitive? Does restricting to periodic boxes help?

## Contents

| File | What it is |
|---|---|
| `threept_proto.py` | Standalone timing prototype: naive triplet counting vs. the Fourier-multipole method, on mock periodic boxes, plus a correctness check. numpy + scipy only. |
| `results/timing_uniform.txt` | Timing output, uniform random boxes. |
| `results/timing_clustered.txt` | Timing output, clustered boxes (centrals plus Gaussian satellite groups). |

Reproduce (single-threaded, so the numbers compare like for like):

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python prototypes/threept/threept_proto.py --validate
python prototypes/threept/threept_proto.py --pi-max 20 60                 # uniform
python prototypes/threept/threept_proto.py --clustered --pi-max 20 60     # clustered
python prototypes/threept/threept_proto.py --clustered --L 400 --nbar 1e-2 --pi-max 20
```

The second and third commands each take roughly 5–10 minutes. Naive timings for large
cases are measured on a random subset of vertices (a 20 s budget, `--naive-budget`) and then
scaled to the full sample. A random subset gives an unbiased estimate of the total.

---

## 1. 3D correlations

"3D" can mean two different things.

**(a) 3D separations with projected shapes: largely there already.** The multipole path
(`BoxRMuR` in `pair_kernel.py`) already bins pairs in the full 3D separation `r` and in
`mu_r = Π / r`. ξ_gg(r) is the ℓ = 0 multipole of what is measured now, and ξ_g+(r, μ)
exists. What is missing is mostly output (writing an angle-averaged ξ(r)), not counting.

**(b) Full 3D shapes (e.g. the ED / EE statistics): a moderate extension of the existing kernel.**
Here the 3D major axis is used directly rather than projected. At present the box shape
preparation (`prepare_box_samples`) reduces `Axis_Direction` to a 2D projected unit vector
plus `e(q)`. Supporting 3D shapes would need:

- a 3D shape input: 3D axis, possibly axis ratios;
- a binning in plain 3D `r` with no line of sight (a stripped-down `BoxRMuR`);
- a new per-pair weight in `accumulate`, e.g. cos²θ − 1/3 in place of e₊ (same loop structure);
- a reduction, an HDF5 writer and tests.

The pair loop, tree queries, chunking, multiprocessing and analytic box RR all carry over.
The jackknife version follows the existing pattern. Observed shapes are never 3D, so this is
naturally box-only.

## 2. Projected 3PCF: design

### Why it is not "just another weight" in the existing kernel

The kernel is pair-based: query the neighbours of each shape galaxy, bin each pair, add a
weight. A 3PCF needs triplets: for each vertex galaxy, *every pair of its neighbours*, binned
in e.g. (r₁, r₂, θ). So it needs a new accumulation routine. Most of the code around the
kernel can be reused.

**Reusable:** data reading and masks; `prepare_box_samples` (positions, projected axes,
`e`, weights); periodic wrapping and the KD-tree neighbour query; the worker pool and
shared-memory scaffolding; HDF5 writing; jackknife patch assignment.

**New:** the triplet / multipole accumulation; the binning and the shape-projection
convention; the estimator and its random terms; the jackknife reduction. The analytic box
jackknife edge correction (PR #87) would have to be re-derived for triplets.

### Convention used in the prototype (one choice among several)

- Line of sight = z. Shape galaxy V sits at the vertex. Two density neighbours j, k have
  projected separations r_j, r_k in [r_min, r_max), and both satisfy |Π_Vj|, |Π_Vk| < Π_max.
  Π_jk is unconstrained. Both line-of-sight separations are integrated over, not binned:
  binning them would multiply the grid by N_π².
- φ_j is the projected position angle of j around V, and θ = φ_k − φ_j ∈ [0, 2π).
- The shape is projected on leg j: complex `ε_V · exp(−2i φ_j)`. Its real part is ∓γ₊,
  depending on the sign convention (see `measureia-conventions` before adopting).
- Statistic: G(r₁, r₂, θ) = Σ over ordered triplets (j ≠ k) of w_j w_k ε_V e^{−2iφ_j}, with the
  matching DDD count using w_V in place of the shape factor.

Still open: projecting relative to leg j, to the bisector, or to the triangle centroid; whether
to also offer shape-at-a-leg-end (S at j instead of V); and how Π is handled for the third
side.

### Multipole (Fourier) method

Expand in θ. For each vertex V and radial bin r, form one sum over its neighbours:

    W_m(V, r) = Σ_{j ∈ bin r} w_j e^{i m φ_j}           (cost ~ K per vertex)

The triplet multipoles then follow from products of these sums:

    G_n(r₁, r₂) = Σ_V ε_V W_{n−2}(V, r₁) W_{−n}(V, r₂)  −  [j = k self-terms on r₁ = r₂]

The self-term is Σ_V ε_V Σ_j w_j² e^{−2iφ_j}, the same for every n, and appears only on the
diagonal r₁ = r₂. Total cost is ~ N · K · n_modes, the **same scaling as the current pair
code**, against ~ N · K² for naive triplets. The spin-2 shape factor simply shifts the mode
index by 2. As far as we know, this is the approach of recent shear-3PCF codes (e.g. Porth
et al.) and of TreeCorr 5's multipole 3-point algorithm. Check those before building.

### Estimator and randoms

Not worked out yet. In a periodic box with uniform randoms, RRR is analytic. Several
shape–random terms (S·D·R, S·R·R) should vanish or become analytic by symmetry, as RR and the
S+R terms do for pairs today. This must be derived properly before an implementation.

## 3. Prototype results

### Correctness

- Multipole G_n against brute-force G_n (400 vertices, clustered, non-uniform weights):
  **max relative error 1.5e-15**. The multipole method is exact, not approximate.
- Rebuilding a *binned-θ histogram* (16 bins) from truncated multipoles converges slowly
  because of Gibbs ringing at sharp bin edges:

  | n_max | G error | DDD error |
  |---|---|---|
  | 6 | 11% | 0.5% |
  | 20 | 5% | 0.1% |
  | 60 | 2.6% | 0.03% |

  So either report multipoles (the usual choice) or use n_max well above the number of θ bins.

### Timings

Single core, plain numpy, on the macOS development machine (12 cores). Separation 0.1–20 Mpc/h in 10 log bins, 32 θ
bins, n_max = 20. Clustered mock:

| L (Mpc/h) | n̄ (h/Mpc)³ | N | Π_max | ⟨K⟩ | multipole | naive | ratio |
|---|---|---|---|---|---|---|---|
| 205 | 1e-3 | 8.6k | 20 | 57 | 0.3 s | 1 s | 3× |
| 205 | 3e-3 | 26k | 20 | 159 | 2.3 s | 11 s | 5× |
| 205 | 1e-2 | 86k | 20 | 510 | 22 s | 5.3 min | 14× |
| 205 | 1e-3 | 8.6k | 60 | 156 | 1.5 s | 4 s | 3× |
| 205 | 3e-3 | 26k | 60 | 461 | 12 s | 1.4 min | 7× |
| 205 | 1e-2 | 86k | 60 | 1518 | 2.1 min | 48 min | 23× |
| 400 | 1e-2 | 640k | 20 | 511 | 2.9 min | 40 min | 14× |

Uniform boxes give nearly identical numbers (`results/timing_uniform.txt`).

### What the numbers say

- **Runtime is not prohibitive at TNG300-like sizes, even naive.** Naive numpy reaches about
  7·10⁷ triplets/s. The multipole method is 10–25× faster at realistic densities, and the gap
  grows ∝ K.
- **Scaling decides it.** K ∝ n̄ · r_max² · Π_max. Naive cost ∝ N·K² and multipole cost
  ∝ N·K·n_modes. Doubling r_max to 40 Mpc/h makes naive ~16× slower but multipole only ~4×.
  Gpc boxes with millions of galaxies, large r_max, or many repeated runs (subsamples, mocks)
  are where naive becomes painful.
- **These numbers flatter the naive method.** The mock groups are small (9 members,
  σ = 2 Mpc/h), so ⟨K²⟩/⟨K⟩² ≈ 1.0–1.1. Real massive haloes spread K much more, and naive
  cost scales with ⟨K²⟩.
- **The neighbour search is 50–75% of the multipole time.** It is the same
  `query_ball_point` pattern the package uses, so `workers=-1`, a cell list or a compiled loop
  would speed up both methods.
- **Jackknife looks cheap in memory.** Per-realisation grids are small: n_r² × n_θ (or
  n_modes) × N_jk, e.g. 10·10·41·64 ≈ 2.6·10⁵ complex values. The open problem is the
  estimator and edge correction, not runtime.
- **Not optimised.** Plain numpy, single-threaded; numba was not available. 12 cores should
  give roughly a 10× reduction in wall time for either method.

## 4. Does box-only matter?

Yes, a lot, especially for the 3PCF:

- **Fixed line of sight:** projection is trivial; no midpoint line of sight or per-galaxy sky
  basis.
- **No random catalogues:** on a lightcone the RRR / DRR / … terms, usually with 10–50×
  randoms, typically dominate a 3PCF's cost and complexity. In a uniform periodic box they are
  analytic or vanish.
- **No edges or survey masks:** the multipole method is cleanest without them.
- **It matches the use case:** 3D shapes only exist in simulations, and the IA 3PCF is at
  present mostly a simulation-based probe.

## 5. Suggested route, if pursued

1. Start with the 3D-shape 2-point function (box only): a contained extension of the existing kernel.
2. Build the projected 3PCF as a separate box-only module using the multipole method.
   Validate it against brute-force triplets on small boxes (as `--validate` does here) and
   against TreeCorr 5 (installed: 5.1.3), which has mixed position/shear 3-point correlations.
3. Defer jackknife. The box jackknife already overestimates σ against mocks
   (the jackknife-vs-mocks study in `validation/`), so mocks or sub-boxes may be the better error route anyway.

Open decisions for the user: projection convention (§2), which vertex carries the shape,
Π handling for the third side, multipoles vs. binned θ in the output, and the error strategy.
