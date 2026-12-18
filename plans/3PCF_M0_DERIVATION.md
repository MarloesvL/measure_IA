# Projected 3PCF, M0: derivation and numerical checks

Status: **M0 of `plans/3PCF_PLAN.md`, December 2026.** Scratch scripts only; nothing in `src/` changed.
Scripts: `prototypes/threept/m0/` (run from that folder with the project venv).

Sources:
- **V26:** Vedder et al. (2026), arXiv:2601.17914 (the IA measurement; estimator Eq. 16).
- **P24:** Porth et al. (2024), A&A 689, A227, arXiv:2309.08601 (the ×-projection and the multipole
  factorisation, GGG only).
- **PHS21:** Philcox, Hou & Slepian (2021), arXiv:2108.01670: the first detection of the connected
  4PCF (BOSS CMASS, spherical-harmonic multiplets). This is V26's "Philcox et al. 2021a", cited in
  V26 §3.1.3 for the disconnected parts that the random terms carry. It is **not** a source of the
  formulas here. It is cited where it supports a choice:
  - the edge correction (Eqs. 11, 13–15);
  - the removal of the disconnected part inside the estimator (§III.1, Eq. 22);
  - the exclusion of coincident bins (after Eq. 10).

  The equation numbers were checked verbatim in the arXiv HTML (v1, via a sub-agent, 2026-12-16).
  App. A (Eqs. 61–64) was not checked verbatim, so it is cited by section only.

Both papers were read from their arXiv HTML via a sub-agent; the formulas below were derived here
and then checked numerically, so they do not rely on that reading.

## 1. Definitions

Box, line of sight z. Vertex i is a shape galaxy, legs j and k are density galaxies.

- **Triangle selection:** r_p(i, j) in bin r₁, r_p(i, k) in bin r₂, |Π_ij| < Π_max and |Π_ik| < Π_max,
  with the j–k side unconstrained (V26 Eq. 18). For one catalogue on both legs, j ≠ k.
- **Angles:** φ_j = arctan2(Δy, Δx) of leg − vertex, and θ = φ_k − φ_j. (The direction of the
  separation vector does not matter: every phase below is invariant under φ → φ + π on both legs.)
- **Shape:** ε_i = e_i e^{2iβ_i}, with β_i the projected axis angle (the same e(q) as the 2-point code).
- **×-projection (P24 Eq. 9):** the vertex shape is projected on the bisector ζ = (φ_j + φ_k)/2, so
  each triplet carries ε_i e^{−2iζ} = ε_i e^{−i(φ_j+φ_k)}.
- **Sign (also the implementation's, §1a):** no minus sign, so radial alignment is positive, as
  in measureia's g+. P24 and V26 use −ε e^{−2iζ} (tangential positive).
- **Multipoles (P24 Eq. 20 convention):** Z(θ) = (1/2π) Σ_n Z_n e^{inθ}, with

      Z_n(r₁, r₂) = Σ_i Σ_{j∈r₁} Σ_{k∈r₂, k≠j} ε_i w_j w_k e^{−i(φ_j+φ_k)} e^{−in(φ_k−φ_j)}.

## 1a. Sign conventions of the implementation (decided after M0)

**The implementation uses the M0 convention: each triplet carries ε e^{−2iζ} = e₊ − i e×,
TreeCorr's sign** (user decision, December 2026; briefly e₊ + i e× before that, never committed).
Here:

- ε = e e^{2iβ} = e (a₀ + i a₁)², with a the unit projected major axis in the
  (not_LOS[0], not_LOS[1]) frame;
- e₊ = e cos 2(ζ − β) is radial-positive and e× = e sin 2(ζ − β), the package's 2-point
  definitions (`MeasureIABase.get_ellipticity_from_direction`);
- ζ = (φ_j + φ_k)/2 is the bisector, and θ = φ_k − φ_j is counter-clockwise in the same frame.

So:

| quantity | value |
|---|---|
| Re Γ | + component, radial positive (the sign of w_g+) |
| Im Γ | **minus** the × component, i.e. opposite to the package's w_g× sign |
| factorised multipoles | SDD_n = Σ w ε W_{n−1}(r₁) W_{−n−1}(r₂) |
| j = k self-term | Σ w ε w_j² e^{−2iφ_j} |
| two-point sum | SD(r) = Σ w ε W₋₂ = S+D − i S×D in one Π slab |
| random first leg (SRD) | n = +1, n̄ V_cyl(r₁) SD(r₂) |
| random second leg (SDR) | n = −1, n̄ V_cyl(r₂) SD(r₁) |
| TreeCorr GNN, `LogMultipole`, g1 + i g2 = ε | equal, no conjugation or sign change (tested) |
| V26 / P24 (−ε e^{−2iζ}, tangential positive) | −1 × theirs, real and imaginary parts alike |

Radial alignment gives Re Γ > 0. ggg is unaffected. In §2–§3 below, g(r) is the same sum as SD(r).

## 2. Factorisation and self-terms

With W_m(i, r) = Σ_{j∈r} w_j e^{imφ_j}:

    Z_n(r₁, r₂) = Σ_i ε_i W_{n−1}(i, r₁) W_{−n−1}(i, r₂)  −  δ_{r₁r₂} Σ_i ε_i Σ_{j∈r₁} w_j² e^{−2iφ_j}

The j = k term has θ = 0, so it is the same for every n, and it sits only on the diagonal
r₁ = r₂. (PHS21 face the same shot-noise term in the 4PCF and avoid it by keeping only
non-coincident radial bins, a < b < c, after their Eq. 10. Subtracting it exactly, as here, keeps
the diagonal r₁ = r₂.) For ggg (vertex weight w_i, no shape) the indices are (n, −n) and the self-term is
Σ_i w_i Σ_j w_j².

**Checks:**
- **(A1)** Factorised against brute-force triplets (clustered catalogue, random weights on vertex
  and legs): ggI, same legs, 7e-16; ggI with data and random legs, 3e-15; ggg, 8e-16
  (`check_a_brute.py`).
- **(A2)** TreeCorr 5.1.3 `GNNCorrelation`, `bin_type='LogMultipole'`, `bin_slop=0`,
  `angle_slop=0`, on a thin slab (every |Δz| < Π_max) without wrapping: raw multipoles agree to
  **1e-8** with g1 + i g2 = ε, **no sign change, no n → −n, no swap of r₁ and r₂**
  (`check_a_treecorr.py`). So:
  - TreeCorr's GNN multipoles are in the ×-projection (its source says so: `_x_to_natural_phases`
    converts to the centroid projection only in `toSAS`);
  - TreeCorr excludes j = k;
  - its multipole convention is the same as ours.
  
  The 1e-8 is presumably TreeCorr's single-precision accumulation.
- **TreeCorr caveat:** with `metric='Periodic'` (x/y periods) the same `LogMultipole` run returned
  values around 1e19, so it looks broken in 5.1.3. A periodic comparison in M4 should pad the leg
  catalogue with periodic images and run TreeCorr in the Euclidean metric.

## 3. Estimator

V26 Eq. 16: Γ_ggI = S D̃ D̃ / RRR, with D̃ = D − R. Expanded:

    Γ_n = (SDD_n − SDR_n − SRD_n + SRR_n) / RRR₀

Why this is the connected part: ε̃ = (1 + δ)ε (the shape field sampled at galaxies) and D̃ ~ δ both
have zero mean, and the third moment of zero-mean fields is their third cumulant. This is the
standard IA convention, in which the shape field is the galaxy-weighted one. It means Γ also
contains ⟨δ_i δ_j⟩⟨ε̃_i δ_k⟩-type terms from the vertex density; it is "connected" in ε̃, not in ε.

**Analytic random terms (uniform periodic box).** A uniform random leg averages e^{imφ} over the
annulus, so W^R_m(i, r) = n̄ V_cyl(r) δ_{m0}, with V_cyl(r) = π(r_hi² − r_lo²) · 2Π_max. Then:

| term | surviving n | value |
|---|---|---|
| SRD (random leg 1) | +1 | n̄_D V_cyl(r₁) · g(r₂) |
| SDR (random leg 2) | −1 | n̄_D V_cyl(r₂) · g(r₁) |
| SRR | none | 0 |
| RRR | 0 | W_S n̄_D² V_cyl(r₁) V_cyl(r₂) |

Here:
- g(r) = Σ_i ε_i Σ_{k∈r} w_k e^{−2iφ_k} is the two-point shape–density sum in one Π slab, i.e. the
  w_g+ numerator S+D integrated over |Π| < Π_max;
- n̄_D = W_D / V;
- W_S = Σ_i w_i over the shape sample (the random vertices stand in for it).

For Poisson randoms, excluding j = k makes RRR exactly n̄² V₁V₂ (factorial moments), with no
N(N−1) correction. With the definition of Z(θ) above, RRR(θ) = RRR₀ / 2π, so

    Γ(θ) = Σ_n Γ_n e^{inθ},   Γ_n = (Z^{connected}_n) / RRR₀,

and a θ bin is the average of e^{inθ} over the bin. Because RRR has only n = 0 in a box, dividing
by it never mixes multipoles (P24's mode-coupling matrix, Eqs. 35–37, is the identity here).
PHS21 show the same reduction for the 4PCF: their edge correction ζ = M⁻¹ N / R₀₀₀ (Eqs. 13–14,
with N = D − αR, Eq. 11) collapses in a uniform periodic box to division by the analytic monopole
(Eq. 15). A lightcone version of this 3PCF would need the 2D coupling matrix again.

So the connected ggI is the raw multipoles minus a two-point correction at n = ±1, and nothing else.

**Checks:**
- **(B)** The analytic terms against explicit random catalogues (clustered data with radial
  alignment, random weights, 8k galaxies, L = 100), each random leg rescaled by W_D / N_R
  (`check_b_randoms.py`):

  | | N_R = 10 N_D | N_R = 40 N_D |
  |---|---|---|
  | SRD at n = +1, SDR at n = −1: max rel. diff. | 0.8% | 0.2% |
  | SRD, SDR at all other n, relative to the signal | 3.2% | 1.1% |
  | SRR, relative to the signal | 2.6% | 0.9% |
  | RRR n = 0: max rel. diff. (other n: 0) | 4e-4 | 3e-4 |

  The residuals shrink with N_R as random noise should.
- **(C)** Null test (`check_cd_null_ggg.py`): 40 boxes of Poisson positions (20k, L = 100) with
  shapes aligned linearly with their neighbours (ε_i = noise + a Σ_l e^{2iφ_il}). That gives a
  strong 2-point signal but no connected 3-point signal.
  - The raw SDD/RRR is non-zero at up to **141σ** (n = ±1).
  - The connected Γ_n is consistent with zero: at n = ±1, max |z| 1.9 and rms z 1.05 (64 values);
    at other n, max |z| 3.8 and rms z 1.02 (224 values). The 3.8 is in modes the random terms do
    not touch, and it is identical in the raw SDD, so it is data noise.
  - z is the per-entry t-statistic over realisations, real and imaginary parts separately
    (`zstats.py`). A first version divided by the combined complex scatter, which understated |z|;
    the numbers here are from the corrected version.

## 4. ggg: the connected estimator and an analytic random-vertex term

D̃D̃D̃ has a random vertex in four of its eight terms. With random legs everything is analytic
(n = 0 only), and so are RDR and RRD, since a uniform random vertex sees a uniform data density on
average. With DRR = RDR = RRD = RRR = Q ≡ W_D n̄² V_cyl(r₁) V_cyl(r₂):

    D̃D̃D̃_n = DDD_n − RDD_n − δ_{n0} [ n̄ V_cyl(r₂) DD(r₁) + n̄ V_cyl(r₁) DD(r₂) − 2Q ],   ζ_n = D̃D̃D̃_n / Q

DD(r) is the weighted pair count in one Π slab (ordered pairs). **RDD is the only term that depends
on the data's clustering:**

    RDD_n = n̄ ∫ d³x W^D_n(x, r₁) W^D_{−n}(x, r₂)

Numerically (**D**, clustered data, 40× random vertices) RDD at n = 0 is **2.6, 2.0, 1.4 and 1.1
times** its Poisson value Q on the diagonal bins (0.5 → 10 cMpc/h), and it has non-zero n ≠ 0 parts
(13% of Q). So the connected ggg needs RDD.

Removing the disconnected part inside the estimator, not by modelling it, is the choice PHS21 make
for the 4PCF. Their §III.1 builds the disconnected estimator from measured 2PCFs and subtracts it
(Eq. 22). The reason they give: modelling it instead "requires an accurate model of the two-point
function across a large range of scales" (§III), and the subtraction cancels the partially coupled
covariance terms (§VI.3, footnote 16). The same reasoning applies here to the DD terms and to RDD.

**Analytic RDD (derived here).** Write the vertex → j vector as u, and the j → k pair separation
as s = x_k − x_j (projected) and Δz (line of sight). The integral over the vertex position
factorises:

- line of sight: ∫dz 1[|z − z_j| < Π] 1[|z − z_k| < Π] = (2Π − |Δz_jk|)₊, exactly;
- projected: K_n^{ab}(s) = ∫d²u 1[|u| ∈ a] 1[|u + s| ∈ b] e^{in(arg u − arg(u+s))}, which depends
  only on |s| (rotation invariance) and is real and even in n (reflection symmetry).

So

    RDD_n(r₁, r₂) = n̄ Σ_{j≠k} w_j w_k K_n^{r₁r₂}(s_jk) (2Π − |Δz_jk|)₊

is a **two-point pair sum**: no randoms, pair cost only (pairs within s < 2 r_max, |Δz| < 2Π).
`rdd_analytic.py` tabulates K on a fine s grid by Gauss–Legendre quadrature in polar coordinates
(the arc in α is exact; ρ is split at the kinks |R ± s|), accumulates the pair sum with
cloud-in-cell weights in s, and contracts the two. Requirements: r_max < L/4 and 2Π < L/2, so that
each pair has one image. The same construction, with spin-weighted kernels, would give gII's RSS.

**Checks:**
- **(E)** `check_e_rdd.py`:
  - kernel normalisation ∫K₀ d²s = A_a A_b to 2e-4, and ∫K_n d²s = 0 for n ≠ 0 (to 3e-6);
  - analytic RDD against explicit random vertices (clustered data, random weights): n = 0 agrees
    to 3.7% at 10× and 0.67% at 40× random vertices, shrinking as random noise; all modes agree
    to 0.3% of RDD₀, and the mode profiles match;
  - cost: kernel table 1 s and pair sum 0.2 s, against 8 s for 40× random vertices (8k galaxies,
    4 bins, n_max 4).
- **(F)** `check_f_ggg_null.py`: 30 boxes Poisson-sampled from a Gaussian intensity field (20k
  galaxies, L = 100, σ = 0.3 smoothed at 3 cMpc/h, 4e-4 of cells clipped). They are clustered but
  have no connected 3-point function.
  - The connected ζ_n with analytic RDD is consistent with zero: max |z| 1.4 at n = 0 and 1.9 at
    n ≠ 0 (240 values), rms z 0.8. A Gaussian control with the same covariance and number of
    realisations gives rms z 0.72–1.35 (5–95%).
  - With RDD replaced by its Poisson value, it is off by up to 57σ.

**Not yet tested:** realistic densities and box sizes, n_max up to ~100 (the kernel quadrature
needs more α nodes as n grows), bins up to r_max ~ L/4, Π_max up to 60, and timing at TNG300-like
N. See the plan's validation milestone.

## 5. Settled by M0

- The ×-projection factorisation, its self-term, and the multipole sign convention, against brute
  force and TreeCorr.
- The estimator Γ_n = (SDD − SDR − SRD + SRR)_n / RRR₀ with the analytic terms above; j = k is
  excluded and RRR needs no correction for it.
- The normalisation, with densities from the weighted data sample (n̄_D = W_D / V) and the vertex
  count W_S, as measureia's 2-point RR (the cross formula).

## 6. Still open (for the plan's D5–D13)

- The connected ggg is in scope, via the analytic RDD of §4, subject to the plan's validation
  milestone at realistic densities.
- The responsivity factor (D12). It scales Γ linearly, so it does not affect anything above.
- Whether `num_overlap`-style self-pair corrections matter. They don't for ggI, because the
  vertex is never on its own leg (r_min > 0).
