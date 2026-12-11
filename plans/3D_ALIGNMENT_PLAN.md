# 3D alignment statistics (ED / EE) for periodic boxes: plan

Status: **implemented, December 2026** (milestones M0–M6, one commit each), in PR #94 into `dev`. Branch:
`feature/3d-alignment` (off `dev` at 9199028). Follow-up: #95 (`ReadData` for the `3d/` groups).
Context: this comes before the projected 3PCF; see `prototypes/threept/README.md` on
`feature/threept-prototype` for why.

## 1. Decisions already made (2026-12-11)

| # | Decision | Choice |
|---|---|---|
| D1 | Input | Keep the existing keys. `Axis_Direction` is now (M, 3): 3D major axes of the shape sample. `Axis_Direction_density_sample` is (N, 3) for EE. Axis ratios are still accepted. |
| D2 | Statistics | ED and EE only. No amplitude-weighted variants and no full 3D shape tensor for now. |
| D3 | Normalisation | **Both**: the pair-weighted mean (÷ DD) and the analytic-RR (ξ-like) version. |
| D4 | API | A **new method**, not a switch on the shape of `Axis_Direction`. |
| D5 | Jackknife | Included from the start. |
| D6 | Geometry | Periodic box only. There is no line of sight: binning is in 3D r only. |
| D7 | corr_type names | RR-normalised: `'gg'` (ξ_gg), `'g+'` (ξ_ED), `'++'` (ξ_EE), with `'both'` = gg + g+ as in the projected methods. Pair mean (÷ DD): `'ED'`, `'EE'`. `'all'` = all five. |
| D8 | Output groups | Mirror the corr_types: `3d/xi_gg`, `3d/xi_g_plus`, `3d/xi_plus_plus`, `3d/ED`, `3d/EE` (§3.7). |
| D9 | Optional keys | With 3D axes, `LOS` and `q` (and `q_density_sample`) are **optional**, and ignored if given. Projected methods still require them. |
| D10 | Method name | `measure_xi_3d`. |
| D11 | Module layout | Match the existing structure: a non-jk and a jk module, each with brute / tree / multiprocessing variants and a DD-only `_count_pairs_*` path for `'gg'`. |
| D12 | M4 timing | The ξ_ED (`'g+'`) jackknife edge term (M4) is **in the first merge**. |

## 2. Definitions

For a shape galaxy *i* with unit 3D major axis â_i, a density galaxy *j*, separation
**r**_ij = **x**_j − **x**_i, and pair weight w_ij = w_i w_j:

- **ED, pair mean** (halotools `ed_3d`, identical definition):
  ED(r) = Σ w_ij [(â_i·r̂_ij)² − 1/3] / Σ w_ij = S_ED(r) / DD(r)
- **EE, pair mean** (halotools `ee_3d`, identical definition):
  EE(r) = Σ w_ij [(â_i·â_j)² − 1/3] / Σ w_ij = S_EE(r) / DD(r)
- **RR-normalised (ξ-like)**: ξ_ED(r) = S_ED(r) / RR(r) and ξ_EE(r) = S_EE(r) / RR(r), with
  RR(r) the analytic periodic-box count for the spherical shell:
  (4π/3)(r₂³ − r₁³) (W_pos W_shape − W_overlap) / L³. This is the same `num_overlap` handling
  as today.

Properties to rely on (and test):

- **Both normalisations come from the same grids.** ξ_ED = ED · DD/RR = ED · (1 + ξ_gg), and
  likewise for EE. Producing both costs nothing extra in counting.
- **No shape–random term on the full sample.** Over a full spherical shell,
  ∫ [(â·r̂)² − 1/3] dΩ = 0, so the S_ED·R term vanishes exactly in a periodic box. EE has no
  random term at all, since random points carry no shapes. So S_ED / RR and S_EE / RR *are*
  the full estimators, as S+D / RR is for g+ in the box.
- **The sign of the axis does not matter.** Both statistics square a dot product, so â → −â
  changes nothing. The class of bug fixed in Milestone 0 of the shape-shape work cannot occur.
- **ξ_gg(r) = DD/RR − 1** is the 3D counterpart of gg. It is available on its own
  (`corr_type='gg'`, DD-only counting, no shapes) and, because DD and RR are computed anyway,
  for free alongside any shape statistic.

How the names in D7 map onto the statistics:

| corr_type | statistic | grids it needs | needs density-sample shapes |
|---|---|---|---|
| `'gg'` | ξ_gg = DD/RR − 1 | DD | no |
| `'g+'` | ξ_ED = S_ED / RR | S_ED, DD | no |
| `'++'` | ξ_EE = S_EE / RR | S_EE, DD | yes |
| `'ED'` | ED = S_ED / DD | S_ED, DD | no |
| `'EE'` | EE = S_EE / DD | S_EE, DD | yes |
| `'both'` | gg + g+ | S_ED, DD | no |
| `'all'` | all five | S_ED, S_EE, DD | yes |

`'g+'` and `'ED'` (and `'++'` and `'EE'`) count the *same* grids and differ only in the
normalisation they write out, so asking for both costs nothing. Things to state in the docs:

- In this method `'g+'` is the 3D **orientation** statistic: (â·r̂)² − 1/3 with unit axes. It
  has no ellipticity amplitude and no responsivity, unlike the projected g+.
- There is no 3D cross component, so there is no counterpart of `xi_g_cross`. `'++'` gives one
  product (ξ_EE) where the projected `'++'` gives three.

## 3. Where it goes in the code

Reused unchanged: the KD-tree query and spatial ordering, chunking, `num_overlap` and weight
sums, the multiprocessing pattern (shared memory, temp files, `Pool`), jackknife patch
assignment (`_get_jackknife_region_indices`), `_combine_jackknife_information` (it already
works on any length-`num_bins_r` vector), and the HDF5 helpers.

New or changed:

1. **Input validation** (`check_input.py`, `MeasureIABox.__init__`). `check_type_input_data`
   currently *rejects* anything but (M, 2) axes at construction time. It must accept (M, 2)
   or (M, 3), and enforce the dimension per method: projected methods raise a clear error on
   3D axes, and the 3D method raises on 2D axes. `check_density_sample_shapes` needs the same.
   With 3D axes, `LOS`, `q` and `q_density_sample` become optional (D9): `check_dict` must
   not demand them, and any given value is ignored. Projected methods keep requiring them, and
   raise a clear error if they are missing. The renamed keys are unchanged.
2. **Sample preparation** (`pair_kernel.prepare_box_samples`). A 3D branch normalises the
   (M, 3) axes (and the (N, 3) density-sample axes for EE). It does not compute `e(q)` or the
   responsivity, since neither statistic uses them.
3. **Binning** (`pair_kernel`). A new `BoxR` class: 3D separation shells, a tree on full 3D
   coordinates (`query_r_max = r_max`), one dummy second bin so the `(num_bins_r, 1)` grids
   reuse `Grids`. Note that `BoxRMuR` with one μ bin is *not* a drop-in replacement: its
   window requires `projected_len > rp_cut`, which with `rp_cut = 0` still drops pairs lying
   exactly along the LOS axis.
4. **Kernel** (`pair_kernel.accumulate`). A new shape mode (e.g. `shapes="3d"` /
   `"3d_both"`) that adds, per pair, P_ED = (â_i·r̂)² − 1/3 and, for EE,
   P_EE = (â_i·â_j)² − 1/3. Its grids are `ED_D` and `EE` (`Grids` gains fields), with
   union-deletion twins `ED_D_jk` and `EE_jk` exactly like `Splus_D_jk`. The branch must not
   change any existing path: the bit-identity matrix (`benchmarks/bitidentity_matrix.py`) has
   to stay green. Brute and tree backends both supported.
5. **Wrapper modules** (D11), mirroring `measure_m_box.py` / `measure_m_box_jk.py`:
   - `measure_3d_box.py`, class `Measure3DBox(MeasureIABase, ReadData)`:
     `_measure_xi_r_3d_box_{brute,tree,multiprocessing}` (+ `_batch`) for the shape
     statistics, and `_count_pairs_xi_r_3d_box_{brute,tree,multiprocessing}` (+ `_batch`) for
     `'gg'`.
   - `measure_3d_box_jk.py`, class `Measure3DBoxJackknife(MeasureIABase, ReadData)`: the
     same set with `_jk` in the names, taking `L_subboxes` and writing the realisations.
   - `MeasureIABox` gains both classes as bases. `measure_xi_3d` dispatches on `num_jk`,
     `num_nodes` and `temp_file_path` exactly as `measure_xi_multipoles` does.
6. **Public method** on `MeasureIABox` (D10):
   `measure_xi_3d(dataset_name, corr_type, num_jk=0, temp_file_path=None, masks=None, chunk_size=1000, jk_edge_correction=True)`
   with `corr_type` in `{'gg', 'g+', '++', 'both', 'ED', 'EE', 'all'}` (D7), validated
   against a 3D-specific tuple (it must not touch `CORR_TYPES`, which the projected methods
   use). `MeasureIALightcone` does not get it. A `PRODUCTS_3D` table maps each corr_type to
   its output groups, like `W_PRODUCTS` / `M_PRODUCTS`.
7. **Output layout** (HDF5), mirroring the corr_type names (D8):
   - `{snap}/3d/xi_gg/`: `dataset`, `dataset_DD`, `dataset_RR`, `dataset_r`
   - `{snap}/3d/xi_g_plus/`: `dataset` (S_ED / RR), `dataset_SD`, `dataset_RR`, `dataset_r`
   - `{snap}/3d/xi_plus_plus/`: `dataset` (S_EE / RR), `dataset_SS`, `dataset_RR`, `dataset_r`
   - `{snap}/3d/ED/`: `dataset` (S_ED / DD), `dataset_SD`, `dataset_DD`, `dataset_r`
   - `{snap}/3d/EE/`: `dataset` (S_EE / DD), `dataset_SS`, `dataset_DD`, `dataset_r`

   jk realisations are under `{dataset}_jk{N}/` in each group. Each group gets `_mean_N`,
   `_jackknife_N` and `_jackknife_cov_N` from `_combine_jackknife_information`, as now.

## 4. Jackknife

The existing union deletion is used: every pair counts in its shape galaxy's sub-box, and in
its density galaxy's sub-box where the two differ.

- **Pair-mean ED/EE:** realisation k is S_k / DD_k from the `_jk` grids. There are no randoms,
  so **no edge correction is needed.** This is the easy, robust half.
- **RR-normalised EE:** realisation k is S_EE,k / RR_k with RR_k the exact union RR.
  `box_jk_analytic.exact_union_rr(..., binning="rmu", bins2=[-1, 1], rp_cut=0)` gives the shell
  value directly. This is the same treatment the `++` realisations get now.
- **RR-normalised ED:** after sub-box k is removed, randoms no longer fill the shell around
  shape galaxies near the hole, so the S_ED·R term is **non-zero per realisation** even though
  it vanishes for the full sample. It is the 3D analogue of the S+R term in
  `analytic_dr_terms`. Because the full-shell integral is zero, the term reduces to
  minus the integral over the removed region:
  −n̄_R ∫_{shell ∩ sub-box k} [(â·r̂)² − 1/3] d³r = −n̄_R (â_a â_b M_ab − V/3),
  with V the volume and M_ab = ∫ r̂_a r̂_b d³r the second moments of the shell ∩ cube overlap.
  That is 7 geometric integrals per (shape galaxy near a removed sub-box, r bin), compared with
  the moment tables the r–μ code builds for the projected case. This needs a new
  geometry routine: shell ∩ axis-aligned cube, including periodic images. It is the only real
  new mathematics in the feature.

The r_max ≤ L/2 and sub-box size checks (`check_half_box`,
`check_jackknife_max_separation`) apply unchanged.

## 5. Milestones

| M | Content | Done when |
|---|---|---|
| 0 | Input and API scaffolding: (M, 2)/(M, 3) validation per method, optional `LOS` / `q` for 3D, method stub, corr types, output names | error-path tests pass; all existing tests unchanged |
| 1 | Kernel: `BoxR`, 3D shape mode, `ED_D` / `EE` and `_jk` twins, brute + tree | brute == tree (allclose); hand-built few-galaxy cases exact; bit-identity matrix green |
| 2 | Full-sample reduction and writer: pair mean, ÷ RR, ξ_gg(r); tree / brute / multiprocessing | ξ_ED = ED·DD/RR identity; mp == tree |
| 3 | Jackknife: pair-mean realisations, union RR for ξ-versions, covariance | brute-jk == tree-jk == mp-jk; Σ over realisations consistent with the full sample |
| 4 | ED edge term for the RR-normalised realisations (shell ∩ cube moments) | matches a Monte-Carlo-randoms reference per realisation; `jk_edge_correction=False` reproduces M3 |
| 5 | Validation | halotools `ed_3d` / `ee_3d` agree to float precision (same definition, periodic); isotropic axes → consistent with 0; radially aligned toy mock → known positive ED |
| 6 | Docs: `estimator_definitions.md`, `input.md`, `output_structure.md`, an example notebook, CHANGELOG | `mkdocs build --strict` clean |

M0–M3 make a usable feature with complete pair-mean jackknife. M4 completes jackknife for the
ξ-like ED. M4 is part of the first merge (D12).

## 6. Open decisions

None: every earlier open question is now settled (D7–D12, §1).

## 7. Out of scope (for now)

Amplitude-weighted variants; the full 3D shape tensor (that needs the intermediate axis
too); lightcones; per-galaxy contributions (`measure_galaxy_contributions`); ED/EE
multipoles or angular dependence; one- and two-halo decomposition (halotools has
`*_one_two_halo_decomp`, which could be a later extension).

## 8. Verification commands (each run alone)

```bash
uv run pytest -q
uv run python benchmarks/bitidentity_matrix.py compare
PYTHONPATH=. uv run pytest -q -p benchmarks.axis_audit
rm -rf .cache && uv run --group docs mkdocs build --strict
```
