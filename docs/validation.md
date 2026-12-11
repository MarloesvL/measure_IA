# Validation

Beyond the internal unit and analytic tests, MeasureIA's estimators are cross-validated against several
**independent, publicly available** correlation-function codes. This gives an end-to-end check that the full
pipelines — pair counting, estimators, multipole integration and jackknife covariance — agree with established
implementations, for both the box and the lightcone.

## Approach

- **Mock catalogues** (`measureia.mocks`): all comparisons run on a seeded synthetic catalogue
  with a strong, known radial-alignment signal, so ratios are meaningful in every bin. Both codes read
  byte-identical inputs.
- **Runnable scripts** (`validation/run_*.py`): one per comparison. Each always computes the MeasureIA side; if
  the external package is installed it also computes the external side and writes it to
  `validation/reference_outputs/`, otherwise it compares against the committed reference file.
- **Enforced in CI** (`tests/test_validation_references.py`): the committed reference outputs are compared against
  MeasureIA at fixed tolerances, so the cross-package agreement is checked on every test run without needing the
  external packages installed.

## What has been validated

| Comparison | External code | Quantities | Agreement |
|---|---|---|---|
| Box $w_{gg}$, $w_{g+}$ | halotools | projected $w$ | machine precision ($2\times10^{-13}$ / $4\times10^{-15}$)¹ |
| Box multipoles | corr_pc | $\xi(r,\mu)$ grid + $\tilde\xi_{gg,0}$, $\tilde\xi_{g+,2}$ | $\le5\times10^{-6}$ grid, $\sim10^{-6}$ multipoles¹ |
| Lightcone $w$ | treecorr | $w_{gg}$, $w_{g+}$ | $\lesssim2\times10^{-5}$ ($g+$; $\sim10^{-9}$ where no pair migrates), $\le0.4\%$ ($gg$)³ |
| Lightcone $w$ | corr_pc | $w_{gg}$, $w_{g+}$ | $\le0.15\%$ ($g+$), $\le0.4\%$ ($gg$) |
| Lightcone multipoles | corr_pc | $\tilde\xi_{gg,0}$, $\tilde\xi_{g+,2}$ | $\le0.2\%$ / $\le0.3\%$ |
| Box ↔ lightcone (plane-parallel) | — (self-consistency) | pair counts, $w$ | DD $<1\%$; residuals fully attributed² |
| Box jackknife (delete-one identity)⁴ | — (self-consistency) | realisations, cov | machine precision ($\le10^{-12}$) |
| Box jackknife covariance⁴ | corr_pc | $w$ + multipole cov | realisations $\le5\times10^{-5}$, std $\le5\times10^{-7}$ |
| Box jackknife edge correction | 10$\times$ random catalogue through MeasureIA | $\sigma_\mathrm{jk}$ of $w$ + multipoles | ratio 0.93–1.04 (sparse, clustered, dense; $N_\mathrm{jk}$ 8/27/64) |
| Lightcone jackknife covariance | treecorr | $w$ cov | std $\le5\times10^{-5}$ ($g+$), $\le0.6\%$ ($gg$) |
| Lightcone jackknife covariance | corr_pc | $w$ + multipole cov | realisations $\le3\times10^{-4}$ |
| Box $w_{++}$ (auto **and** cross) | halotools | projected $w_{++}$ | ratio exactly $1.0$ in every bin¹ |
| Lightcone $w_{++}$, $w_{\times\times}$ | treecorr | raw $S_+S_+$, $S_\times S_\times$ sums | $\le3.5\times10^{-3}$ / $\le7.1\times10^{-3}$³ |
| Box shape-shape jackknife | — (self-consistency) | delete-one realisations | machine precision ($\le10^{-9}$) |
| Box 3D $ED$, $EE$, $\xi_{gg}(r)$ | halotools | `ed_3d`, `ee_3d` (weighted and not), `tpcf` | machine precision ($\le6\times10^{-14}$) |
| Box 3D, known answers | — (toy catalogues) | $ED$, $EE$, $\xi_{EE}$; isotropic null with jackknife errors | within the pair noise ($4\sigma$) |
| Box 3D jackknife edge correction ($S_{ED}R_k$) | explicit random catalogue through MeasureIA | every realisation and bin | within the randoms' shot noise ($\le1.6\sigma$) |

¹ Agreement is exact up to floating point / the external code's output precision, once the responsivity
$2\mathcal{R}$ factor is accounted for (MeasureIA divides $S_+$ terms by $2\mathcal{R}$; halotools and corr_pc do
not — see [Conventions](conventions.md)).
³ The lightcone residuals against treecorr, for $g+$ and shape-shape alike, come only from the
`Rperp` versus midpoint-LOS **separation** definition. That difference moves pairs near bin edges
into a neighbouring bin, so it grows with angular separation rather than with sparseness. The
projection *direction* is not a difference at all. MeasureIA projects each shape in its own
(east, north) frame, and there its midpoint-LOS-perpendicular direction is exactly treecorr's
great-circle bearing (verified to $3\times10^{-13}$ over separations of $0.3^\circ$–$179^\circ$).
See `validation/README.md` for the derivation. Up to 0.6.0, $w_{g+}$ was projected in the
partner's frame instead, which left a $\sim10^{-6}$ residual even in bins where no pair migrates.

² The plane-parallel box↔lightcone difference is understood: analytic randoms (periodic box) versus empirical
randoms (bounded window), plus the box/lightcone estimator and responsivity differences.

⁴ With `jk_edge_correction=False`: these compare each realisation with a direct measurement on the
catalogue with the sub-box removed and analytic $RR$ over the reduced volume, which is the uncorrected
estimator (corr_pc's box jackknife works the same way). The edge correction, on by default, is validated
separately (row below and [Estimator definitions](estimator_definitions.md#box-jackknife-edge-correction)).

The lightcone comparisons also confirm the **`e1`/`e2` shear convention** and chirality documented on the
[Conventions](conventions.md) page (treecorr needs only the standard IA flip $g \to -g$). For shape-shape
no flip is needed at all: a product of two spin-2 factors is invariant under it.

$w_{\times\times}$ is validated against **treecorr only**. halotools' `ii_minus_projected` cannot serve as a
reference for it — its value depends on the sign of the orientation vectors, which carries no physical
meaning, and as of 0.9.4 it also builds the second sample's marks from the *first* sample's orientations.
`validation/README.md` documents both, along with the four alternative explanations that were tested and
ruled out.

## Running the validations yourself

The comparison scripts live in `validation/` in the repository rather than in the installed package, so start
from a clone (see [Installation](installation.md#installing-an-unreleased-version)) and install the
pip-available external packages with it:

```bash
git clone https://github.com/MarloesvL/measure_IA.git
cd measure_IA
uv sync --extra validation            # or: pip install -e ".[validation]"  -- halotools + treecorr
```

Then run the enforced cross-package checks (these use the committed reference outputs):

```bash
uv run pytest tests/test_validation_references.py
```

Or run an individual comparison script, which will use the external package if it is installed and otherwise
compare against the committed reference:

```bash
uv run python validation/run_box_halotools.py
uv run python validation/run_lightcone_treecorr.py
```

The **corr_pc** comparisons ([Singh 2021](https://ui.adsabs.harvard.edu/abs/2021MNRAS.508.1632S/abstract),
[corr_pc on GitHub](https://github.com/sukhdeep2/corr_pc)) require building the C++ code separately. The full
build recipe (including a no-MPI stub and two small patches) and the detailed per-comparison convention notes are
in [`validation/README.md`](https://github.com/MarloesvL/measure_IA/blob/main/validation/README.md) in the
repository.
