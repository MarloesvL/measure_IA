# MeasureIA Documentation

Welcome to the documentation site of **MeasureIA**, a tool to measure intrinsic alignment correlation
functions in hydrodynamic simulations, for both periodic simulation boxes and lightcones.
Please feel free to contact me (m.l.vanheukelum@uu.nl) if you have any questions, or create an issue on
[GitHub](https://github.com/MarloesvL/measure_IA).

## Pages

- [Getting started](getting_started.md) — what MeasureIA does and when to use the box vs the lightcone
- [Installation](installation.md)
- **Guides**
    - [Input](input.md) — the data dictionaries expected on initialisation
    - [Usage](usage.md) — worked examples for the box and lightcone
    - [Output](output_structure.md) — the structure of the output file
    - [Per-galaxy contributions](galaxy_contributions.md) — resolving the box signal per shape galaxy
    - [Included simulations](simulations.md) — box sizes and cosmologies known to `SimInfo`
- **Concepts**
    - [Conventions](conventions.md) — the shape and sign conventions (incl. the `e1`/`e2` convention) and binning
    - [Estimator definitions](estimator_definitions.md) — the mathematics of the estimators
- **Examples**
    - [Simulation box](examples/example_MeasureIA_box.ipynb) — a full measurement on a mock box, with its output
    - [Lightcone](examples/example_MeasureIA_lightcone.ipynb) — the same for a mock lightcone with randoms
- **Validation & performance**
    - [Validation](validation.md) — cross-package validation and how to run it yourself
    - [Performance](performance.md) — what a run costs, benchmarked against the same external codes
- [Roadmap](#roadmap) — recently completed and planned developments

The example pages are the two notebooks from `examples/`, executed when this site is built, so they show a
real measurement and its plots. Each one can be downloaded from the link at the top of its page or opened in
Google Colab (badges on the [Usage](usage.md) page) to run without installing anything.

The **API Reference** (see the navigation sidebar) documents `MeasureIABox`, `MeasureIALightcone` and the
supporting classes.

## Roadmap

Recently completed:

- Projected three-point correlations in periodic boxes (`measure_3pcf`): the position–position–shape
  $\Gamma_{gg+}$ and $\zeta_{ggg}$ as multipoles in the opening angle, with analytic random terms (no random
  catalogue) and a jackknife, validated against TreeCorr and Orpheus
- 3D alignment in periodic boxes (`measure_xi_3d`): the pair means $ED(r)$, $EE(r)$ and the correlation
  functions $\xi_{gg}(r)$, $\xi_{ED}(r)$, $\xi_{EE}(r)$ of 3D major axes, with an edge-corrected jackknife,
  validated against halotools
- Shape–shape (II) correlations: `w_++`, `w_xx` and the parity-odd `w_+x`, plus the (4,4) multipole
  of `xi_++`, on box and lightcone, validated against halotools and treecorr
- Lightcone methods & cross-code validation (against halotools, treecorr and corr_pc)
- Multiprocessing support for the lightcone version (both `w` and multipoles)
- Optional responsivity factor for the shape calibration
- NumPy 2 support and testing across Python 3.10 – 3.14
- More exhaustive docstrings and internal method docs
- A 1.4x - 1.7x speed-up of the pair-counting kernel, and a benchmark suite (`benchmarks/`)
  measuring MeasureIA against halotools and treecorr

Planned developments include:

- Non-periodic versions of box methods
- e1,e2 input for box methods
- Further speed-up options: the pair loop is still pure Python/NumPy, and the benchmarks show
  the remaining time is dominated by the KDTree queries and the per-galaxy Python loop

The issues on [GitHub](https://github.com/MarloesvL/measure_IA) are also used as To Do's. Feel free to request
features or comment on those already there to let me know you would like them to have a higher priority.

## Contributions

Bug reports, feature requests and questions are all welcome as
[GitHub issues](https://github.com/MarloesvL/measure_IA/issues).

See [CONTRIBUTING.md](https://github.com/MarloesvL/measure_IA/blob/main/CONTRIBUTING.md) for what makes a
bug report easy to act on (`measureia.mocks` usually reproduces a problem without your data), how feature
requests are prioritised, and the workflow for contributing code. Pull requests that have not been
discussed in an issue beforehand will not be accepted.

Issues carry a priority label. If you would like something that is already listed, comment on it — enough
interest is a good reason to raise its priority.

## Citation

Please use the [CITATION](https://github.com/MarloesvL/measure_IA/blob/main/CITATION.cff) file to cite this package
properly. MeasureIA is archived on Zenodo under the DOI
[10.5281/zenodo.17252215](https://doi.org/10.5281/zenodo.17252215), which always resolves to the latest
released version. If you need to cite the exact version you used, take that version's own DOI from the
[Zenodo record](https://doi.org/10.5281/zenodo.17252215) instead.

## Licence
[MIT](https://choosealicense.com/licenses/mit/)