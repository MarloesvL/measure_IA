# Estimator definitions

This page contains the mathematical definitions of the estimators used in MeasureIA to measure the correlation functions
and the jackknife covariance.

Which of them a run measures is set by the `corr_type` argument of `measure_xi_w` and `measure_xi_multipoles`:
`'gg'` for clustering, `'g+'` for the shape-position correlation, `'++'` for the
[shape-shape correlations](#shape-shape-correlations), and `'all'` for every one of them. `'both'` is kept as a
synonym for $g+$ and $gg$ together, which is what it has always meant.

The alignment of full **3D** shapes in a periodic box, in bins of the 3D separation, is measured by a separate
method, `measure_xi_3d`; see [3D alignment](#3d-alignment-box).

Projected **three-point** correlations in a periodic box ($gg+$ and $ggg$) are measured by
`measure_3pcf`; see [Projected three-point correlations](#projected-three-point-correlations-box).

## Projected correlation functions

First of all, we define $w_\mathrm{gg}$ and $w_{\mathrm{g}+}$ as follows:
\begin{align}
w_\mathrm{gk}(r_p) &= \int_{-\Pi_{\text{max}}}^{\Pi_{\text{max}}} \xi_\mathrm{gk}(r_p, \Pi) \text{d}\Pi \\\\
\mathrm{with} \, \mathrm{k} &\in [\mathrm{g},+]\,.
\end{align}
Here, $\Pi_\mathrm{max}$ is the line-of-sight limit you are integrating over, given by the 'pi_max' input value in
the initialisation of a `MeasureIABox` or `MeasureIALightcone` object.

The Landy-Szalay estimator $\xi_\mathrm{gg}$ is defined as follows:
\begin{align}
\xi_{gg} (r_p,\Pi) &= \frac{DD-2DR+RR}{RR}
\end{align}
where $DD$, $RR$ and $DR$ denote the number of object pairs found in an $(r_p,\Pi)$ bin in the data ($DD$),
random data ($RR$) or between the two ($DR$) and are defined as
\begin{align}
DD &= \sum_{\{i,j\}}^{(r_\mathrm{p},\Pi)} w_i w_j \,.
\end{align}
Both $w_i$ and $w_j$ denote the weights of objects in pair ${i,j}$, which are both set to $1$ if not provided.
The weights can be provided using the 'weight' and 'weight_shape_sample' keys in the data dictionary upon
initialisation.

Because the pair counts are weighted, each one is normalised by the product of the two samples' **weight
sums**, $W = \sum_i w_i$, rather than by their sizes $N$ — the convention of pycorr, TreeCorr and Corrfunc.
Every estimator is therefore invariant under a constant rescaling of any sample's weights, so the weights
need no particular normalisation; for unit weights $W = N$ and nothing changes. (Before this was fixed, the
counts were divided by $N_a N_b$, which is only right when $\langle w \rangle = 1$ for every sample.)

In the **box**, the $RR$ term is calculated analytically from the number of *available* pairs and the
simulation volume. That count is

\begin{align}
N_\mathrm{pairs} &= W_\mathrm{position} W_\mathrm{shape} - W_\mathrm{overlap}
\end{align}

(halved for an auto-correlation), where $W_\mathrm{overlap} = \sum w_\mathrm{position}\, w_\mathrm{shape}$
runs over the objects present in **both** samples. The subtraction is there because a shape galaxy cannot
pair with itself: such a pair has zero separation and is dropped by the pair loop, whose window starts at
$r_\mathrm{min}>0$. There is exactly one self-pair per shared object, carrying the product of that object's
two weights. The rest of this section is written for unit weights, where $W_\mathrm{overlap}$ is simply the
number of shared objects $N_\mathrm{overlap}$.

This subsumes the two conventions in common use. For genuinely independent samples
$N_\mathrm{overlap}=0$ and the count is the plain product $N_\mathrm{position}N_\mathrm{shape}$; when the
shape sample is drawn *from* the position sample — the usual intrinsic-alignment setup — every shape object
is shared, $N_\mathrm{overlap}=N_\mathrm{shape}$, and the count becomes
$N_\mathrm{shape}(N_\mathrm{position}-1)$.

MeasureIA **measures** the overlap from the coordinates rather than assuming it, so the right convention is
used without the user having to declare anything, and partial overlap is handled correctly too. It can be
overridden with the `num_overlap` argument of `MeasureIABox` when you need a specific convention: passing
`0` reproduces what external codes such as halotools and corr_pc do, which is to treat the two samples as
independent regardless of whether they overlap. The cross-code validation runs pass `num_overlap=0` for
exactly that reason. The difference is a uniform factor $N/(N-1)$, negligible for a measured signal but
worth being explicit about.

The lightcone applies the same rule through its `num_samples["D_S"]` term, so both geometries agree on what
"the same object in both samples" means. As $DR$ is expected to be equal to $RR$ in simulations, the equation for $\xi_\mathrm{gg}$
reduces to $\xi_\mathrm{gg}=DD/RR-1$ (in the full box; for jackknife realisations see
[Box jackknife: edge correction](#box-jackknife-edge-correction)). (For the **lightcone**, $RR$ and the $DR$ terms are counted from explicit
random catalogues instead — see [Lightcone estimators](#lightcone-estimators) below.)

The Landy-Szalay estimator $\xi_{\mathrm{g}+}$ is defined as:
\begin{align}
\xi_{g,+}(r_\mathrm{p},\Pi) &= \frac{S_+D - S_+R}{RR} \\
\end{align}
For $\xi_{g+}$, the $S_+R$ term is negligible in simulations (in the full box; not in a jackknife realisation,
see [Box jackknife: edge correction](#box-jackknife-edge-correction)), reducing the equation for $\xi_{g+}$ to $\xi_{g+}=S_+D/RR$,
where we define $S_+D$ as follows
\begin{align}
S_+D &= \sum_{\{i,j\}}^{(r_\mathrm{p},\Pi)} w_i w_j \frac{e_{+}(j|i)}{2\mathcal{R}}
\end{align}
The responsivity factor, $\mathcal{R}$, is the weighted average
$\mathcal{R}=\frac{\sum_i w_i\left(1-\epsilon_i^2/2\right)}{\sum_i w_i} = 1-\langle \epsilon^2 \rangle/2$,
with $\epsilon=\frac{1-q^2}{1+q^2}$, the distortion, by default.
The responsivity correction can be switched off with the `responsivity` argument of the measurement methods, in
which case $\mathcal{R}=0.5$ (so $2\mathcal{R}=1$ and no calibration is applied) — appropriate when the input
shapes are already calibrated shears. See the [Conventions](conventions.md) page for more on the shape definitions.
The definition of $\epsilon$ can be changed between 'distortion' and 'ellipticity' ($\epsilon=\frac{1-q}{1+q}$) using
the 'ellipticity' input to 'distortion' or 'ellipticity' when calling the measure_xi_w or measure_xi_multipoles methods
of the MeasureIABox class.
Furthermore, the $+$ and $\times$ components of the ellipticities are measured using:
\begin{align}
(e_{+},e_{\times}) &= \epsilon[\cos(2\phi),\sin(2\phi)]
\end{align}
where $\phi$ denotes the angle between the projected separation vector ($r_\mathrm{p}$) and the semi-major axis
direction of the object for each position-shape object pair.

Once measured in $(r_\mathrm{p},\Pi)$ bins, the estimators $\xi_{gg}$ and $\xi_{g+}$ are integrated over $\Pi$ to obtain
the projected correlation functions following the equations at the top of this Section.
This box case (analytic $RR$) is the default; the lightcone estimators with explicit randoms are described next.
Information on how the output is saved can be found on the [Output file structure](output_structure.md) page.

## Lightcone estimators

For lightcone data (`MeasureIALightcone`) the same projected correlation functions and multipoles are measured,
but the random terms are counted from explicit **random catalogues** rather than computed analytically. Comoving
distances are obtained from the redshifts using the chosen cosmology (see the `cosmology` argument), and the pair
counts $DD$, $S_+D$, $S_+R$, $RR$, $RD$, $SR$ are each normalised by the number of possible pairs in the
corresponding samples.

Two estimator definitions are available through the `IA_estimator` argument, differing in how the $g+$ signal is
normalised:

**`'galaxies'`** — the standard Landy–Szalay form, normalised by the random–random pairs:
\begin{align}
\xi_{gg}(r_p,\Pi) &= \frac{DD - RD - SR}{RR} + 1\,, \\\\
\xi_{g+}(r_p,\Pi) &= \frac{S_+D - S_+R}{RR}\,.
\end{align}

**`'clusters'`** — for cluster/halo shape samples, the $g+$ signal is instead normalised by the clustering pair
counts:
\begin{align}
\xi_{gg}(r_p,\Pi) &= \frac{DD - RD - SR}{RR} + 1\,, \\\\
\xi_{g+}(r_p,\Pi) &= \frac{S_+D}{DD} - \frac{S_+R}{SR}\,.
\end{align}

Here $RD$ and $SR$ are the density–random and shape–random cross pair counts, and $S_+D$/$S_+R$ use the same
$e_+$ (and responsivity) definition as above — note that for the lightcone the `responsivity` correction defaults
to off, since `e1`/`e2` are assumed to be already-calibrated shears (see the [Conventions](conventions.md) page).
In both cases MeasureIA also outputs a **parity null test**, $\xi_{g\times}$, built from the cross component
$e_\times$ in place of $e_+$ (galaxies: $(S_\times D - S_\times R)/RR$; clusters: $S_\times D/DD - S_\times R/SR$),
which is expected to be consistent with zero. The $\xi$ grids are then integrated over $\Pi$ (or $\mu_r$ for the
multipoles) exactly as in the box case.

## Shape-shape correlations

Setting `corr_type='++'` correlates the shapes of **both** samples, giving the intrinsic–intrinsic
(II) signal. Because a shape–shape product has two spin-2 factors, it yields three quantities at
once rather than one:

\begin{align}
S_+S_+ &= \sum_{\{i,j\}}^{(r_\mathrm{p},\Pi)} w_i w_j
          \frac{e_{+}(j|i)}{2\mathcal{R}_j}\frac{e_{+}(i|j)}{2\mathcal{R}_i}\,, \\\\
S_\times S_\times &= \sum_{\{i,j\}}^{(r_\mathrm{p},\Pi)} w_i w_j
          \frac{e_{\times}(j|i)}{2\mathcal{R}_j}\frac{e_{\times}(i|j)}{2\mathcal{R}_i}\,, \\\\
S_+S_\times &= \tfrac{1}{2}\sum_{\{i,j\}}^{(r_\mathrm{p},\Pi)} w_i w_j
          \left[\frac{e_{+}(j|i)}{2\mathcal{R}_j}\frac{e_{\times}(i|j)}{2\mathcal{R}_i}
              + \frac{e_{\times}(j|i)}{2\mathcal{R}_j}\frac{e_{+}(i|j)}{2\mathcal{R}_i}\right]\,,
\end{align}

with $e_+$ and $e_\times$ exactly as defined above, each galaxy projected about the separation
direction of the pair. Note the **two** responsivity factors, one per sample: the density and shape
samples generally have different shape-noise properties, so each gets its own
$\mathcal{R}$ computed over its own weights. In the auto case (the same catalogue in both slots)
these coincide and the factor reduces to $(2\mathcal{R})^2$.

$S_+S_\times$ is symmetrised so that it cannot depend on which catalogue a galaxy was placed in; it
is the parity-odd null, the shape–shape analogue of $\xi_{g\times}$, and is expected to be
consistent with zero.

The estimators divide by the same random pairs as $\xi_{g+}$, since they count the same pairs:

\begin{align}
\xi_{++}(r_\mathrm{p},\Pi) &= \frac{S_+S_+}{RR}\,, &
\xi_{\times\times}(r_\mathrm{p},\Pi) &= \frac{S_\times S_\times}{RR}\,, &
\xi_{+\times}(r_\mathrm{p},\Pi) &= \frac{S_+S_\times}{RR}\,,
\end{align}

and are integrated over $\Pi$ to give $w_{++}$, $w_{\times\times}$ and $w_{+\times}$ exactly as for
$w_{g+}$. There is **no $S_+R$ analogue to subtract**: random catalogues carry no shapes, so no
shape–shape term can be built from them. For the same reason `IA_estimator='clusters'` is *not*
defined for `'++'` and raises — that estimator normalises by the clustering counts, and no published
form exists for shape–shape.

An ordinary $g+$ measurement only needs shapes on the shape sample. A shape–shape correlation needs
them on both members of a pair, so the density sample must carry its own, supplied through
`Axis_Direction_density_sample`/`q_density_sample` (box) or `e1_density_sample`/`e2_density_sample`
(lightcone) — see the [Input](input.md) page. Passing the same catalogue in both slots gives the II
auto-correlation; passing two different ones gives a genuine cross correlation. Requesting `'++'`
without these keys raises before any pair counting.

`corr_type='all'` measures $g+$, $gg$ and $++$ together. For backwards compatibility `'both'` keeps
its original meaning of $g+$ and $gg$ only.

## 3D alignment (box)

`MeasureIABox.measure_xi_3d` measures how the **3D** major axes of galaxies align, in bins of the 3D separation
$r$. Each bin is a whole spherical shell: there is no line of sight and nothing is projected. It needs 3D unit
major-axis vectors $\hat a$ (an $(M, 3)$ `Axis_Direction`, see [Input](input.md#3d-alignment-box)); the axis ratio
is not used. For a shape galaxy $i$ and a density galaxy $j$ at separation $\mathbf{r}_{ij}$, with unit vector
$\hat r_{ij}$, the pair sums are

\begin{align}
S_{ED}D(r) &= \sum_{\{i,j\}}^{r} w_i w_j \left[(\hat a_i\cdot\hat r_{ij})^2 - \tfrac{1}{3}\right], \\\\
S_{EE}S(r) &= \sum_{\{i,j\}}^{r} w_i w_j \left[(\hat a_i\cdot\hat a_j)^2 - \tfrac{1}{3}\right],
\end{align}

the second with the density sample's own axes $\hat a_j$. $1/3$ is the mean of $(\hat a\cdot\hat n)^2$ over
random directions, so both vanish for random orientations; per pair they lie between $-1/3$ and $2/3$. The sign
of $\hat a$ does not matter.

Two normalisations are available. The **pair means** are the definitions of halotools `ed_3d` and `ee_3d` (the two
agree to machine precision, see [Validation](validation.md)):

\begin{align}
ED(r) &= \frac{S_{ED}D}{DD}\,, & EE(r) &= \frac{S_{EE}S}{DD}\,.
\end{align}

The **correlation functions** divide by the analytic random pairs of the shell instead,
$RR(r) = N_\mathrm{pairs}\,\tfrac{4\pi}{3}(r_2^3 - r_1^3)/V$, as $\xi_{g+}$ does in the box:

\begin{align}
\xi_{gg}(r) &= \frac{DD}{RR} - 1\,, & \xi_{ED}(r) &= \frac{S_{ED}D}{RR}\,, & \xi_{EE}(r) &= \frac{S_{EE}S}{RR}\,.
\end{align}

Both normalisations come from the same pair sums, so $\xi_{ED} = ED\,(1+\xi_{gg})$ and
$\xi_{EE} = EE\,(1+\xi_{gg})$. No random term is subtracted. Over a whole spherical shell
$(\hat a\cdot\hat r)^2 - 1/3$ integrates to zero, so in a periodic box the $S_{ED}R$ term vanishes exactly, and
random points carry no shape, so $\xi_{EE}$ has no random term at all. (In a jackknife realisation the first no
longer holds; see [below](#3d-statistics).)

`corr_type` selects the statistics. In this method `'g+'` and `'++'` name the 3D $\xi_{ED}$ and $\xi_{EE}$, which
carry no ellipticity amplitude and no responsivity, unlike the projected $\xi_{g+}$ and $\xi_{++}$:

| `corr_type` | measures |
|---|---|
| `'gg'` | $\xi_{gg}(r)$ |
| `'g+'` | $\xi_{ED}(r)$ |
| `'++'` | $\xi_{EE}(r)$ |
| `'both'` | $\xi_{ED}(r)$ and $\xi_{gg}(r)$ |
| `'ED'` | $ED(r)$ |
| `'EE'` | $EE(r)$ |
| `'all'` | all five |

`'++'`, `'EE'` and `'all'` need 3D axes on the density sample as well (`Axis_Direction_density_sample`).

## Projected three-point correlations (box)

`MeasureIABox.measure_3pcf` measures projected three-point correlation functions (3PCFs) in a periodic box, as
multipoles in the opening angle of the triangle. It uses the analytic random terms of a uniform box, so no
random catalogue is needed.

### Triangles

Each triangle has a **vertex** galaxy $i$ and two **leg** galaxies $j$ and $k$ from the position sample. The
projected separation of leg $j$ from the vertex falls in bin $r_1$, and that of leg $k$ in bin $r_2$. Each leg
lies within $|\Pi| < \Pi_\mathrm{max}$ of the vertex along the line of sight; the separation between $j$ and
$k$ is not constrained. The bins are the object's own: the `separation_limits`, `num_bins_r` and `binning` of
the constructor, and `pi_max`. `num_bins_pi` is not used.

$\varphi_j$ is the position angle of the projected vector from the vertex to $j$, measured counter-clockwise
in the plane of the other two axes, taken in increasing order (for `LOS` = 2, from $x$ towards $y$). The opening angle is $\theta = \varphi_k - \varphi_j$. The case
$j = k$ is excluded.

`corr_type` selects the statistics:

| `corr_type` | vertex | legs | measures |
|---|---|---|---|
| `'gg+'` | shape sample | position sample | $\Gamma(r_1, r_2, \theta)$, position–position–shape (V26's $ggI$) |
| `'ggg'` | position sample | position sample | $\zeta(r_1, r_2, \theta)$, positions only |
| `'both'` | | | both |

### The shape projection

There is no single separation vector in a triangle, so the vertex shape has to be projected on some chosen
direction. MeasureIA uses the **×-projection** of
[Porth et al. (2024)](https://arxiv.org/abs/2309.08601), as V26 does for $ggI$: the shape is projected on
the bisector of its two legs,

\begin{align}
\zeta_{jk} = \tfrac{1}{2}(\varphi_j + \varphi_k)\,.
\end{align}

With $\epsilon_i = e_i\,e^{2i\beta_i}$, where $e_i$ is the [ellipticity](conventions.md#ellipticity-definitions)
and $\beta_i$ the position angle of the projected major axis, each triangle carries

\begin{align}
\epsilon_i\,e^{-2i\zeta_{jk}} = e_+ - i\,e_\times\,,
\end{align}

with $e_+ = e\cos 2(\zeta_{jk} - \beta)$ and $e_\times = e\sin 2(\zeta_{jk}-\beta)$. These are the package's
2-point components: $e_+ > 0$ for a major axis along the bisector (radial alignment). The phase
$e^{-2i\zeta}$ is the same as TreeCorr's; see [Conventions](conventions.md#three-point-correlations) for how
this compares with V26, Porth et al. and Orpheus.

### Multipole expansion

The raw sums are expanded in $\theta$:

\begin{align}
SDD_n(r_1, r_2) &= \sum_i \sum_{j \in r_1} \sum_{k \in r_2,\,k\neq j}
w_i\,\frac{\epsilon_i}{2\mathcal{R}}\,w_j w_k\;e^{-i(\varphi_j + \varphi_k)}\,e^{-in\theta_{jk}}\,, \\\\
DDD_n(r_1, r_2) &= \sum_i \sum_{j \in r_1} \sum_{k \in r_2,\,k\neq j} w_i w_j w_k\;e^{-in\theta_{jk}}\,,
\end{align}

for $n = -n_\mathrm{max} \dots n_\mathrm{max}$, so that the triplet sum per unit $\theta$ is
$\tfrac{1}{2\pi}\sum_n X_n e^{in\theta}$. $2\mathcal{R}$ is the [responsivity](conventions.md#responsivity).

The double sum over legs factorises. With the leg sums $W_m(i, r) = \sum_{j \in r} w_j e^{im\varphi_j}$,
$SDD_n = \sum_i w_i (\epsilon_i/2\mathcal{R})\, W_{n-1}(i, r_1)\, W_{-n-1}(i, r_2)$, minus the $j = k$ term on the diagonal
$r_1 = r_2$. The cost therefore grows with the number of vertex–leg *pairs*, not triplets.

### Estimators

Following V26 (their Eq. 16), each position field enters as $\tilde D = D - R$, the data minus a uniform random
sample of the same total weight, and the triplet sum is divided by the random triplets $RRR$:

\begin{align}
\Gamma_n &= \frac{S\tilde D\tilde D_n}{RRR_0} = \frac{SDD_n - SRD_n - SDR_n + SRR_n}{RRR_0}\,, \\\\
\zeta_n &= \frac{\tilde D\tilde D\tilde D_n}{RRR_0}\,.
\end{align}

Subtracting the random terms removes the disconnected parts, which come from multiplying the mean density by
a 2-point correlation. The result is the connected 3PCF. For $\Gamma$ it is connected in the density-weighted
shape field $(1+\delta)\,\epsilon$, which is the standard IA convention. Subtracting at the level of the
estimator, rather than modelling the disconnected part, follows
[Philcox, Hou & Slepian (2021)](https://arxiv.org/abs/2108.01670) (§III.1); they give the reason that a model
"requires an accurate model of the two-point function across a large range of scales".

**Random legs.** In a uniform periodic box a random leg averages $e^{im\varphi}$ over the annulus, so
$W^R_m(i, r) = \bar n\, V_\mathrm{cyl}(r)\,\delta_{m0}$. Here $V_\mathrm{cyl}(r) = \pi(r_\mathrm{hi}^2 -
r_\mathrm{lo}^2)\cdot 2\Pi_\mathrm{max}$ and $\bar n = W_D/V$, with $W_D$ the summed position weight and $V$
the box volume. Every term with a random leg is therefore analytic and sits at a single $n$:

| term | non-zero at | value |
|---|---|---|
| $SRD$ (random first leg) | $n = +1$ | $\bar n\,V_\mathrm{cyl}(r_1)\;SD(r_2)$ |
| $SDR$ (random second leg) | $n = -1$ | $\bar n\,V_\mathrm{cyl}(r_2)\;SD(r_1)$ |
| $SRR$ | — | $0$ |
| $RRR$ | $n = 0$ | $W_S\,\bar n^2\,V_\mathrm{cyl}(r_1)V_\mathrm{cyl}(r_2)$ |

$SD(r) = \sum_i w_i (\epsilon_i/2\mathcal{R}) \sum_{k \in r} w_k e^{-2i\varphi_k}$ is a 2-point sum: the
numerator of $w_{g+}$, $S_+D - i\,S_\times D$, over the whole slab $|\Pi| < \Pi_\mathrm{max}$. $W_S$ is the
summed shape weight. Because $RRR$ has only $n = 0$, dividing by it never mixes multipoles. In the box,
Porth et al.'s mode-coupling matrix, and the edge-correction matrix of Philcox et al. (their Eqs. 13–15), are
the identity.

For $\zeta$, the terms with random legs are, likewise,
$DDR = \bar n\,V_\mathrm{cyl}(r_2)\,DD(r_1)$ and $DRD = \bar n\,V_\mathrm{cyl}(r_1)\,DD(r_2)$, both at
$n = 0$. $DD(r)$ is the weighted pair count around the vertices within the slab. A random vertex sees a
uniform density on average, so $RDR = RRD = DRR = RRR \equiv Q = W_D\,\bar n^2 V_\mathrm{cyl}(r_1)
V_\mathrm{cyl}(r_2)$. Together:

\begin{align}
\zeta_n = \frac{DDD_n - RDD_n - \delta_{n0}\,(DDR + DRD - 2Q)}{Q}\,.
\end{align}

**The random-vertex term $RDD$** is the only term that depends on the clustering of the data, and it is not
small: in clustered data it is up to a few times its Poisson value at small separations, and it has $n\neq0$
parts. It is computed analytically as well. The integral over the random vertex position factorises into a
line-of-sight overlap $(2\Pi_\mathrm{max} - |\Delta z_{jk}|)_+$ and a projected kernel that depends only on the
separation $s$ of the pair $jk$:

\begin{align}
RDD_n(r_1, r_2) &= \bar n \sum_{j\neq k} w_j w_k\, K_n^{r_1 r_2}(s_{jk})\,\big(2\Pi_\mathrm{max} -
|\Delta z_{jk}|\big)_+\,, \\\\
K_n^{ab}(s) &= \int \mathrm{d}^2u\; \mathbb{1}\big[|\mathbf u| \in a\big]\,
\mathbb{1}\big[|\mathbf u + \mathbf s| \in b\big]\; e^{\,in\,[\arg \mathbf u - \arg(\mathbf u + \mathbf s)]}\,.
\end{align}

So $RDD$ is a pair sum: no random catalogue, at the cost of a 2-point count out to $s < 2r_\mathrm{max}$ and
$|\Delta z| < 2\Pi_\mathrm{max}$.
- **The kernel table.** $K_n$ is tabulated once per binning and $n_\mathrm{max}$, by Gauss–Legendre
  quadrature, on an $s$ grid that contains every kink of the kernel ($s = |x \pm y|$ for all bin edges $x$ and
  $y$).
- **Rescaling.** The table is rescaled so that the exact identities $\int K_0\,\mathrm{d}^2s = A_a A_b$ and
  $\int K_{n\neq0}\,\mathrm{d}^2s = 0$ hold. Here $A_a$ is the area of annulus $a$.
- **The pair sum** is accumulated on the same grid with cloud-in-cell weights.
- **Memory.** The table holds $(n_\mathrm{max}+1)\,n_r^2$ values per grid point, and the grid itself grows
  with $n_r^2$, because it holds every kink. So 10 bins take 41 MB at $n_\mathrm{max}=20$, 20 bins 0.5 GB and
  40 bins 7.5 GB. A table up to 500 MB (`threept_analytic.RDD_TABLE_MAX_MB`) is built in full and kept in
  memory for later calls. A larger one is never built: the kernel is computed one bin pair at a time and
  folded straight into $RDD$, for the full sample and every jackknife realisation together. Both routes give
  the same values to rounding.
- **Accuracy.** Against explicit random vertices, $RDD$ agrees to $\le 8\times10^{-4}$ of its amplitude (see
  [Validation](validation.md)).

### Angle bins

With `num_bins_theta`, the statistic is also written on equal $\theta$ bins over $[0, 2\pi)$. Each value is
the **average of the truncated series over the bin**:

\begin{align}
X_b(r_1, r_2) = \sum_{n=-n_\mathrm{max}}^{n_\mathrm{max}} X_n\,\big\langle e^{in\theta}\big\rangle_b
= \sum_n X_n\, e^{in\theta_b}\,\mathrm{sinc}\big(n\Delta\theta/2\big)\,,
\end{align}

with $\theta_b$ the bin centre and $\Delta\theta$ the bin width. As $n_\mathrm{max}$ grows, it converges to
the ratio of the triplet sums binned directly in $\theta$; the test suite checks this against brute-force
triplets.

How this compares with other options:
- **It is not the series evaluated at the bin centre.** That is what TreeCorr's `toSAS()` returns, over
  $[0, \pi]$ only. A truncated series read at a point rings, with a kernel about $2\pi/(2n_\mathrm{max}+1)$
  wide. The bin average damps that ringing by the sinc factor.
- **When they agree.** The two agree when there are about $2n_\mathrm{max}$ bins over $2\pi$, which is
  TreeCorr's default. With fewer, wider bins the bin centre is off: for $ggg$ with 8 bins and
  $n_\mathrm{max}=20$, by 2σ of the Poisson error per bin, against 0.1σ for the bin average.
- **Choosing $n_\mathrm{max}$.** Use $n_\mathrm{max}$ well above `num_bins_theta`. Features narrower than
  about $2\pi/n_\mathrm{max}$, such as the collapsed triangles at $\theta\approx0$ on the diagonal
  $r_1 = r_2$, need a larger $n_\mathrm{max}$.

### Symmetries and null tests

A reflection of the plane maps $\theta\to-\theta$ and $\epsilon\to\epsilon^*$, and every raw multipole to its
complex conjugate. For a parity-invariant field the expected $\Gamma_n$ and $\zeta_n$ are therefore **real**.
Their imaginary parts are a parity-odd null test. $\zeta(\theta)$ is real, so in addition
$\zeta_{-n} = \zeta_n^*$ exactly.

$\Gamma(\theta)$ itself is complex. Its real part is the $+$ component. Its imaginary part is **minus** the
$\times$ component, and is odd in $\theta$.

### Limits

- **Box only, with projected shapes.** `'gg+'` needs $(M, 2)$ axes. Every statistic needs `'LOS'`.
- **The smallest bin edge must be $> 0$.** A leg at $r_p = 0$ has no position angle.
- **Box size.** `'gg+'` needs $r_\mathrm{max}, \Pi_\mathrm{max} \le L/2$. `'ggg'` needs
  $r_\mathrm{max}, \Pi_\mathrm{max} \le L/4$, because $RDD$ pairs galaxies up to $2r_\mathrm{max}$ apart in
  projection and $2\Pi_\mathrm{max}$ along the line of sight, and each pair must have only one periodic image.
- **Very small bins.** Where a bin holds only a handful of expected random triplets, the statistic carries
  little information. The analytic terms remain correct there, but its errors are far from Gaussian.

## Multipoles

For the multipole moment expansion, first introduced in [(Singh et al. 2024)](https://arxiv.org/abs/2307.02545), the
estimators $\xi_\mathrm{gg}$ and $\xi_\mathrm{g+}$, described in the previous Section, are measured in $(r,\mu_r)$ bins.
Here, $r$ refers to the 3D separation length (not the projected as in the previous Section) and $\mu_r$ is defined as:
$$\mu_r = \frac{\Pi}{r}$$ with $\Pi$, the line of sight component of the separation vector as above.
As the $(r,\mu_r)$ bins are spaced differently from the $(r_\mathrm{p},\Pi)$ bins, the $\xi_\mathrm{gg}$
and $\xi_\mathrm{g+}$ are remeasured using the `measure_xi_multipoles` method (of either `MeasureIABox` or
`MeasureIALightcone`) to ensure accuracy. The $\xi_\mathrm{gg}$ and $\xi_\mathrm{g+}$ estimators are integrated over $\mu_r$ using the associated
Legendre polynomials $L^{\ell,s_{ab}}$ to obtain the correlation functions:

$$\tilde{\xi}_\mathrm{gk}^{\ell, s_{ab}} (r) = \frac{2\ell + 1}{2}\frac{(\ell - s_{ab})!}{(\ell + s_{ab})!}\int \text{d} \mu_
{r}L^{\ell,s_{ab}}(\mu_r)\xi_\mathrm{gk}(r, \mu_{r})$$

where we can obtain the correlation between position-position and position-shape samples by filling in the
corresponding $\ell$ and $s_{ab}$ for the prefactors and associated Legendre polynomials $L^{\ell,s_{ab}}$:

$$\tilde{\xi}_\mathrm{gg}^{0,0} (r) = \frac{1}{2}\int \text{d} \mu_{r}L^{0,0}(\mu_r)\xi_\mathrm{gg}(r, \mu_{r})$$

$$\tilde{\xi}_\mathrm{g+}^{2,2} (r) = \frac{5}{48}\int \text{d} \mu_{r}L^{2,2}(\mu_r)\xi_\mathrm{g+}(r, \mu_{r}) .$$

For the **shape–shape** correlation the spin is $s_{ab}=4$ rather than 2, since two shapes enter
the correlation rather than one ([Singh et al. 2024](https://arxiv.org/abs/2307.02545)). The lowest
non-zero moment is therefore the hexadecapole:

$$\tilde{\xi}_{++}^{4,4} (r) = \frac{9}{2}\frac{0!}{8!}\int \text{d} \mu_{r}L^{4,4}(\mu_r)\xi_{++}(r, \mu_{r})\,,
\qquad L^{4,4}(\mu_r) = 105\,(1-\mu_r^2)^2 .$$

The prefactor $9/(2\cdot 8!) = 1.116\times 10^{-4}$ normalises the basis so that
$\int \text{d}\mu_r\, \text{prefactor}\times \left[L^{4,4}\right]^2 = 1$, as for the other two.

Only $\xi_{++}$ is decomposed. [Singh et al. (2024)](https://arxiv.org/abs/2307.02545) give no
convention for a $\xi_{\times\times}$ multipole, and choosing one is a modelling decision rather than
a missing number, so MeasureIA deliberately does not invent it. The $(r,\mu_r)$ grid of
$\xi_{\times\times}$ is still written to file, so you can integrate it yourself under whatever
convention you prefer.

## Covariance

The covariance is estimated using the jack-knife method. The covariance is measured by combining the measurements of
$N_\mathrm{jk}$ jackknife realisations in the following way:

\begin{align}
C_{ij} &= \frac{N_{\mathrm{jk}}-1}{N_{\mathrm{jk}}} \sum_{n=1}^{N_{\mathrm{jk}}} (\psi^n_i - \bar{\psi_i})(\psi^n_j -
\bar{\psi_j}) \\
&\mathrm{with} \ \bar{\psi_i} = \frac{1}{N_{\mathrm{jk}}} \sum_{n=1}^{N_{\mathrm{jk}}}\psi_i^n\\
&\mathrm{and} \ \psi \in [w_{gg},w_{g+},w_{++},w_{\times\times},w_{+\times},
\tilde{\xi}_{gg,0},\tilde{\xi}_{g+,2},\tilde{\xi}_{++,4},\xi_{gg}(r),\xi_{ED},\xi_{EE},ED,EE] \,.
\end{align}

For **simulation boxes**, $N_\mathrm{jk}$ is the number of sub-boxes, which is related to the box-length $L$
via $N_\mathrm{jk}=x^3$ with $L_\mathrm{sub}=L/x$ and $x$ an integer.
The jack-knife realisations are created by omitting one sub-box from the full volume at a time. In practice, the code
saves the information about each sub-box so that the correlations do not need to be remeasured $N_\mathrm{jk}$ times.
A pair is removed from realisation $k$ when either member lies in sub-box $k$. How the box realisations
are estimated is described [below](#box-jackknife-edge-correction).

For the **lightcone**, the jackknife regions are instead defined on the sky: the objects are grouped into
$N_\mathrm{jk}$ patches by k-means clustering of the random catalogue on the sphere, and one patch is
omitted at a time. The number of patches is set with the `num_jk` argument, or the patch assignment can be
supplied directly through `jk_patches`; the same delete-one covariance formula above then applies.

### Box jackknife: edge correction

In the full box, $DR=RR$ and $S_+R$ vanishes, which is why the box estimators reduce to $DD/RR-1$ and
$S_+D/RR$ (see [above](#projected-correlation-functions)). Neither holds in a jackknife realisation. The
galaxies next to the removed sub-box have lost part of their partner volume, and an analytic $RR$ does not
know which galaxies those are, so the loss is left uncancelled in $DD$ and $S_+D$. This inflates the
large-scale jackknife errors, by up to $\sim4\times$ for $w_{g+}$ and $\sim6\times$ for $w_{gg}$ at a
number density of $10^{-2}\,h^3\,\mathrm{Mpc}^{-3}$.

With `jk_edge_correction=True` (the default), each realisation $k$ therefore uses the full estimators

\begin{align}
\xi_{gg,k} &= \frac{DD_k - RD_k - SR_k + RR_k}{RR_k}\,, \\\\
\xi_{g+,k} &= \frac{S_+D_k - S_+R_k}{RR_k}\,,
\end{align}

where the random terms are those of a uniform random catalogue in the limit of infinitely many randoms. They
are volumes. Write $b$ for one $(r_p,\Pi)$ or $(r,\mu_r)$ bin, $V_b$ for its volume, $V=L^3$ for the box
volume and $V_k = V/N_\mathrm{jk}$ for a sub-box. For an object at $\mathbf{x}$, $O_k(\mathbf{x};b)$ is the
volume of the bin around it that falls inside sub-box $k$ (periodically), and $Q_k(\mathbf{x};b)$ is the same
volume weighted by $\cos(2\phi)$, with $\phi$ the angle between the projected separation and the object's
semi-major axis, as in $e_+$. Per available pair,

\begin{align}
\frac{RD_k}{N_{\mathrm{pairs},k}} &= \frac{\sum_{i\notin k} w_i\,[V_b - O_k(\mathbf{x}_i;b)]}{W_{\mathrm{position},k}\,(V-V_k)}\,, \\\\
\frac{SR_k}{N_{\mathrm{pairs},k}} &= \frac{\sum_{j\notin k} w_j\,[V_b - O_k(\mathbf{x}_j;\tilde b)]}{W_{\mathrm{shape},k}\,(V-V_k)}\,, \\\\
\frac{S_+R_k}{N_{\mathrm{pairs},k}} &= -\frac{1}{2\mathcal{R}_k}\,
\frac{\sum_{j\notin k} w_j\,\epsilon_j\,Q_k(\mathbf{x}_j;\tilde b)}{W_{\mathrm{shape},k}\,(V-V_k)}\,, \\\\
\frac{RR_k}{N_{\mathrm{pairs},k}} &= \frac{V_b}{V}\,\frac{1-2v+v\,f_b}{(1-v)^2}\,,
\end{align}

with the sums over the position ($i$) and shape ($j$) samples outside sub-box $k$, and:

- $W_{\mathrm{position},k}$, $W_{\mathrm{shape},k}$ and $N_{\mathrm{pairs},k}$: the weight sums and
  available pairs of realisation $k$, defined as for the full box.
- $\mathcal{R}_k$: the responsivity of realisation $k$, as for $S_+D_k$.
- $\tilde b$: the bin with $\Pi$ (or $\mu_r$) reflected. The partner of a shape object sits at $-\mathbf{s}$.
- $v = 1/N_\mathrm{jk}$.
- $f_b$: the bin average of $\prod_{a} \max(0, L_\mathrm{sub}-|s_a|)/L_\mathrm{sub}^3$, the chance that both
  members of a pair fall in the same sub-box.

$S_+R_k$ is negative because $\cos(2\phi)$ integrates to zero over a whole bin, so what remains after the cut
is minus the part that fell inside the sub-box. Far from the removed sub-box, $O_k=Q_k=0$ and $RD_k$, $SR_k$
equal the analytic $RR$. At separations well below $L_\mathrm{sub}$, $f_b\to1$ and $RR_k$ reduces to the
previous $N_{\mathrm{pairs},k}V_b/(V-V_k)$.

In $(r_p,\Pi)$ bins, $O_k$ and $Q_k$ have an exact closed form. In $(r,\mu_r)$ bins the projected radius is
integrated numerically; this changes the jackknife errors by less than 0.1%. The terms respect `rp_cut`.
Every separation must be at most half the box ($r_{p,\mathrm{max}}$ and $\Pi_\mathrm{max}$, or
$r_\mathrm{max}$, at most $L/2$), otherwise a `ValueError` is raised.

The [shape–shape](#shape-shape-correlations) realisations have no random term in the numerator, because
random points carry no shape. With a random catalogue they are $\xi_{++,k} = S_+S_{+,k}/RR_k$ (and the same for
$\times\times$ and $+\times$), so the correction only replaces their $RR$ with the exact $RR_k$ above. With
`corr_type='++'`, the $g+$ and $gg$ realisations written as a by-product of the pair counting are not
corrected; use `'all'` to get every statistic corrected.

The full-sample measurement does not change; `jk_edge_correction=False`
reproduces the previous behaviour exactly. Against a 10$\times$ random catalogue run through MeasureIA, the
jackknife errors agree to within 0.93–1.04 for $w_{gg}$, $w_{g+}$, $\tilde{\xi}_{gg,0}$ and
$\tilde{\xi}_{g+,2}$ (`validation/box_jk_analytic_randoms.md`).

### 3D statistics

The [3D statistics](#3d-alignment-box) use the same delete-one sub-boxes and the same union deletion. The pair
means need no correction: $ED_k = S_{ED}D_k/DD_k$ and $EE_k = S_{EE}S_k/DD_k$ involve no randoms, and removing
pairs by their geometry does not bias a mean over the pairs that remain. They also do not need $r_\mathrm{max}
\le L/2$.

With `jk_edge_correction=True` (the default), the correlation functions use the full estimators

\begin{align}
\xi_{gg,k} &= \frac{DD_k - RD_k - SR_k + RR_k}{RR_k}\,, \\\\
\xi_{ED,k} &= \frac{S_{ED}D_k - S_{ED}R_k}{RR_k}\,, \\\\
\xi_{EE,k} &= \frac{S_{EE}S_k}{RR_k}\,,
\end{align}

with $RD_k$, $SR_k$ and $RR_k$ as [above](#box-jackknife-edge-correction), for a bin $b$ that is the whole
spherical shell (an $(r,\mu_r)$ bin with $\mu_r\in[-1,1]$). Around a shape galaxy next to the removed sub-box,
the retained randoms no longer fill the shell, so they no longer average $(\hat a\cdot\hat r)^2 - 1/3$ to zero.
Because the whole shell integrates to zero, what remains is minus the part inside the sub-box:

\begin{align}
\frac{S_{ED}R_k}{N_{\mathrm{pairs},k}} &= -\frac{\sum_{j\notin k} w_j\,H_k(\mathbf{x}_j;b)}{W_{\mathrm{shape},k}\,(V-V_k)}\,,
\qquad H_k(\mathbf{x};b) = \int_b \mathrm{d}^3s\;\mathbb{1}[\mathbf{x}+\mathbf{s}\in C_k]
\left[(\hat a\cdot\hat s)^2 - \tfrac{1}{3}\right].
\end{align}

$H_k$ is positive for a galaxy whose major axis points at the removed sub-box and negative for one whose axis is
perpendicular to it. Summed over galaxies it averages to zero, but it differs from realisation to realisation,
so leaving it out adds scatter to the realisations and inflates the jackknife errors. It is computed with the
same overlap machinery as the projected terms (the angle integrated exactly, the projected radius by
Gauss-Legendre quadrature): per galaxy it agrees with a Monte Carlo integral to better than $10^{-3}$ of $V_b$,
and per realisation with an explicit random catalogue counted through MeasureIA to within the randoms' own shot
noise. $\xi_{EE}$ has no random term, so for it the correction is the exact $RR_k$ alone. `jk_edge_correction=False`
uses the uncorrected $DD_k/RR_k - 1$, $S_{ED}D_k/RR_k$ and $S_{EE}S_k/RR_k$, with $RR_k$ the shell count in the
volume $V - V_k$.

### Three-point correlations

`measure_3pcf(num_jk=...)` uses the same delete-one sub-boxes:
- **Union deletion.** Realisation $k$ removes every triangle with any of its three members in sub-box $k$.
- **Its own random terms.** Each realisation uses the [analytic random terms](#projected-three-point-correlations-box)
  of the volume $V(1 - 1/N_\mathrm{jk})$ that remains, with its own weight sums $W_D$ and $W_S$ and its own
  responsivity.
- **No edge correction.** The random terms treat what remains as a uniform volume and ignore the hole that
  the deleted sub-box leaves.

!!! warning "Use the full-sample measurement as the estimate"
    Without an edge correction, each realisation is biased near the hole, and the bias does not average away
    over the realisations.
    - **The mean is biased.** The mean of the realisations, `_mean_[num_jk]`, is offset from the full-sample
      value. In the largest $ggg$ bins at $n = 0$ the offset is $32$, $9.5$ and $4.2\,\sigma_\mathrm{jk}$ at
      $N_\mathrm{jk} = 8$, $27$ and $64$; for $gg+$ it is at most $3.1$, $1.4$ and $1.2\,\sigma_\mathrm{jk}$.
    - **The spread is right on average.** Against explicit random catalogues the jackknife standard
      deviation has a median ratio of 0.96–0.99. Per entry it scatters by about $\pm20\%$, somewhat more
      than the randoms' own noise.

    So use the full-sample statistic (the dataset `[dataset_name]`) as the estimate, and `_jackknife_` and
    `_jackknife_cov_` for its errors. Keep $r_\mathrm{max}$ small compared with the sub-box size, since the
    bias grows with the fraction of triangles that touch a sub-box boundary. An edge-corrected 3PCF jackknife
    is not implemented.

The covariance of all $(2n_\mathrm{max}+1)\,n_r^2$ complex entries is usually too large to store, so only the
modes $|n| \le$ `n_cov` (default 2) get one. It is the covariance of the real vector
$[\mathrm{Re}\,X, \mathrm{Im}\,X]$ of those modes, with the usual $(N_\mathrm{jk}-1)/N_\mathrm{jk}$ factor.
Every realisation is written with all its terms, so any other covariance can be built from them. The standard
deviation `_jackknife_[num_jk]` is complex: its real part is the standard deviation of the real parts, and its
imaginary part that of the imaginary parts.

### How many patches?

The covariance is estimated from how much the signal moves when each patch is removed, so patches need
enough objects in them for that shift to be meaningful. `assign_jackknife_patches` warns when any of the
four samples (position, shape, and the two randoms samples) ends up with a patch holding fewer than ten
objects, since the resulting covariance is unreliable and individual delete-one realisations can contain
empty separation bins. The fix depends on which sample is thin: sparse *randoms* patches mean the random
catalogue is too small for this many patches, while sparse *data* patches mean the catalogue itself
cannot support them, and `num_jk` should come down.