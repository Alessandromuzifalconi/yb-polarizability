# yb-polarizability

Code and data for the paper

> A. Muzi Falconi, R. Panza, S. Sbernardori, P. Lunt, F. Barbuio, A. Vardè, R. Forti, M. Marinelli, M. Allemand and F. Scazza,
> *Experimentally informed modeling of the ytterbium ³P₁ and ¹P₁ states polarizability*.

The package computes the AC polarizability of the ¹S₀, ³P₁ and ¹P₁ states of ytterbium (¹⁷⁴Yb, ¹⁷¹Yb, ¹⁷³Yb) with a
sum-over-states model. The strengths of the transitions come from measured lifetimes; a few of them are tuned so that the
model reproduces differential polarizabilities measured in ¹⁷⁴Yb. The notebooks reproduce the fits, the figures and every
number of the model quoted in the paper.

## Installation

Python 3.10 or newer is needed. With conda:

```
conda env create -f environment.yml
conda activate yb-polarizability
```

or, in an existing environment, from the root of the repository:

```
pip install -e ".[notebooks,test]"
```

The notebooks also run without installing the package: they fall back to the `src` folder.

## Quick example

Run from the root of the repository:

```python
import numpy as np
from yb_polarizability import fitting, model
from yb_polarizability import polarizability as pollib

fit = fitting.load_fit("data/fits/fit_3P1.npz")           # tuned lifetimes of the 3P1 model
names, lifetimes = fit["tuned_names"], fit["lifetimes_fin"]   # ['6s7s 3S1', '6p2 3P0', '6p2 3P2'], in ns

wavelengths = np.array([532e-9, 759.3e-9])                # in m
u_1s0, u_mj0, u_mj1, _ = model.compute_polarizability_174("3P1", wavelengths, lifetimes, names, theta = 0)

print(u_1s0)                                              # 1S0: [-11.91  -8.57] Hz/(W/cm^2)
print(pollib.differential_polarizability(u_1s0, u_mj0))   # 3P1 m_J = 0:   [-0.003 -0.549]
print(pollib.differential_polarizability(u_1s0, u_mj1))   # 3P1 m_J = +-1: [-0.649  0.774]
```

Conventions:

- Wavelengths are in metres, lifetimes in nanoseconds, angles in degrees.
- `theta` is the angle between the linear polarization and the quantization axis (`theta = 0`: π-polarized light).
- Polarizabilities are returned in Hz/(W/cm²), as the light shift per unit intensity (negative for a trapping potential).
- The differential polarizability is relative to the ground state: (α_e − α_g)/α_g.

## Contents

| Folder | What it contains |
|---|---|
| `src/yb_polarizability/` | The package (see below). |
| `src/yb_polarizability/data/` | `lifetimes.csv`: lifetimes, uncertainties and fit bounds with their sources. `measurements.csv`: measured differential polarizabilities and magic conditions, with the ones used as fit constraints marked. |
| `notebooks/` | The two fits, one notebook per figure, and `paper_numbers.ipynb`. |
| `data/fits/` | Tuned lifetimes and their covariance, written by the fit notebooks. |
| `figures/` | Figures written by the notebooks. |
| `results/` | `paper_numbers.txt` (numbers quoted in the text) and `table_III_transitions.csv`. |
| `tests/` | Tests of the physics, of the inputs and of the fits. |

Modules of the package:

| Module | Purpose |
|---|---|
| `states` | Yb states and electric-dipole transitions (energies, lifetimes, branching ratios). |
| `polarizability` | Scalar, vector and tensor polarizability of one transition; total polarizability of a sublevel. |
| `inputs` | Reads the lifetimes and the measurements from the CSV tables. |
| `model` | Polarizability of ¹S₀, ³P₁ and ¹P₁ for a given set of lifetimes. |
| `fitting` | Least-squares tuning of the lifetimes; scans over single lifetimes, pairs and triplets. |
| `sampling` | Uncertainty bands from sampling the lifetimes. |
| `analysis` | Magic wavelengths and magic angles with their uncertainty. |
| `plotting` | Draws the measured points on a figure. |

## Reproducing the paper

Run the notebooks from the `notebooks` folder. The two fits come first: the other notebooks read their results from
`data/fits/`.

| Notebook | Output |
|---|---|
| `01_fit_3P1.ipynb` | Tuned ³P₁ lifetimes (Table I), `data/fits/fit_3P1.npz` |
| `02_fit_1P1.ipynb` | Tuned ¹P₁ lifetimes (Table II), `data/fits/fit_1P1.npz` |
| `fig1_model_and_tuning.ipynb` | Fig. 1(c) |
| `fig2_3P1_polarizability.ipynb` | Fig. 2 |
| `fig3_1P1_polarizability.ipynb` | Fig. 3 |
| `fig4_angle_tuning.ipynb` | Fig. 4 |
| `fig6_lifetime_selection.ipynb` | Fig. 6 |
| `fig7_ground_state.ipynb` | Fig. 7(a), (b) |
| `fig8_angle_wavelength_maps.ipynb` | Fig. 8 |
| `paper_numbers.ipynb` | `results/paper_numbers.txt`, `results/table_III_transitions.csv` |

Fig. 1(a, b), Fig. 5, Fig. 7(c) and Fig. 9 are not produced here.

The uncertainty bands come from random sets of lifetimes drawn with a fixed seed, so every run gives the same result.
`paper_numbers.ipynb` is the slowest notebook: about ten minutes.

## Tests

```
pytest               # physics, inputs and fits: a few seconds
pytest --notebooks   # also runs every notebook from start to end: slow (ten minutes or more)
```

## How to cite

If you use this code or the data tables, please cite the paper above. Citation metadata is in `CITATION.cff`.

## Licence

The code, the data tables and the figures in this repository are released under the MIT licence (see `LICENSE`).
