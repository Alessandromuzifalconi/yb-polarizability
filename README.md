# yb-polarizability

A Python package to compute the AC polarizability of the Â¹Sâ‚€, Â³Pâ‚ and Â¹Pâ‚ states of ytterbium (Â¹â·â´Yb, Â¹â·Â¹Yb, Â¹â·Â³Yb) at any wavelength and polarization angle, for any hyperfine sublevel. It returns light shifts, differential polarizabilities, magic wavelengths and magic polarization angles, each with an estimate of its uncertainty.

The package implements the sum-over-states model of

> A. Muzi Falconi, R. Panza, S. Sbernardori, P. Lunt, F. Barbuio, A. VardÃ¨, R. Forti, M. Marinelli, M. Allemand and F. Scazza,
> *Experimentally informed modeling of the ytterbium Â³Pâ‚ and Â¹Pâ‚ states polarizability*,

where the strengths of a few transitions are tuned to reproduce differential polarizabilities measured in Â¹â·â´Yb. The tuning procedure is part of the package, so that it can be repeated when new measurements become available.

![Polarizability of the 3P1 state of 174Yb: tuned model, literature lifetimes and measurements](examples/overview.png)

## Installation

Python 3.10 or newer is required, with `numpy`, `scipy` and `sympy`. From the root of the repository:

```
pip install -e ".[notebooks,test]"
```

Alternatively, `conda env create -f environment.yml` creates an environment with the versions used for the paper.

## Quick start

```python
import yb_polarizability as yb

yb.alpha('1S0', 532)                                          # -11.91 Hz/(W/cm^2)
yb.alpha('3P1', 759.3, isotope = 171, F = 3/2, m_F = 1/2)     # -7.65 Hz/(W/cm^2)
yb.delta_alpha('3P1', 759.3, m_F = 0)                         # -0.549
yb.magic_wavelengths('1P1', (700, 900), m_F = 0)              # [772.67] nm
yb.magic_angle('3P1', 759.3, m_F = 0)                         # 40.1 deg
```

Conventions:

- Wavelengths are in nm, as a number or an array.
- The polarizability is returned as the light shift per unit intensity in Hz/(W/cmÂ²), so that a negative value is an attractive potential. With `unit = 'au'` it is returned in atomic units.
- `theta` is the angle in degrees between the linear polarization and the quantization axis; `theta = 0` (default) is Ï€-polarized light.
- The differential polarizability is relative to the ground state, Î”Î± = (Î±_e âˆ’ Î±_g)/Î±_g, which is the quantity measured by light-shift spectroscopy in an optical trap.

| Function | Returns |
|---|---|
| `alpha(state, wavelength_nm, isotope, F, m_F, theta)` | Polarizability of the sublevel \|F, m_FâŸ© |
| `delta_alpha(state, wavelength_nm, ...)` | Differential polarizability with respect to Â¹Sâ‚€ |
| `magic_wavelengths(state, (shortest, longest), ...)` | Magic wavelengths within a range, at a fixed angle |
| `magic_angle(state, wavelength_nm, ...)` | Magic polarization angle at a fixed wavelength |
| `magic_wavelengths_vs_angle(state, angles, range, ...)` | Magic wavelength at each angle, with its uncertainty |
| `components(state, wavelength_nm, isotope, F)` | Scalar, vector and tensor polarizability in atomic units |
| `with_uncertainty(function, state, ...)` | Median and 68% interval of any of the functions above |
| `transitions(state)` | Lines of the model, with lifetimes and branching ratios |
| `use_fit(state, filename)` | Use your own tuning of the lifetimes in all the functions |
| `peak_intensity(power_W, waist_um)`, `hz_to_uK(frequency)` | Peak intensity of a Gaussian beam; conversion to ÂµK |

## Examples

The notebooks in `examples/` are saved with their output and can be read directly on GitHub.

| Notebook | Content |
|---|---|
| [`01_polarizability_curves`](examples/01_polarizability_curves.ipynb) | Polarizability against wavelength at a fixed angle, with tuned and literature lifetimes, uncertainty bands and measured points. Trap depths and light shifts. The transitions and lifetimes behind the model. |
| [`02_angle_tuning`](examples/02_angle_tuning.ipynb) | Dependence on the polarization angle, magic angles, and magic wavelength against the angle, with uncertainties. |
| [`03_lifetime_tuning_3P1`](examples/03_lifetime_tuning_3P1.ipynb) | Step-by-step tuning of the Â³Pâ‚ lifetimes: constraints, choice of the lifetimes, fit, and how to redo it with your own measurements. |
| [`04_lifetime_tuning_1P1`](examples/04_lifetime_tuning_1P1.ipynb) | The same for the Â¹Pâ‚ state. |

## Uncertainties

The predictions carry the uncertainty of the lifetimes they are built on. To estimate it, the lifetimes are sampled from a multivariate normal distribution (covariance of the fit for the tuned lifetimes, literature uncertainties for the others) and the model is evaluated for each set. The quoted value is the median, and the uncertainty is the interval that holds 68% of the samples:

```python
yb.with_uncertainty(yb.magic_angle, '3P1', 759.3, m_F = 0, n_samples = 500, seed = 1)
# (39.9, 0.9, 1.0): median, minus, plus, in degrees
```

For comparison, this angle has been measured to be 38.5(9)Â°. Note that the interval reflects the uncertainty of the lifetimes only, not the approximations of the model.

## Model and range of validity

The polarizability of each state is a sum over electric-dipole transitions: 5 for Â¹Sâ‚€, 12 for Â³Pâ‚ and 23 for Â¹Pâ‚. The line strengths are obtained from the lifetimes of the upper states and from branching ratios computed in LS coupling. For Â³Pâ‚ and Â¹Pâ‚, three lifetimes each are tuned on measurements in Â¹â·â´Yb: six values between 473 nm and 759 nm for Â³Pâ‚, four values at 532 nm and 759 nm for Â¹Pâ‚. The Â¹Sâ‚€ polarizability uses literature lifetimes only, and gives a static value of 134.9 a.u., consistent with the theoretical value of 141(6) a.u.

A few points to keep in mind:

- The fermionic isotopes are computed with the lifetimes tuned on Â¹â·â´Yb.
- The model is meant for the visible and near-infrared range, away from the resonances listed by `yb.transitions`. Close to a resonance the hyperfine structure of the upper state matters, and it is included only for the Â¹Sâ‚€ â†’ Â³Pâ‚ line.
- The Â³Pâ‚€ and Â³Pâ‚‚ states are not included.

All functions use the tuned lifetimes by default. `lifetimes = 'literature'` selects the literature values, and a dictionary such as `lifetimes = {'6s7s 3S1': 15.9}` replaces individual lifetimes (in ns), which is a quick way to test how a prediction depends on a given line. The lifetimes and the measurements are stored with their references in `src/yb_polarizability/data/` (`lifetimes.csv`, `measurements.csv`).

## Repository contents

| Folder | Contents |
|---|---|
| `src/yb_polarizability/` | The package. `api.py` holds the functions listed above; the other modules hold the model, the tuning procedure and the uncertainty estimate. |
| `src/yb_polarizability/data/` | Lifetimes and measurements, and the tuned lifetimes with their covariance. |
| `examples/` | The four notebooks above. |
| `paper/` | Notebooks, fits, figures and numbers of the paper. |
| `tests/` | Tests of the physics, of the inputs and of the fits. |

## Reproducing the paper

The notebooks in `paper/notebooks` reproduce the tuning of the lifetimes (`01_fit_3P1`, `02_fit_1P1`), Figs. 1(c), 2, 3, 4, 6, 7(a,b) and 8 (`fig*`), and the model values quoted in the text (`paper_numbers`). Run them from their own folder, the two fits first. The lifetimes are sampled with a fixed seed, so every run gives the same result.

## Tests

```
pytest               # a few seconds
pytest --notebooks   # also executes all the notebooks (20 minutes or more)
```

## Citation and license

If you use this package, please cite the paper above; the citation metadata is in `CITATION.cff`. The code and the data are released under the MIT license (see `LICENSE`).
