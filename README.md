# yb-polarizability

A Python package to compute the AC polarizability of the ¹S₀, ³P₁ and ¹P₁ states of ytterbium (¹⁷⁴Yb, ¹⁷¹Yb, ¹⁷³Yb) at any wavelength and polarization angle, for any hyperfine sublevel. It returns light shifts, differential polarizabilities, magic wavelengths and magic polarization angles, each with an estimate of its uncertainty.

The package implements the sum-over-states model of

> A. Muzi Falconi, R. Panza, S. Sbernardori, P. Lunt, F. Barbuio, A. Vardè, R. Forti, M. Marinelli, M. Allemand and F. Scazza,
> *Experimentally informed modeling of the ytterbium ³P₁ and ¹P₁ states polarizability*,

where the strengths of a few transitions are tuned to reproduce differential polarizabilities measured in ¹⁷⁴Yb. The tuning procedure is part of the package, so that it can be repeated when new measurements become available.

![Polarizability of the 3P1 and 1P1 states of 174Yb: tuned model, literature lifetimes and measurements](examples/overview_174Yb.png)

The figure shows the ³P₁ (left) and ¹P₁ (right) states of ¹⁷⁴Yb for π-polarized light: tuned lifetimes (solid lines, with the 68% interval), literature lifetimes (dotted lines) and measurements. For ³P₁ the change between literature and tuned lifetimes is small, a few percent on the polarizability away from the resonances. For ¹P₁, where several lifetimes are poorly known, the tuning changes the curves substantially: the magic wavelength of the m_J = 0 sublevel moves from 743 nm to 773 nm.

![Polarizability of the 3P1 and 1P1 states of 171Yb, F = 3/2: tuned model, literature lifetimes and measurements](examples/overview_171Yb.png)

The same quantities for the F = 3/2 hyperfine states of ¹⁷¹Yb. The lifetimes are tuned on ¹⁷⁴Yb only, so that the ¹⁷¹Yb measurements shown here are not used in the tuning. Both figures are produced by the first example notebook.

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
yb.alpha('1P1', 532, m_F = 0)                                 # -4.50 Hz/(W/cm^2)
yb.delta_alpha('3P1', 759.3, m_F = 0)                         # -0.549
yb.magic_wavelengths('1P1', (700, 900), m_F = 0)              # [772.67] nm
yb.magic_angle('3P1', 759.3, m_F = 0)                         # 40.1 deg
```

Conventions:

- Wavelengths are in nm, as a number or an array.
- The polarizability is returned as the light shift per unit intensity in Hz/(W/cm²), so that a negative value is an attractive potential. With `unit = 'au'` it is returned in atomic units.
- `theta` is the angle in degrees between the linear polarization and the quantization axis; `theta = 0` (default) is π-polarized light.
- The differential polarizability is relative to the ground state, Δα = (α_e − α_g)/α_g, which is the quantity measured by light-shift spectroscopy in an optical trap.

| Function | Returns |
|---|---|
| `alpha(state, wavelength_nm, isotope, F, m_F, theta)` | Polarizability of the sublevel \|F, m_F⟩ |
| `delta_alpha(state, wavelength_nm, ...)` | Differential polarizability with respect to ¹S₀ |
| `magic_wavelengths(state, (shortest, longest), ...)` | Magic wavelengths within a range, at a fixed angle |
| `magic_angle(state, wavelength_nm, ...)` | Magic polarization angle at a fixed wavelength |
| `magic_wavelengths_vs_angle(state, angles, range, ...)` | Magic wavelength at each angle, with its uncertainty |
| `components(state, wavelength_nm, isotope, F)` | Scalar, vector and tensor polarizability in atomic units |
| `with_uncertainty(function, state, ...)` | Median and 68% interval of any of the functions above |
| `transitions(state)` | Lines of the model, with lifetimes and branching ratios |
| `use_fit(state, filename)` | Use another tuning of the lifetimes in all the functions |
| `peak_intensity(power_W, waist_um)`, `hz_to_uK(frequency)` | Peak intensity of a Gaussian beam; conversion to µK |

## Examples

The notebooks in `examples/` are saved with their output and can be read directly on GitHub.

| Notebook | Content |
|---|---|
| [`01_polarizability_curves`](examples/01_polarizability_curves.ipynb) | Polarizability against wavelength at a fixed angle for ³P₁ and ¹P₁, with tuned and literature lifetimes, uncertainty bands and measured points. Trap depths and light shifts. Transitions and lifetimes of the model. |
| [`02_angle_tuning`](examples/02_angle_tuning.ipynb) | Dependence on the polarization angle, magic angles, and magic wavelength against the angle, with uncertainties. |
| [`03_lifetime_tuning_3P1`](examples/03_lifetime_tuning_3P1.ipynb) | Tuning of the ³P₁ lifetimes: constraints, choice of the lifetimes to tune, fit, and how to repeat it with other measurements. |
| [`04_lifetime_tuning_1P1`](examples/04_lifetime_tuning_1P1.ipynb) | The same for the ¹P₁ state. |

## Uncertainties

The predictions carry the uncertainty of the lifetimes they are built on. To estimate it, the lifetimes are sampled from a multivariate normal distribution (covariance of the fit for the tuned lifetimes, literature uncertainties for the others) and the model is evaluated for each set. The quoted value is the median, and the uncertainty is the interval that holds 68% of the samples:

```python
yb.with_uncertainty(yb.magic_angle, '3P1', 759.3, m_F = 0, n_samples = 500, seed = 1)
# (39.9, 0.9, 1.0): median, minus, plus, in degrees
```

For comparison, this angle has been measured to be 38.5(9)°. Note that the interval reflects the uncertainty of the lifetimes only, not the approximations of the model.

## Model and range of validity

The polarizability of each state is a sum over electric-dipole transitions: 5 for ¹S₀, 12 for ³P₁ and 23 for ¹P₁. The line strengths are obtained from the lifetimes of the upper states and from branching ratios computed in LS coupling. For ³P₁ and ¹P₁, three lifetimes each are tuned on measurements in ¹⁷⁴Yb: six values between 473 nm and 759 nm for ³P₁, four values at 532 nm and 759 nm for ¹P₁. The ¹S₀ polarizability uses literature lifetimes only, and gives a static value of 134.9 a.u., consistent with the theoretical value of 141(6) a.u.

Limitations:

- The fermionic isotopes are computed with the lifetimes tuned on ¹⁷⁴Yb.
- The model is meant for the visible and near-infrared range, away from the resonances listed by `yb.transitions`. Close to a resonance the hyperfine structure of the upper state matters, and it is included only for the ¹S₀ → ³P₁ line.
- The ³P₀ and ³P₂ states are not included.

All functions use the tuned lifetimes by default. `lifetimes = 'literature'` selects the literature values, and a dictionary such as `lifetimes = {'6s7s 3S1': 15.9}` replaces individual lifetimes (in ns), to see how a prediction depends on a given line. The lifetimes and the measurements are stored with their references in `src/yb_polarizability/data/` (`lifetimes.csv`, `measurements.csv`).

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

## Note on AI

AI tools (Anthropic Fable 5.2) have been used to check the code, generate readmes and tests as well as to reorganize it for public access. 
