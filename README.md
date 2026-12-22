# yb-polarizability

Accurate knowledge of the AC polarizability of ground and excited electronic states lies at the heart of optical trapping, cooling and imaging of alkaline-earth-like atoms, where magic and state-dependent trapping conditions are routinely employed. For ytterbium, however, polarizability values for the excited states are scattered across the literature and available only at a few selected wavelengths.

Here, we provide a Python package to compute the polarizability of the ¹S₀, ³P₁ and ¹P₁ states of ¹⁷⁴Yb, ¹⁷¹Yb and ¹⁷³Yb at arbitrary wavelength and polarization angle, for any hyperfine sublevel. The package implements the experimentally informed sum-over-states model presented in

> A. Muzi Falconi, R. Panza, S. Sbernardori, P. Lunt, F. Barbuio, A. Vardè, R. Forti, M. Marinelli, M. Allemand and F. Scazza,
> *Experimentally informed modeling of the ytterbium ³P₁ and ¹P₁ states polarizability*,

in which the strengths of a few selected transitions are tuned to reproduce differential polarizabilities measured in ¹⁷⁴Yb. Building on this model, the package returns light shifts, differential polarizabilities, magic wavelengths and magic polarization angles in a single function call, together with an estimate of their uncertainty.

![Polarizability of the 1S0, 3P1 and 1P1 states of 174Yb](examples/overview.png)

## Installation

The package requires Python 3.10 or newer, together with `numpy`, `scipy` and `sympy`. From the root of the repository:

```
pip install -e ".[notebooks,test]"
```

Alternatively, `conda env create -f environment.yml` creates an environment with the versions used for the paper.

## Computing polarizabilities

```python
import yb_polarizability as yb

yb.alpha('1S0', 532)                                          # -11.91 Hz/(W/cm^2)
yb.alpha('3P1', 759.3, isotope = 171, F = 3/2, m_F = 1/2)     # -7.65 Hz/(W/cm^2)
yb.delta_alpha('3P1', 759.3, m_F = 0)                         # -0.549
yb.magic_wavelengths('1P1', (700, 900), m_F = 0)              # [772.67] nm
yb.magic_angle('3P1', 759.3, m_F = 0)                         # 40.1 deg
```

Wavelengths are given in nm, as a number or as an array. The polarizability is returned as the light shift per unit intensity in Hz/(W/cm²), such that a negative value corresponds to an attractive potential; with `unit = 'au'` it is returned in atomic units. The angle `theta` between the linear polarization of the light and the quantization axis is expressed in degrees, with `theta = 0` (default) corresponding to π-polarized light. The differential polarizability is defined relative to the ground state, Δα = (α_e − α_g)/α_g, which is the quantity directly accessed by light-shift spectroscopy in an optical trap.

| Function | Returns |
|---|---|
| `alpha(state, wavelength_nm, isotope, F, m_F, theta)` | Polarizability of the sublevel \|F, m_F⟩ |
| `delta_alpha(state, wavelength_nm, ...)` | Differential polarizability with respect to ¹S₀ |
| `magic_wavelengths(state, (shortest, longest), ...)` | Magic wavelengths within a range, at fixed polarization angle |
| `magic_angle(state, wavelength_nm, ...)` | Magic polarization angle at fixed wavelength |
| `components(state, wavelength_nm, isotope, F)` | Scalar, vector and tensor polarizability in atomic units |
| `with_uncertainty(function, state, ...)` | Median and 68% interval of any of the functions above |
| `magic_wavelengths_with_uncertainty(state, range, ...)` | Magic wavelengths with their 68% interval |
| `transitions(state)` | Lines included in the sum over states, with lifetimes and branching ratios |
| `peak_intensity(power_W, waist_um)`, `hz_to_uK(frequency)` | Peak intensity of a Gaussian beam, and conversion to µK |

The notebook [`examples/getting_started.ipynb`](examples/getting_started.ipynb) goes through all of these functions, including the calculation of trap depths and transition light shifts for a given beam.

## Uncertainties

The predictions of the model inherit the uncertainty of the lifetimes on which it is built. To quantify it, we sample the lifetimes from a multivariate normal distribution, using the covariance matrix of the fit for the tuned lifetimes and the literature uncertainties for the others, and we evaluate the model for each set. The quoted value is the median, and the uncertainty is the interval containing 68% of the samples:

```python
yb.with_uncertainty(yb.magic_angle, '3P1', 759.3, m_F = 0, n_samples = 500, seed = 1)
# (39.9, 0.9, 1.0): median, minus, plus, in degrees
```

This interval only accounts for the uncertainty of the lifetimes, and not for the approximations of the model itself. For comparison, the magic angle of the ¹⁷⁴Yb ¹S₀ → ³P₁ (m_J = 0) transition at 759.3 nm has been measured to be 38.5(9)°.

## Model and range of validity

The polarizability of each state is computed as a sum over electric-dipole transitions: 5 for ¹S₀, 12 for ³P₁ and 23 for ¹P₁. The reduced matrix elements are obtained from the lifetimes of the upper states and from branching ratios evaluated in LS coupling. For ³P₁ and ¹P₁, three lifetimes each are tuned to reproduce differential polarizabilities measured in ¹⁷⁴Yb, namely six values between 473 nm and 759 nm for ³P₁, and four values at 532 nm and 759 nm for ¹P₁. The ¹S₀ polarizability relies on literature lifetimes only, yielding a static value of 134.9 a.u., consistent with the theoretical value of 141(6) a.u.

The fermionic isotopes are described with the same tuned lifetimes as ¹⁷⁴Yb. The model is intended for the visible and near-infrared range, far from the resonances listed by `yb.transitions`; close to a resonance, the hyperfine structure of the upper states, which is included only for the ¹S₀ → ³P₁ line, becomes relevant. The ³P₀ and ³P₂ states are currently not included.

By default all functions use the tuned lifetimes. Passing `lifetimes = 'literature'` selects the literature values instead, while a dictionary such as `lifetimes = {'6s7s 3S1': 15.9}` replaces individual lifetimes (in ns), which is a simple way to test the sensitivity of a prediction to a given transition. The lifetimes and the measurements are stored as tables in `src/yb_polarizability/data/`, so that new measurements can be added and the tuning repeated with `paper/notebooks/01_fit_3P1.ipynb` and `02_fit_1P1.ipynb`.

## Repository contents

| Folder | Contents |
|---|---|
| `src/yb_polarizability/` | The package. `api.py` contains the functions listed above; `states.py`, `polarizability.py`, `model.py`, `fitting.py`, `sampling.py` and `analysis.py` contain the model, the tuning procedure and the uncertainty estimate. |
| `src/yb_polarizability/data/` | Lifetimes and measurements with their references (`lifetimes.csv`, `measurements.csv`), and the tuned lifetimes with their covariance (`tuned_3P1.npz`, `tuned_1P1.npz`). |
| `examples/` | Introductory notebook. |
| `paper/` | Notebooks, fits, figures and numbers of the paper. |
| `tests/` | Tests of the physics, of the inputs and of the fits. |

## Reproducing the results of the paper

The notebooks in `paper/notebooks` reproduce the tuning of the lifetimes (`01_fit_3P1.ipynb`, `02_fit_1P1.ipynb`), Figs. 1(c), 2, 3, 4, 6, 7(a,b) and 8 (`fig*.ipynb`), and all the model values quoted in the text (`paper_numbers.ipynb`). They are run from their own folder, the two fits first, and write their output to `paper/data/fits`, `paper/figures` and `paper/results`. The lifetimes are sampled with a fixed seed, so that every run gives the same result.

## Tests

```
pytest               # a few seconds
pytest --notebooks   # also executes all the notebooks of the paper (ten minutes or more)
```

## Citation and license

If you use this package, please cite the paper above; the citation metadata is in `CITATION.cff`. The code and the data are released under the MIT license (see `LICENSE`).
