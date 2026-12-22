"""
Polarizability of the 1S0, 3P1 and 1P1 states of ytterbium in one call.

    import yb_polarizability as yb

    yb.alpha('3P1', 759.3, isotope = 171, F = 3/2, m_F = 1/2)     # Hz/(W/cm^2)
    yb.delta_alpha('3P1', 759.3, m_F = 0, theta = 38.5)           # (alpha_e - alpha_g)/alpha_g
    yb.magic_wavelengths('1P1', (700, 900), m_F = 0)              # nm
    yb.magic_angle('3P1', 759.3, m_F = 0)                         # degrees

Conventions
    wavelength_nm   wavelength of the light in nm (a number or an array)
    isotope         174, 171 or 173
    F, m_F          hyperfine sublevel. F can be omitted when the state has a single one (174Yb, and 1S0 of every isotope)
    theta           angle between the linear polarization and the quantization axis, in degrees (0: pi-polarized light).
                    With a single wavelength, theta can be an array
    chi, theta_k    ellipticity angle in radians (pi/4: circular) and angle between the wave vector and the
                    quantization axis in degrees; they only enter the vector polarizability
    lifetimes       'tuned' (default): the lifetimes of the paper, tuned on the measurements;
                    'literature': the literature lifetimes;
                    a dictionary {state name: lifetime in ns}: the tuned lifetimes with these values replaced
    unit            'Hz/(W/cm^2)' (default): light shift per unit intensity, U/h = alpha * I, negative for an attractive
                    potential; 'au': polarizability in atomic units, positive for an attractive potential

The lifetimes only concern the states coupled to 3P1 and 1P1: the 1S0 polarizability always uses the literature values.
"""
from importlib import resources

import numpy as np
import scipy.constants as const

from . import analysis, fitting, inputs, model, sampling
from . import polarizability as pollib
from . import states as yblib

STATES = ('1S0', '3P1', '1P1')
UNITS = ('Hz/(W/cm^2)', 'au')

_J = {'1S0': 0, '3P1': 1, '1P1': 1}
_FITS = {}


def tuned_fit(state):
    """
    The fit that defines the tuned lifetimes of '3P1' or '1P1': tuned lifetimes, covariance and literature values
    (see fitting.load_fit). It is the fit of the paper, unless another one was chosen with use_fit.
    """
    model._check_state(state)
    if state not in _FITS:
        with resources.as_file(resources.files(__package__).joinpath('data', f'tuned_{state}.npz')) as path:
            _FITS[state] = fitting.load_fit(path)
    return _FITS[state]


def use_fit(state, filename = None):
    """
    Use the fit saved in `filename` with fitting.save_fit as the tuned lifetimes of `state` ('3P1' or '1P1'): every
    function of this module then uses its lifetimes, and its covariance for the uncertainties, until Python is restarted.
    filename = None: back to the fit of the paper.
    """
    model._check_state(state)
    _FITS.pop(state, None)
    if filename is not None:
        fit = fitting.load_fit(filename)
        if list(fit['all_lifetimes_names']) != list(inputs.ALL_LIFETIMES[state]):
            raise ValueError(f'{filename} is not a fit of the lifetimes of the states coupled to {state}')
        _FITS[state] = fit


def hyperfine_states(state, isotope = 174):
    """The values of F of `state` in the given isotope."""
    _check_state(state)
    nuclear_spin = model._get_isotope(isotope).I
    return [float(F) for F in np.arange(abs(_J[state] - nuclear_spin), _J[state] + nuclear_spin + 1)]


def _check_state(state):
    if state not in STATES:
        raise ValueError(f'state must be one of {STATES}, got {state!r}')


def _resolve_F(state, isotope, F):
    allowed = hyperfine_states(state, isotope)
    if F is None:
        if len(allowed) > 1:
            raise ValueError(f'{state} of {isotope}Yb has several hyperfine states: give F, one of {allowed}')
        return allowed[0]
    if float(F) not in allowed:
        raise ValueError(f'F = {F} is not a hyperfine state of {state} in {isotope}Yb: choose among {allowed}')
    return float(F)


def _check_m_F(F, m_F):
    if abs(m_F) > F or (F - m_F) % 1 != 0:
        raise ValueError(f'm_F = {m_F} is not a sublevel of F = {F}')


def _lifetimes(state, lifetimes):
    """Names and values (ns) of all the lifetimes of the states coupled to `state`."""
    literature = inputs.ALL_LIFETIMES[state]
    names = list(literature)
    if isinstance(lifetimes, str) and lifetimes == 'literature':
        return names, np.array([literature[name]['lifetime'] for name in names])
    fit = tuned_fit(state)
    if list(fit['all_lifetimes_names']) != names:
        raise RuntimeError(f'the tuned lifetimes of {state} do not match lifetimes.csv')
    values = sampling.full_lifetimes(fit)
    if isinstance(lifetimes, str):
        if lifetimes != 'tuned':
            raise ValueError(f"lifetimes must be 'tuned', 'literature' or a dictionary, got {lifetimes!r}")
        return names, values
    for name, value in dict(lifetimes).items():
        if name not in names:
            raise KeyError(f'{name!r} is not a state coupled to {state}. Available: {names}')
        values[names.index(name)] = value
    return names, values


def _metres(wavelength_nm):
    return np.atleast_1d(np.asarray(wavelength_nm, dtype = float)) * 1e-9


def _like(wavelength_nm, values):
    """A number if the wavelength was a number, an array otherwise."""
    return np.asarray(values)[..., 0].item() if np.ndim(wavelength_nm) == 0 else values


def _components(state, wavelength_nm, isotope, F, lifetimes):
    """Scalar, vector and tensor polarizability in SI units, shape (3, number of wavelengths), and the value of F."""
    _check_state(state)
    x = _metres(wavelength_nm)
    if state == '1S0':
        if F is not None:
            _resolve_F(state, isotope, F)
        return model.compute_gs_components(x, isotope), 0.0   # J = 0: only the scalar polarizability is kept
    F = _resolve_F(state, isotope, F)
    names, values = _lifetimes(state, lifetimes)
    return model.compute_components(state, isotope, F, x, values, names), F


def _convert(values, unit):
    if unit == 'Hz/(W/cm^2)':
        return pollib.polarizability_si(values)
    if unit == 'au':
        return values / pollib.au
    raise ValueError(f'unit must be one of {UNITS}, got {unit!r}')


def components(state, wavelength_nm, isotope = 174, F = None, lifetimes = 'tuned'):
    """
    Scalar, vector and tensor polarizability of the hyperfine state F, in atomic units: three numbers, or an array of
    shape (3, number of wavelengths). The polarizability of a sublevel follows from them (polarizability.total_polarizability).
    """
    values, _ = _components(state, wavelength_nm, isotope, F, lifetimes)
    values = values / pollib.au
    return tuple(float(v) for v in values[:, 0]) if np.ndim(wavelength_nm) == 0 else values


def alpha(state, wavelength_nm, isotope = 174, F = None, m_F = 0, theta = 0, chi = 0, theta_k = 90,
          lifetimes = 'tuned', unit = 'Hz/(W/cm^2)'):
    """Polarizability of the sublevel |F, m_F> of `state` ('1S0', '3P1' or '1P1'). See the conventions of this module."""
    values, F = _components(state, wavelength_nm, isotope, F, lifetimes)
    if state == '1S0':
        m_F = 0
    _check_m_F(F, m_F)
    if np.ndim(wavelength_nm) == 0:
        values = values[:, 0]
    total = _convert(pollib.total_polarizability(values, F = F, m_F = m_F, chi = chi, theta_k = theta_k, theta = np.asarray(theta, dtype = float)), unit)
    return float(total) if np.ndim(total) == 0 else total


def delta_alpha(state, wavelength_nm, isotope = 174, F = None, m_F = 0, theta = 0, chi = 0, theta_k = 90,
                lifetimes = 'tuned', relative = True, unit = 'Hz/(W/cm^2)'):
    """
    Differential polarizability of the sublevel |F, m_F> of '3P1' or '1P1' with respect to the 1S0 ground state.

    relative = True (default): (alpha_e - alpha_g)/alpha_g, the quantity measured by light-shift spectroscopy and used
    in the paper. relative = False: alpha_e - alpha_g in `unit`.
    """
    model._check_state(state)
    angles = dict(theta = theta, chi = chi, theta_k = theta_k)
    excited = alpha(state, wavelength_nm, isotope, F, m_F, lifetimes = lifetimes, unit = unit, **angles)
    ground = alpha('1S0', wavelength_nm, isotope, unit = unit)
    return (excited - ground)/ground if relative else excited - ground


def magic_wavelengths(state, wavelength_range_nm, isotope = 174, F = None, m_F = 0, theta = 0, chi = 0, theta_k = 90,
                      lifetimes = 'tuned', step_nm = 0.01):
    """
    Wavelengths (nm) within wavelength_range_nm = (shortest, longest) at which the sublevel |F, m_F> of '3P1' or '1P1'
    has the polarizability of the ground state. The differential polarizability is evaluated every step_nm.
    """
    shortest, longest = wavelength_range_nm
    grid = np.arange(shortest, longest + step_nm/2, step_nm)
    difference = delta_alpha(state, grid, isotope, F, m_F, theta, chi, theta_k, lifetimes, relative = False, unit = 'au')
    return analysis.zero_crossings(grid, difference)


def magic_angle(state, wavelength_nm, isotope = 174, F = None, m_F = 0, lifetimes = 'tuned'):
    """
    Angle (degrees) between the linear polarization and the quantization axis at which the sublevel |F, m_F> of '3P1' or
    '1P1' has the polarizability of the ground state. NaN if no angle does.
    """
    model._check_state(state)
    values, F = _components(state, wavelength_nm, isotope, F, lifetimes)
    _check_m_F(F, m_F)
    ground, _ = _components('1S0', wavelength_nm, isotope, None, lifetimes)
    return _like(wavelength_nm, analysis.magic_angle(ground[0], values[0], values[2], F, m_F))


def sample(function, state, *args, n_samples = 200, seed = None, **kwargs):
    """
    Evaluate `function` (alpha, delta_alpha, magic_angle, components, ...) for n_samples sets of lifetimes drawn around
    the tuned ones: covariance of the fit for the tuned lifetimes, literature uncertainties for the others.
    Returns an array whose first axis runs over the samples. seed: integer for a reproducible result.
    """
    fit = tuned_fit(state)
    names = list(fit['all_lifetimes_names'])
    sets = sampling.sample_lifetimes(sampling.full_lifetimes(fit), sampling.full_covariance(fit), n_samples, seed)
    return np.array([function(state, *args, lifetimes = dict(zip(names, lifetimes)), **kwargs) for lifetimes in sets])


def with_uncertainty(function, state, *args, n_samples = 200, seed = None, **kwargs):
    """
    Median of `function` over the sampled lifetimes (see `sample`) and distances to the edges of the interval that
    holds 68% of the samples: (median, minus, plus). Numbers, or arrays if `function` returns an array.
    """
    low, high, median = sampling.get_percentile_curves(sample(function, state, *args, n_samples = n_samples, seed = seed, **kwargs))
    result = (median, median - low, high - median)
    return tuple(float(value) for value in result) if np.ndim(median) == 0 else result


def magic_wavelengths_with_uncertainty(state, wavelength_range_nm, isotope = 174, F = None, m_F = 0, theta = 0, chi = 0, theta_k = 90,
                                       n_samples = 200, seed = None, step_nm = 0.05, window_nm = 25):
    """
    The magic wavelengths of `magic_wavelengths` with their uncertainty: list of (median, minus, plus) in nm, one per
    magic wavelength of the tuned model. For every sampled set of lifetimes (see `sample`) the crossing closest to the
    nominal one is taken, if there is one within +- window_nm; the interval holds 68% of them.
    """
    kwargs = dict(isotope = isotope, F = F, m_F = m_F, theta = theta, chi = chi, theta_k = theta_k)
    shortest, longest = wavelength_range_nm
    grid = np.arange(shortest - window_nm, longest + window_nm + step_nm/2, step_nm)
    nominal = analysis.zero_crossings(grid, delta_alpha(state, grid, relative = False, unit = 'au', **kwargs))
    nominal = nominal[(nominal >= shortest) & (nominal <= longest)]
    samples = sample(delta_alpha, state, grid, n_samples = n_samples, seed = seed, relative = False, unit = 'au', **kwargs)
    intervals = [analysis.interval(analysis.crossing_samples(grid, samples, crossing, window_nm)) for crossing in nominal]
    return [tuple(float(value) for value in interval) for interval in intervals]


def magic_wavelengths_vs_angle(state, angles, wavelength_range_nm, isotope = 174, F = None, m_F = 0,
                               n_samples = 200, seed = None, step_nm = 0.1, window_nm = 25):
    """
    Magic wavelength of the sublevel |F, m_F> of '3P1' or '1P1' for linearly polarized light at each of the `angles`
    (degrees), with its uncertainty: three arrays (median, minus, plus) in nm, as in magic_wavelengths_with_uncertainty.
    NaN where the tuned model has no magic wavelength within wavelength_range_nm = (shortest, longest); if it has
    several, the shortest one is taken, so the range should hold a single branch of magic conditions.

    The model is evaluated once per set of lifetimes for all the angles, which is much faster than calling
    magic_wavelengths_with_uncertainty at every angle.
    """
    model._check_state(state)
    angles = np.atleast_1d(np.asarray(angles, dtype = float))
    shortest, longest = wavelength_range_nm
    grid = np.arange(shortest - window_nm, longest + window_nm + step_nm/2, step_nm)
    F = _resolve_F(state, isotope, F)
    _check_m_F(F, m_F)
    ground = alpha('1S0', grid, isotope, unit = 'au')
    nominal = components(state, grid, isotope, F)                                                  # (3, wavelengths)
    samples = np.swapaxes(sample(components, state, grid, isotope = isotope, F = F, n_samples = n_samples, seed = seed), 0, 1)
    median, minus, plus = (np.full(len(angles), np.nan) for _ in range(3))
    for k, theta in enumerate(angles):
        zeros = analysis.zero_crossings(grid, pollib.total_polarizability(nominal, F, m_F, theta = theta) - ground)
        zeros = zeros[(zeros >= shortest) & (zeros <= longest)]
        if zeros.size:
            differences = pollib.total_polarizability(samples, F, m_F, theta = theta) - ground     # (samples, wavelengths)
            median[k], minus[k], plus[k] = analysis.interval(analysis.crossing_samples(grid, differences, zeros[0], window_nm))
    return median, minus, plus


def transitions(state, isotope = 174, lifetimes = 'tuned'):
    """
    The lines included in the sum over states of `state`: list of dictionaries with the other state of the line,
    the wavelength (nm), the lifetime of the upper state (ns), the branching ratio and the decay rate (1e6/s).
    """
    _check_state(state)
    all_states = model._prepare_states(isotope)
    if state == '1S0':
        lines = yblib.initialize_gs_transitions(all_states[model._INDEX_1S0], [all_states[i] for i in model._INDEX_GS_EXCITED], print_trans = False)
    else:
        names, values = _lifetimes(state, lifetimes)
        used = model.build_lifetimes(values, names, state = state)
        initialize, index, first = {'3P1': (yblib.initialize_3P1_transitions, model._INDEX_3P1, model._FIRST_TRIPLET),
                                    '1P1': (yblib.initialize_1P1_transitions, model._INDEX_1P1, model._FIRST_SINGLET)}[state]
        lines = initialize(all_states[index], all_states[model._INDEX_1S0], all_states[first:], tune_transitions = True, lifetimes = used, print_trans = False)
    table = []
    for line in lines:
        back = line.Lambda < 0   # the line towards the ground state, seen from its upper state
        beta = 1.0 if back else yblib.compute_beta(line.GS, line.ES)
        table.append({'state': line.ES.Name, 'wavelength_nm': float(abs(line.Lambda)*1e9), 'lifetime_ns': float(line.tau*1e9),
                      'branching_ratio': float(beta), 'decay_rate_1e6_per_s': float(line.Gamma*beta*1e-6)})
    return table


def peak_intensity(power_W, waist_um):
    """Peak intensity of a Gaussian beam in W/cm^2: 2 P / (pi w^2), with the power in W and the 1/e^2 waist in micrometres."""
    return 2*power_W / (np.pi*(waist_um*1e-4)**2)


def hz_to_uK(frequency_Hz):
    """Energy h * frequency as a temperature in microkelvin."""
    return frequency_Hz*const.h/const.k*1e6
