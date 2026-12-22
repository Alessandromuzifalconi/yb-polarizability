"""
Experimentally informed tuning of the lifetimes: least-squares fit of selected lifetimes to measured
differential polarizabilities of 174Yb, and the scans used to choose which lifetimes to tune.

Same procedure as in the fit notebooks, with the measurements given as a list of inputs.Constraint
instead of being written inside the residual function.
"""
from itertools import combinations

import numpy as np
from scipy.optimize import least_squares

from . import polarizability as pollib
from .inputs import ALL_LIFETIMES, CONSTRAINTS
from .model import compute_polarizability_174


def _defaults(state, constraints, lifetimes_dict):
    if state not in ALL_LIFETIMES:
        raise ValueError(f"state must be '3P1' or '1P1', got {state!r}")
    constraints = tuple(CONSTRAINTS[state] if constraints is None else constraints)
    lifetimes_dict = ALL_LIFETIMES[state] if lifetimes_dict is None else lifetimes_dict
    return constraints, lifetimes_dict


def model_values(params = (), tuned_names = (), *, state, constraints = None, lifetimes_dict = None):
    """Model prediction of every constraint, in the order of `constraints`. Arguments as in residual_function."""
    constraints, lifetimes_dict = _defaults(state, constraints, lifetimes_dict)
    values = np.empty(len(constraints))
    for theta in sorted({c.theta for c in constraints}):      # one model evaluation per polarization angle
        indices = [i for i, c in enumerate(constraints) if c.theta == theta]
        wavelengths = np.array([constraints[i].wavelength for i in indices]) * 1e-9
        u_1s0, u_mj0, u_mj1, _ = compute_polarizability_174(state, wavelengths, params, tuned_names, theta = theta, theta_k = 90,
                                                            lifetimes_dict = lifetimes_dict)
        for k, i in enumerate(indices):
            quantity = constraints[i].quantity
            if quantity == 'ratio':        # (U0 - U_1S0)/(U1 - U_1S0)
                values[i] = (u_mj0[k] - u_1s0[k]) / (u_mj1[k] - u_1s0[k])
            elif quantity == 'diff_mj0':
                values[i] = pollib.differential_polarizability(u_1s0[k], u_mj0[k])
            elif quantity == 'diff_mj1':
                values[i] = pollib.differential_polarizability(u_1s0[k], u_mj1[k])
            else:
                raise ValueError(f"unknown quantity {quantity!r}: use 'ratio', 'diff_mj0' or 'diff_mj1'")
    return values


def residual_function(params = (), tuned_names = (), *, state, constraints = None, lifetimes_dict = None):
    """
    (model - measurement)/uncertainty for every constraint.

    params, tuned_names: lifetimes (ns) of the tuned states and their names. Nothing tuned (default): literature lifetimes
    state:               '3P1' or '1P1'
    constraints:         list of inputs.Constraint. None: the ones of the paper for `state` (Table I or Table II)
    lifetimes_dict:      None: literature lifetimes of `state` from inputs.py
    """
    constraints, lifetimes_dict = _defaults(state, constraints, lifetimes_dict)
    model = model_values(params, tuned_names, state = state, constraints = constraints, lifetimes_dict = lifetimes_dict)
    measured = np.array([c.value for c in constraints])
    uncertainty = np.array([c.uncertainty for c in constraints])
    return (model - measured) / uncertainty


def cost(residuals):
    """Cost as defined by scipy.optimize.least_squares: half the sum of the squared residuals (chi2/2)."""
    return 0.5 * np.sum(np.asarray(residuals)**2)


def fit_lifetimes(tuned_names, *, state, constraints = None, lifetimes_dict = None, x0 = None):
    """
    Fit the lifetimes of the states in tuned_names, all the others fixed to their value in lifetimes_dict.

    Each lifetime is bounded to literature value +- its 'fit_bound' (its 'uncertainty' if no fit_bound is given), and kept positive.
    x0: starting values (ns). None: the literature values.

    Returns a dictionary:
      names, start (literature values), bound (half width of the fit bounds), fit, cost_start, cost_fit, at_bound,
      residuals_fit (pulls at the best fit), jac, singular_values, singular_values_rel (of the Jacobian for fractional changes),
      cov, std, corr:        covariance from the weighted fit, (J^T J)^-1: the residuals are already divided by the
                             measurement uncertainties. This is the covariance saved for the figures
      reduced_chi2:          chi2 / (constraints - parameters), nan if there are no degrees of freedom
      cov_scaled, std_scaled: cov * reduced_chi2, the convention used in the single / pair / triplet scans
    """
    constraints, lifetimes_dict = _defaults(state, constraints, lifetimes_dict)
    tuned_names = [tuned_names] if isinstance(tuned_names, str) else list(tuned_names)
    unknown = [n for n in tuned_names if n not in lifetimes_dict]
    if unknown:
        raise KeyError(f'{unknown} not in lifetimes_dict. Available: {list(lifetimes_dict.keys())}')
    kwargs = {'tuned_names': tuned_names, 'state': state, 'constraints': constraints, 'lifetimes_dict': lifetimes_dict}

    start = np.array([lifetimes_dict[n]['lifetime'] for n in tuned_names], dtype = float)
    bound = np.array([lifetimes_dict[n].get('fit_bound', lifetimes_dict[n]['uncertainty']) for n in tuned_names], dtype = float)
    lower, upper = np.maximum(start - bound, 1e-3), start + bound
    x0 = start if x0 is None else np.clip(np.asarray(x0, dtype = float), lower + 1e-9, upper - 1e-9)
    cost_start = cost(residual_function(start, **kwargs))

    result = least_squares(residual_function, x0 = x0, bounds = (lower, upper), method = 'trf', kwargs = kwargs)
    # On bound: active_mask misses fits that stop just inside the bound, so also check the distance to the bounds
    at_bound = (result.active_mask != 0) | (np.abs(result.x - lower) < 1e-3*bound) | (np.abs(result.x - upper) < 1e-3*bound)

    J = result.jac
    M, N = J.shape   # constraints, parameters
    cov = np.linalg.pinv(J.T @ J)
    std = np.sqrt(np.diag(cov))
    reduced_chi2 = 2 * result.cost / (M - N) if M > N else np.nan
    J_rel = J * result.x[np.newaxis, :]  # sensitivity to fractional changes: d residual / d ln(tau)
    return {'names': tuned_names, 'start': start, 'bound': bound, 'fit': result.x, 'cost_start': cost_start, 'cost_fit': result.cost,
            'at_bound': at_bound, 'residuals_fit': result.fun, 'jac': J,
            'singular_values': np.linalg.svd(J, compute_uv = False), 'singular_values_rel': np.linalg.svd(J_rel, compute_uv = False),
            'cov': cov, 'std': std, 'corr': cov / np.outer(std, std), 'reduced_chi2': reduced_chi2,
            'cov_scaled': reduced_chi2 * cov, 'std_scaled': np.sqrt(reduced_chi2) * std}


# ---------------------------------------------------------------------------------------------------
# Scans: which lifetimes should be tuned?
# ---------------------------------------------------------------------------------------------------
def _order(names, lifetimes_dict):
    """Names sorted as in lifetimes_dict: every combination has a single key."""
    return tuple(sorted(names, key = list(lifetimes_dict).index))


def scan_single(*, state, constraints = None, lifetimes_dict = None, excluded = (), verbose = True):
    """Tune one lifetime at a time. Returns {name: fit_lifetimes result}."""
    constraints, lifetimes_dict = _defaults(state, constraints, lifetimes_dict)
    results = {}
    for name in lifetimes_dict:
        if name in excluded:
            continue
        r = results[name] = fit_lifetimes([name], state = state, constraints = constraints, lifetimes_dict = lifetimes_dict)
        if verbose:
            print(f'{name:10s}: {r["start"][0]:7.2f} -> {r["fit"][0]:7.2f} ns   cost {r["cost_start"]:.4f} -> {r["cost_fit"]:.4f}'
                  f'{"   (on bound)" if r["at_bound"].any() else ""}')
    return results


def scan_pairs(*, state, constraints = None, lifetimes_dict = None, excluded = (), verbose = True):
    """Tune two lifetimes at a time, for all the pairs of lifetimes not in `excluded`. Returns {(name, name): fit_lifetimes result}."""
    constraints, lifetimes_dict = _defaults(state, constraints, lifetimes_dict)
    candidates = [n for n in lifetimes_dict if n not in excluded]
    results = {}
    for pair in combinations(candidates, 2):
        r = results[pair] = fit_lifetimes(pair, state = state, constraints = constraints, lifetimes_dict = lifetimes_dict)
        if verbose:
            print(f'{pair[0]:9s} + {pair[1]:9s}: ' + ',  '.join(f'{r["fit"][k]:6.2f}{"*" if r["at_bound"][k] else " "}' for k in range(2))
                  + f'   corr {r["corr"][0, 1]:+.2f}   cost {r["cost_start"]:.4f} -> {r["cost_fit"]:.4f}')
    return results


def triplets_from_pairs(pair_results, lifetimes_dict, n_top_pairs = 5, excluded = ()):
    """The n_top_pairs pairs with the lowest cost, each extended with every other lifetime not in `excluded`."""
    allowed = [n for n in lifetimes_dict if n not in excluded]
    ranked = sorted(pair_results, key = lambda pair: pair_results[pair]['cost_fit'])
    top_pairs = [pair for pair in ranked if all(n in allowed for n in pair)][:n_top_pairs]
    triplets = []
    for pair in top_pairs:
        for name in allowed:
            if name not in pair:
                triplet = _order(pair + (name,), lifetimes_dict)
                if triplet not in triplets:
                    triplets.append(triplet)
    return triplets


def scan_triplets(triplets, *, state, constraints = None, lifetimes_dict = None, verbose = True):
    """Tune three lifetimes at a time, for the given list of triplets. Returns {(name, name, name): fit_lifetimes result}."""
    constraints, lifetimes_dict = _defaults(state, constraints, lifetimes_dict)
    results = {}
    for triplet in triplets:
        triplet = _order(triplet, lifetimes_dict)
        if len(set(triplet)) != 3:
            raise ValueError(f'{triplet}: a triplet needs 3 different lifetimes')
        r = results[triplet] = fit_lifetimes(triplet, state = state, constraints = constraints, lifetimes_dict = lifetimes_dict)
        if verbose:
            print(' + '.join(f'{n:9s}' for n in triplet) + ':  ' + ',  '.join(f'{r["fit"][k]:6.2f}{"*" if r["at_bound"][k] else " "}' for k in range(3))
                  + f'   cost {r["cost_start"]:.4f} -> {r["cost_fit"]:.4f}')
    return results


# ---------------------------------------------------------------------------------------------------
# Saving and loading a fit (same file format as the fits used by the figures)
# ---------------------------------------------------------------------------------------------------
def save_fit(filename, result, *, state, constraints = None, lifetimes_dict = None):
    """Save a fit_lifetimes result as .npz, with the keys read by the figure notebooks."""
    constraints, lifetimes_dict = _defaults(state, constraints, lifetimes_dict)
    names = result['names']
    np.savez(
        filename,
        wavelengths_tuned_states = np.round(np.array([lifetimes_dict[n]['wavelength'] for n in names])*1e9, 1),
        lifetimes_init = result['start'],
        lifetimes_unc = result['bound'],
        lifetimes_fin = result['fit'],
        cost = result['cost_fit'],
        covariance = result['cov'],
        std = result['std'],
        correlation = result['corr'],
        tuned_names = np.array(names),
        tuned_indices = np.array([list(lifetimes_dict).index(n) for n in names]),
        at_bound = result['at_bound'],
        covariance_scaled = result['cov_scaled'],
        reduced_chi2 = result['reduced_chi2'],
        pulls = result['residuals_fit'],
        residual_wavelengths = np.array([c.wavelength for c in constraints]),
        measurements = np.array([c.value for c in constraints]),
        measurement_unc = np.array([c.uncertainty for c in constraints]),
        all_lifetimes_names = np.array(list(lifetimes_dict)),
        all_lifetimes_values = np.array([d['lifetime'] for d in lifetimes_dict.values()], dtype = float),
        all_lifetimes_unc = np.array([d['uncertainty'] for d in lifetimes_dict.values()], dtype = float),
    )


def load_fit(filename):
    """Load a saved fit as a dictionary of arrays (names as lists of str)."""
    with np.load(filename, allow_pickle = False) as data:
        fit = {key: data[key] for key in data.files}
    for key in ('tuned_names', 'all_lifetimes_names'):
        fit[key] = [str(n) for n in fit[key]]
    return fit
