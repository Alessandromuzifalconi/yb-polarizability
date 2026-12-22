"""
Uncertainty of the model predictions: the lifetimes are sampled from a multivariate normal distribution
(fit covariance for the tuned lifetimes, literature uncertainties for the others) and the model is
evaluated for every sample.
"""
import numpy as np

PERCENTILE_1SIGMA = 84.13   # the band between the 15.87th and 84.13th percentiles holds 68% of the samples


def full_lifetimes(fit):
    """All the lifetimes (ns) in the order of fit['all_lifetimes_names']: literature values, fitted values on the tuned states."""
    lifetimes = np.array(fit['all_lifetimes_values'], dtype = float)
    lifetimes[np.asarray(fit['tuned_indices'])] = fit['lifetimes_fin']
    return lifetimes


def full_covariance(fit, uncertainties = None):
    """
    Covariance matrix of all the lifetimes: fit covariance on the block of the tuned states,
    squared literature uncertainties on the rest of the diagonal.

    fit:           dictionary from fitting.load_fit
    uncertainties: {state name: uncertainty in ns} replacing the ones stored in the fit for states that are not tuned
    """
    names = list(fit['all_lifetimes_names'])
    unc = np.array(fit['all_lifetimes_unc'], dtype = float)
    for name, value in (uncertainties or {}).items():
        unc[names.index(name)] = value
    cov = np.diag(unc**2)
    tuned_indices = np.asarray(fit['tuned_indices'])
    cov[np.ix_(tuned_indices, tuned_indices)] = fit['covariance']
    return cov


def sample_lifetimes(mean, cov, n_samples = 100, seed = None):
    """
    Draw n_samples sets of lifetimes from a multivariate normal distribution: array of shape (n_samples, len(mean)).
    Sets with a negative lifetime are drawn again.

    seed: integer for a reproducible result, or a numpy.random.Generator
    """
    rng = np.random.default_rng(seed)
    samples = rng.multivariate_normal(mean, cov, size = n_samples)
    bad = np.any(samples <= 0, axis = 1)
    while bad.any():
        samples[bad] = rng.multivariate_normal(mean, cov, size = bad.sum())
        bad = np.any(samples <= 0, axis = 1)
    return samples


def get_percentile_curves(data, perc = PERCENTILE_1SIGMA):
    """Lower edge, upper edge and median of the samples along the first axis. Default: the 68% interval."""
    return np.percentile(data, 100 - perc, axis = 0), np.percentile(data, perc, axis = 0), np.percentile(data, 50, axis = 0)
