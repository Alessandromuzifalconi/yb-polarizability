"""
Numbers extracted from the model curves: magic wavelengths, magic angles and their uncertainty.

The uncertainty of a quantity is the interval that holds 68% of the values obtained with the sampled sets of
lifetimes (see sampling.py), the same convention as the bands of the figures.
"""
import numpy as np

from .sampling import PERCENTILE_1SIGMA


def zero_crossings(x, y):
    """
    Values of x where y(x) crosses zero, by linear interpolation between the points of the grid.

    A sign change at a pole of y is not a zero: there |y| is largest next to the sign change, while it is smallest
    next to a true zero. This is what tells them apart, so the grid must be fine enough to resolve the poles.
    """
    x, y = np.asarray(x, dtype = float), np.asarray(y, dtype = float)
    positive = y >= 0        # a point exactly at zero counts as positive: the crossing is then found on one of its two sides
    i = np.nonzero(positive[:-1] != positive[1:])[0]
    i = i[(i >= 1) & (i <= len(y) - 3)]
    i = i[np.abs(y[i]) + np.abs(y[i + 1]) <= np.abs(y[i - 1]) + np.abs(y[i + 2])]
    return x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i])


def interval(values, perc = PERCENTILE_1SIGMA):
    """Median of the values and distance to the lower and upper edges of the interval: (median, minus, plus). NaNs are ignored."""
    values = np.asarray(values, dtype = float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan, np.nan, np.nan
    low, median, high = np.percentile(values, [100 - perc, 50, perc])
    return median, median - low, high - median


def crossing_samples(x, y_samples, nominal, window):
    """
    For every sample (row of y_samples) the zero crossing of y(x) closest to `nominal`, if there is one within
    +- window; NaN otherwise. x, nominal and window in the same units.
    """
    selection = (x >= nominal - window) & (x <= nominal + window)
    x_window = np.asarray(x)[selection]
    crossings = np.full(len(y_samples), np.nan)
    for k, y in enumerate(np.asarray(y_samples)[:, selection]):
        zeros = zero_crossings(x_window, y)
        if zeros.size:
            crossings[k] = zeros[np.argmin(np.abs(zeros - nominal))]
    return crossings


def magic_angle(alpha_ground, scalar, tensor, F, m_F):
    """
    Angle (degrees) between the linear polarization and the quantization axis for which |F, m_F> has the polarizability
    alpha_ground:  scalar + tensor (3 cos^2(theta) - 1)/2 (3 m_F^2 - F(F+1))/(F(2F-1)) = alpha_ground.
    NaN where no angle satisfies it. All the polarizabilities in the same units; arrays are allowed.
    """
    if F in (0, 1/2):
        raise ValueError('a state with F = 0 or F = 1/2 has no tensor polarizability: its polarizability cannot be tuned with the angle')
    coefficient = (3*m_F**2 - F*(F + 1)) / (F*(2*F - 1))
    with np.errstate(divide = 'ignore', invalid = 'ignore'):
        cos2 = (1 + 2*(np.asarray(alpha_ground) - scalar)/(np.asarray(tensor)*coefficient))/3
        return np.where((cos2 >= 0) & (cos2 <= 1), np.rad2deg(np.arccos(np.sqrt(np.clip(cos2, 0, 1)))), np.nan)
