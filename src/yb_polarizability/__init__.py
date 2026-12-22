"""
Sum-over-states model of the AC polarizability of the 1S0, 3P1 and 1P1 states of ytterbium, with the strengths of the
lines tuned on measured differential polarizabilities.

    import yb_polarizability as yb

    yb.alpha('3P1', 759.3, isotope = 171, F = 3/2, m_F = 1/2)     # Hz/(W/cm^2)
    yb.delta_alpha('3P1', 759.3, m_F = 0, theta = 38.5)           # (alpha_e - alpha_g)/alpha_g
    yb.magic_wavelengths('1P1', (700, 900), m_F = 0)              # nm
    yb.magic_angle('3P1', 759.3, m_F = 0)                         # degrees

The functions above are in api.py, with their conventions. The modules behind them:

    states          Yb states and E1 transitions (lifetimes, branching ratios)
    polarizability  scalar / vector / tensor polarizability of one transition, total polarizability of |F, m_F>
    inputs          literature lifetimes and the measurements used as fit constraints
    model           polarizability of 1S0, 3P1 and 1P1 for a given set of lifetimes
    fitting         least-squares tuning of the lifetimes and the single / pair / triplet scans
    sampling        uncertainty bands from sampling the lifetimes
    analysis        magic wavelengths and magic angles with their uncertainty
    plotting        drawing the measured points on a figure
"""
from . import analysis, fitting, inputs, model, plotting, polarizability, sampling, states
from .api import (alpha, components, delta_alpha, hyperfine_states, hz_to_uK, magic_angle, magic_wavelengths,
                  magic_wavelengths_vs_angle, magic_wavelengths_with_uncertainty, peak_intensity, sample, transitions, tuned_fit, use_fit, with_uncertainty)

__version__ = "0.1.0"
__all__ = ["states", "polarizability", "inputs", "model", "fitting", "sampling", "analysis", "plotting",
           "alpha", "delta_alpha", "components", "magic_wavelengths", "magic_wavelengths_with_uncertainty", "magic_wavelengths_vs_angle", "magic_angle",
           "sample", "with_uncertainty", "transitions", "tuned_fit", "use_fit", "hyperfine_states", "peak_intensity", "hz_to_uK"]
