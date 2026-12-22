"""
Experimentally informed sum-over-states model of the polarizability of the 1S0, 3P1 and 1P1 states of ytterbium.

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

__version__ = "0.1.0"
__all__ = ["states", "polarizability", "inputs", "model", "fitting", "sampling", "analysis", "plotting"]
