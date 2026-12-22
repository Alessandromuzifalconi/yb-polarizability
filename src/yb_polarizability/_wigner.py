"""
Wigner 6j symbols, computed by sympy and remembered.

The model needs only a few tens of different 6j symbols, but asks for them at every evaluation, and sympy computes
them exactly (slowly): without the cache they take more than 90% of the computing time. The values are unchanged.
"""
from functools import lru_cache

from sympy.physics.wigner import wigner_6j as _sympy_wigner_6j


@lru_cache(maxsize = None)
def wigner_6j(j_1, j_2, j_3, j_4, j_5, j_6):
    """Wigner 6j symbol {j_1 j_2 j_3; j_4 j_5 j_6} as an exact sympy number (see sympy.physics.wigner.wigner_6j)."""
    return _sympy_wigner_6j(j_1, j_2, j_3, j_4, j_5, j_6)
