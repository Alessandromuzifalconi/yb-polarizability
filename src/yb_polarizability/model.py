"""
Sum-over-states polarizability of the 1S0, 3P1 and 1P1 states of ytterbium.

These are the helper functions that were repeated in every fit and figure notebook
(build_lifetimes, compute_gs_polarizability, compute_polarizability_174, compute_components_...),
written once. Differences with the notebook versions:
  - the wavelengths `x` have no default value and must always be given;
  - the excited state ('3P1' or '1P1') is an argument instead of being fixed by the notebook;
  - tune_transitions is True by default, so that lifetimes given in `params` are never silently ignored.
"""
import copy

import numpy as np

from . import polarizability as pollib
from . import states as yblib
from .inputs import ALL_LIFETIMES

ISOTOPES = {174: yblib.Yb_174, 171: yblib.Yb_171, 173: yblib.Yb_173}

# Position of the states in the list returned by states.initialize_Yb_states(include_clock = True)
_INDEX_1S0, _INDEX_1P1, _INDEX_3P1 = 0, 1, 2
_INDEX_GS_EXCITED = [1, 2, 5, 6, 7]      # 1P1, 3P1, core state, 6s7p 1P1, 6s8p 1P1
_FIRST_TRIPLET, _FIRST_SINGLET = 8, 20   # states coupled to 3P1: [8:], states coupled to 1P1: [20:]


def _get_isotope(isotope):
    """Accept 174 / 171 / 173 or a states.Yb object."""
    if isinstance(isotope, yblib.Yb):
        return isotope
    if isotope not in ISOTOPES:
        raise ValueError(f'isotope must be one of {list(ISOTOPES)} or a states.Yb object, got {isotope}')
    return ISOTOPES[isotope]


def _check_state(state):
    if state not in ALL_LIFETIMES:
        raise ValueError(f"state must be '3P1' or '1P1', got {state!r}")


def _wavelengths(x):
    """Wavelengths in m as a 1D array. They have no default value: a forgotten x must not go unnoticed."""
    if x is None:
        raise ValueError('x (wavelengths in m) must be given')
    return np.atleast_1d(np.asarray(x, dtype = float))


_STATES_CACHE = {}   # isotope number -> prepared list of states


def _prepare_states(isotope, print_states = False):
    """
    All the states of the model, each with its omega tilde set.
    The states do not depend on the lifetimes and nothing modifies them afterwards, so they are built once per isotope
    and reused: this is most of the computing time of a model evaluation.
    """
    isotope = _get_isotope(isotope)
    if print_states or isotope.Isotope not in _STATES_CACHE:
        all_states = yblib.initialize_Yb_states(isotope, include_clock = True, print_states = print_states)
        for state in all_states:
            state.add_omega_tilde(yblib.compute_omega_tilde(state, all_states, verbose = False))
        _STATES_CACHE[isotope.Isotope] = all_states
    return _STATES_CACHE[isotope.Isotope]


def _gs_components(all_states, x, print_transitions = False):
    """Scalar, vector, tensor polarizability of 1S0 (a.u.) from an already prepared list of states."""
    gs_excited_states = [all_states[i] for i in _INDEX_GS_EXCITED]
    gs_transitions = yblib.initialize_gs_transitions(all_states[_INDEX_1S0], gs_excited_states, print_trans = print_transitions)
    F = all_states[_INDEX_1S0].F_values[0]   # J = 0: a single hyperfine state, F = I
    components_1s0 = np.zeros([3, x.shape[0]])  # 3 components
    for transition in gs_transitions:
        components_1s0 += pollib.polarizability_components_transition(transition, x, F = F)
    return components_1s0


def _es_components(state, all_states, F, x, used_lifetimes, tune_transitions = True, print_transitions = False):
    """Scalar, vector, tensor polarizability of 3P1 or 1P1 (a.u.) from an already prepared list of states."""
    if state == '3P1':
        es_transitions = yblib.initialize_3P1_transitions(all_states[_INDEX_3P1], all_states[_INDEX_1S0], all_states[_FIRST_TRIPLET:],
                                                          tune_transitions = tune_transitions, lifetimes = used_lifetimes, print_trans = print_transitions)
    else:
        es_transitions = yblib.initialize_1P1_transitions(all_states[_INDEX_1P1], all_states[_INDEX_1S0], all_states[_FIRST_SINGLET:],
                                                          tune_transitions = tune_transitions, lifetimes = used_lifetimes, print_trans = print_transitions)
    components = np.zeros([3, x.shape[0]])
    for transition in es_transitions:
        components += pollib.polarizability_components_transition(transition, x, F = F)
    return components


def build_lifetimes(params = (), tuned_names = (), lifetimes_dict = None, state = None):
    """
    Return a copy of lifetimes_dict where the lifetimes of the states in tuned_names are replaced by params (same order).
    params only contains the lifetimes of the tuned states. tuned_names: list of names, or a single name (string).
    Nothing tuned (default): all the lifetimes of lifetimes_dict.
    lifetimes_dict = None: the literature lifetimes of `state` ('3P1' or '1P1') from inputs.py.
    """
    if lifetimes_dict is None:
        _check_state(state)
        lifetimes_dict = ALL_LIFETIMES[state]
    if isinstance(tuned_names, str):
        tuned_names = [tuned_names]
    params = np.atleast_1d(params)
    if len(params) != len(tuned_names):
        raise ValueError(f'{len(params)} parameters given for {len(tuned_names)} tuned lifetimes ({tuned_names})')
    used_lifetimes = copy.deepcopy(lifetimes_dict) # deep copy: lifetimes_dict is never modified
    for name, lifetime in zip(tuned_names, params):
        if name not in used_lifetimes:
            raise KeyError(f'{name} not in lifetimes_dict. Available: {list(used_lifetimes.keys())}')
        used_lifetimes[name]['lifetime'] = lifetime
    return used_lifetimes


def compute_gs_components(x, isotope = 174, print_states = False, print_transitions = False):
    """Scalar, vector and tensor polarizability of 1S0 in atomic units: array of shape (3, len(x)). x: wavelengths in m."""
    x = _wavelengths(x)
    all_states = _prepare_states(isotope, print_states)
    if print_states: print('Transitions from ground state:')
    return _gs_components(all_states, x, print_transitions)


def compute_gs_polarizability(x, theta = 0, chi = 0, theta_k = 90, print_states = False, print_transitions = False):
    """
    Polarizability of the 174Yb 1S0 ground state in Hz/(W/cm^2), computed with the literature lifetimes (never tuned).
    x: wavelengths in m. theta, theta_k in degrees, chi in radians (see polarizability.total_polarizability).
    """
    components_1s0 = compute_gs_components(x, 174, print_states, print_transitions)
    return pollib.polarizability_si(pollib.total_polarizability(components_1s0, F = 0, m_F = 0, chi = chi, theta_k = theta_k, theta = theta))


def compute_components(state, isotope, F, x, params = (), tuned_names = (), tune_transitions = True, lifetimes_dict = None,
                       print_states = False, print_transitions = False):
    """
    Scalar, vector and tensor polarizability of a hyperfine state F of 3P1 or 1P1, in atomic units: shape (3, len(x)).

    state:            '3P1' or '1P1'
    isotope:          174, 171 or 173
    F:                hyperfine state (F = 1 for 174Yb; 1/2 or 3/2 for 171Yb; 3/2, 5/2 or 7/2 for 173Yb)
    x:                wavelengths in m
    params, tuned_names: lifetimes (ns) replacing the ones of lifetimes_dict, and the names of the states they belong to
    tune_transitions: True (default): use lifetimes_dict (with params). False: use the literature values written in
                      states.py and ignore lifetimes_dict and params
    lifetimes_dict:   None: literature lifetimes of `state` from inputs.py
    """
    _check_state(state)
    x = _wavelengths(x)
    used_lifetimes = build_lifetimes(params, tuned_names, lifetimes_dict, state)
    all_states = _prepare_states(isotope, print_states)
    return _es_components(state, all_states, F, x, used_lifetimes, tune_transitions, print_transitions)


def compute_polarizability_174(state, x, params = (), tuned_names = (), theta = 0, chi = 0, theta_k = 90, tune_transitions = True,
                               lifetimes_dict = None, print_states = False, print_transitions = False):
    """
    Polarizabilities of 174Yb in Hz/(W/cm^2): 1S0, and the mJ = 0, +1, -1 sublevels of `state` ('3P1' or '1P1').
    Returns u_1s0, u_mj0, u_mj1, u_mjm1. Arguments as in compute_components and polarizability.total_polarizability.
    """
    _check_state(state)
    x = _wavelengths(x)
    used_lifetimes = build_lifetimes(params, tuned_names, lifetimes_dict, state)
    all_states = _prepare_states(174, print_states)
    if print_states: print('Transitions from ground state:')
    components_1s0 = _gs_components(all_states, x, print_transitions)
    components = _es_components(state, all_states, 1, x, used_lifetimes, tune_transitions, print_transitions)
    angles = {'chi': chi, 'theta_k': theta_k, 'theta': theta}
    u_1s0 = pollib.polarizability_si(pollib.total_polarizability(components_1s0, F = 0, m_F = 0, **angles))
    u_mj0, u_mj1, u_mjm1 = (pollib.polarizability_si(pollib.total_polarizability(components, F = 1, m_F = m_F, **angles)) for m_F in (0, 1, -1))
    return u_1s0, u_mj0, u_mj1, u_mjm1


# ---- Same names as in the figure notebooks ----
def compute_components_174_3p1(params = (), tuned_names = (), x = None, **kwargs):
    return compute_components('3P1', 174, 1, x, params, tuned_names, **kwargs)

def compute_components_174_1p1(params = (), tuned_names = (), x = None, **kwargs):
    return compute_components('1P1', 174, 1, x, params, tuned_names, **kwargs)

def compute_components_171_3p1_f32(params = (), tuned_names = (), x = None, **kwargs):
    return compute_components('3P1', 171, 3/2, x, params, tuned_names, **kwargs)

def compute_components_171_3p1_f12(params = (), tuned_names = (), x = None, **kwargs):
    return compute_components('3P1', 171, 1/2, x, params, tuned_names, **kwargs)

def compute_components_171_1p1_f32(params = (), tuned_names = (), x = None, **kwargs):
    return compute_components('1P1', 171, 3/2, x, params, tuned_names, **kwargs)

def compute_components_171_1p1_f12(params = (), tuned_names = (), x = None, **kwargs):
    return compute_components('1P1', 171, 1/2, x, params, tuned_names, **kwargs)
