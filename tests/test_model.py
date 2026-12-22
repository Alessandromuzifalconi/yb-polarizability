"""Physics checks of the sum-over-states model."""
import contextlib
import io

import numpy as np
import pytest

from yb_polarizability import model
from yb_polarizability import polarizability as pollib
from yb_polarizability import states as yblib

WAVELENGTHS = np.array([480e-9, 532e-9, 759.3e-9, 1064e-9])
MAGIC_ANGLE = np.rad2deg(np.arccos(1/np.sqrt(3)))   # 3 cos^2(theta) - 1 = 0


@pytest.fixture(scope="module")
def transitions_174():
    """Transitions from 1S0, 3P1, 3P0 and 1P1 in 174Yb."""
    states = model._prepare_states(174)
    with contextlib.redirect_stdout(io.StringIO()):
        return {
            "1S0": yblib.initialize_gs_transitions(states[0], [states[i] for i in (1, 2, 5, 6, 7)], print_trans = False),
            "3P1": yblib.initialize_3P1_transitions(states[2], states[0], states[8:], print_trans = False),
            "1P1": yblib.initialize_1P1_transitions(states[1], states[0], states[20:], print_trans = False),
            "3P0": yblib.initialize_clock_transitions(states[3], [states[i] for i in (8, 10, 11, 13, 14, 17, 19)]),
        }


def test_static_ground_state_polarizability():
    """The static limit of the 1S0 polarizability is 134.9 a.u. (theory: 141(6) a.u.)."""
    static = model.compute_gs_components(np.array([1e-3]))[0, 0] / pollib.au
    assert static == pytest.approx(134.91, abs = 0.01)
    assert abs(static - 141) < 2*6


def test_ground_state_polarizability_at_532nm():
    """Value quoted in the paper: -11.9 Hz/(W/cm^2), measured -11.3(1.4)."""
    assert model.compute_gs_polarizability(np.array([532e-9]))[0] == pytest.approx(-11.913, abs = 1e-3)


@pytest.mark.parametrize("lower, upper, forward, back", [("1S0", "3P1", 1, 0), ("1S0", "1P1", 0, 0)])
def test_sum_rule_of_a_single_line(transitions_174, lower, upper, forward, back):
    """One line contributes alpha_e = -(2 J_g + 1)/(2 J_e + 1) alpha_g to its two states: -1/3 for J = 0 -> J = 1."""
    alpha_g = pollib.polarizability_components_transition(transitions_174[lower][forward], WAVELENGTHS, 0)[0]
    alpha_e = pollib.polarizability_components_transition(transitions_174[upper][back], WAVELENGTHS, 1)[0]
    assert alpha_e/alpha_g == pytest.approx(-1/3, rel = 1e-5)


def test_linear_polarization_does_not_distinguish_the_sign_of_m():
    for state in ("3P1", "1P1"):
        for theta in (0, 38.5, 90):
            _, _, plus, minus = model.compute_polarizability_174(state, WAVELENGTHS, theta = theta)
            assert np.array_equal(plus, minus)


def test_all_sublevels_are_equal_at_the_magic_angle():
    """At 54.7 deg the tensor shift vanishes: every m_F has the scalar polarizability."""
    for isotope, F in ((174, 1), (171, 3/2), (173, 7/2)):
        components = model.compute_components("3P1", isotope, F, WAVELENGTHS)
        for m_F in np.arange(-F, F + 1):
            total = pollib.total_polarizability(components, F, m_F, theta = MAGIC_ANGLE)
            assert total == pytest.approx(components[0], rel = 1e-12)


def test_F_one_half_has_no_tensor_polarizability():
    for state in ("3P1", "1P1"):
        components = model.compute_components(state, 171, 1/2, WAVELENGTHS)
        assert np.all(components[2] == 0)
        for theta in (0, 90):
            assert np.array_equal(pollib.total_polarizability(components, 1/2, 1/2, theta = theta), components[0])


def test_scalar_polarizability_is_the_average_over_sublevels():
    components = model.compute_components("3P1", 173, 5/2, WAVELENGTHS)
    sublevels = [pollib.total_polarizability(components, 5/2, m_F, theta = 0) for m_F in np.arange(-5/2, 7/2)]
    assert np.mean(sublevels, axis = 0) == pytest.approx(components[0], rel = 1e-12)


def test_stretched_states_are_isotope_independent():
    """|F = 3/2, m_F = 3/2> of 171Yb and |J = 1, m_J = 1> of 174Yb are the same electronic state."""
    for state in ("3P1", "1P1"):
        yb174 = pollib.total_polarizability(model.compute_components(state, 174, 1, WAVELENGTHS), 1, 1, theta = 0)
        yb171 = pollib.total_polarizability(model.compute_components(state, 171, 3/2, WAVELENGTHS), 3/2, 3/2, theta = 0)
        assert yb171 == pytest.approx(yb174, rel = 1e-10)


def test_vector_term_of_a_single_line_with_circular_light(transitions_174):
    """
    One line J = 1 -> J' = 0 and circular light along the quantization axis: one of m = +-1 couples to the upper state
    through the resonant term only, 1/(w0 - w), the other through the counter-rotating one only, 1/(w0 + w), and m = 0
    does not couple. With the scalar polarizability alpha_s of the line: 3/2 alpha_s (1 +- w/w0) and 0.
    """
    line = next(t for t in transitions_174["3P1"] if t.ES.Name == "6p2 3P0")
    components = np.array(pollib.polarizability_components_transition(line, WAVELENGTHS, 1))
    circular = dict(chi = np.pi/4, theta_k = 0, theta = 90)
    plus, zero, minus = (pollib.total_polarizability(components, 1, m, **circular) for m in (1, 0, -1))
    ratio = line.Lambda / WAVELENGTHS     # w/w0
    assert zero == pytest.approx(0*components[0], abs = 1e-9*np.abs(components[0]).max())
    assert np.maximum(plus, minus) == pytest.approx(1.5*components[0]*(1 + ratio), rel = 1e-9)
    assert np.minimum(plus, minus) == pytest.approx(1.5*components[0]*(1 - ratio), rel = 1e-9)


def test_hard_coded_branching_ratios(transitions_174):
    """The branching ratios written in states.py are the ones compute_beta gives (5 digits)."""
    for name in ("3P1", "3P0"):
        for transition in transitions_174[name]:
            if transition.Lambda > 0:   # not the transition back to 1S0
                assert transition.beta == pytest.approx(yblib.compute_beta(transition.GS, transition.ES), abs = 1e-5)


def test_branching_ratios_of_the_1P1_transitions(transitions_174):
    """The 1P1 transitions carry the branching ratio of compute_beta; the transition back to 1S0 has beta = 1."""
    back, *lines = transitions_174["1P1"]
    assert back.Name == "1P1 -> 1S0" and back.beta == 1
    assert len(lines) == 22
    for transition in lines:
        assert transition.beta == yblib.compute_beta(transition.GS, transition.ES)
        assert 0 < transition.beta < 1
    betas = {transition.ES.Name: transition.beta for transition in lines}
    assert betas["6s7s 1S0"] == pytest.approx(0.828, abs = 1e-3)
    assert betas["6s6d 1D2"] == pytest.approx(0.706, abs = 1e-3)


def test_parity_selection_rule():
    states = {state.Name: state for state in model._prepare_states(174)}
    with pytest.raises(ValueError, match = "E1-forbidden"):
        yblib.compute_beta(states["3P1"], states["6s7p 1P1"])     # both odd
    with pytest.raises(ValueError, match = "parity"):
        yblib.State(yblib.Yb_174, "no parity", 0, 0, 0, energy = 0, print_state = False)


def test_literature_lifetimes_of_the_table_are_the_ones_in_states():
    """tune_transitions = False uses the lifetimes written in states.py, True the ones of lifetimes.csv."""
    for state in ("3P1", "1P1"):
        table = model.compute_polarizability_174(state, WAVELENGTHS, tune_transitions = True)
        written = model.compute_polarizability_174(state, WAVELENGTHS, tune_transitions = False)
        assert np.array_equal(table, written)


def test_a_tuned_lifetime_changes_only_its_own_line():
    """A longer lifetime of 6s7s 3S1 (680 nm line) weakens its contribution: 1/tau scaling of the line strength."""
    x = np.array([700e-9])
    base = model.compute_components("3P1", 174, 1, x)
    doubled = model.compute_components("3P1", 174, 1, x, [2*15.9], ["6s7s 3S1"])
    infinite = model.compute_components("3P1", 174, 1, x, [1e12], ["6s7s 3S1"])
    assert doubled - infinite == pytest.approx((base - infinite)/2, rel = 1e-9)


def test_wavelengths_are_required():
    with pytest.raises(ValueError, match = "wavelengths"):
        model.compute_components_174_3p1()
    with pytest.raises(ValueError, match = "state must be"):
        model.compute_components("3P2", 174, 1, WAVELENGTHS)
