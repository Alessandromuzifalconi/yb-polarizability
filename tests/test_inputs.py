"""The two data tables are consistent with the model and with the tables of the paper."""
import numpy as np
import pytest

from yb_polarizability import inputs, model


def test_lifetimes_follow_the_order_of_the_states():
    """states.initialize_3P1_transitions / initialize_1P1_transitions take the lifetimes by position."""
    states = model._prepare_states(174)
    assert list(inputs.ALL_LIFETIMES_3P1) == [state.Name for state in states[8:19]]
    assert list(inputs.ALL_LIFETIMES_1P1) == [state.Name for state in states[20:]]


def test_lifetimes_table_is_complete():
    for lifetimes in inputs.ALL_LIFETIMES.values():
        for name, entry in lifetimes.items():
            assert entry["lifetime"] > 0 and entry["uncertainty"] > 0, name
            assert entry["fit_bound"] >= entry["uncertainty"], name
            assert entry["source"], name


def test_constraints_of_the_3P1_fit_are_table_I():
    table_I = [(472.9, 2.63, 0.35), (487.9, -0.348, 0.046), (494.5, -0.067, 0.034), (532, 0.027, 0.015), (532, 0.004, 0.001), (759.3, -0.71, 0.03)]
    constraints = inputs.CONSTRAINTS_3P1
    assert len(constraints) == len(table_I)
    for constraint, (wavelength, value, uncertainty) in zip(constraints, table_I):
        assert constraint.quantity == "ratio" and constraint.theta == 0
        assert (constraint.wavelength, constraint.uncertainty) == (wavelength, uncertainty)
        assert constraint.value == pytest.approx(value, abs = 5e-4)


def test_constraints_of_the_1P1_fit_are_table_II():
    table_II = {("diff_mj0", 532): (-0.61, 0.14), ("diff_mj1", 532): (-0.011, 0.009), ("diff_mj0", 759.3): (0.26, 0.07), ("diff_mj1", 759.3): (0.85, 0.17)}
    constraints = inputs.CONSTRAINTS_1P1
    assert len(constraints) == len(table_II)
    for constraint in constraints:
        value, uncertainty = table_II[(constraint.quantity, constraint.wavelength)]
        assert constraint.value == pytest.approx(value, abs = 5e-3 if abs(value) > 0.1 else 5e-4)
        assert constraint.uncertainty == pytest.approx(uncertainty, abs = 5e-3 if uncertainty > 0.05 else 5e-4)


def test_the_759nm_ratio_is_the_ratio_of_the_two_measured_shifts():
    measurements = inputs.load_measurements()
    ratio, = inputs.select(measurements, state = "3P1", quantity = "ratio", wavelength_nm = 759.3)
    mj0, = inputs.select(measurements, isotope = 174, state = "3P1", m = 0, wavelength_nm = 759.3, theta_deg = 0)
    mj1, = inputs.select(measurements, isotope = 174, state = "3P1", m = 1, wavelength_nm = 759.3, theta_deg = 0)
    assert ratio["value"] == pytest.approx(mj0["value"]/mj1["value"], rel = 1e-5)


def test_correction_and_calibration_uncertainty():
    value, uncertainty = inputs.corrected(0.79, 0.08, 1.08, 0.169)
    assert value == pytest.approx(0.8532)
    assert uncertainty == pytest.approx(np.hypot(0.08*1.08, 0.169*0.8532))
    assert inputs.corrected(2.63, 0.35) == (2.63, 0.35)


def test_every_measurement_has_a_marker_and_a_known_sublevel():
    from yb_polarizability.plotting import marker_of
    for row in inputs.load_measurements():
        marker_of(row)
        assert row["state"] in ("3P1", "1P1") and row["isotope"] in (171, 174)
        assert row["quantity"] in ("ratio", "diff")
        assert (row["m"] is None) == (row["quantity"] == "ratio")
        assert row["uncertainty"] >= 0


def test_select_rejects_unknown_columns():
    with pytest.raises(KeyError):
        inputs.select(inputs.load_measurements(), wavelength = 532)
