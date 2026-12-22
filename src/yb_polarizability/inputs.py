"""
Inputs of the model, read from the two tables in the data folder of the package.

data/lifetimes.csv     lifetimes of the higher-lying states coupled to 3P1 and to 1P1
    lower_state      '3P1' or '1P1'
    upper_state      name of the higher-lying state, as in states.py
    wavelength_nm    wavelength of the transition (information only: the calculation uses the values in states.py)
    lifetime_ns      literature lifetime
    uncertainty_ns   uncertainty of the literature lifetime, used when sampling the lifetimes that are not tuned.
                     For the calculated 6p2 3P lifetimes: spread of the reported values
    fit_bound_ns     a tuned lifetime is kept within lifetime_ns +- fit_bound_ns during the fit
    source           reference of the lifetime

data/measurements.csv  measured differential polarizabilities
    isotope, state   e.g. 174, '3P1'
    F, m             hyperfine state and |m_F| of the excited sublevel (m empty for a ratio)
    quantity         'ratio': Delta alpha_0 / Delta alpha_1,  'diff': Delta alpha of the sublevel m.
                     A measured magic condition is a 'diff' row with value 0
    wavelength_nm    trap wavelength
    theta_deg        angle between the linear polarization of the trap and the quantization axis
    value, stat_unc  measured value and its statistical uncertainty, before the trap-depth correction
    correction       factor applied to value and stat_unc (trap-depth calibration); 1 if none
    rel_cal_unc      relative uncertainty of the calibration, added in quadrature; 0 if none
    fit_constraint   'yes' if the measurement is used to tune the lifetimes of `state`
    source           reference of the measurement
    note             free text

The rows keep the order of the transitions in states.initialize_3P1_transitions / initialize_1P1_transitions:
do not reorder lifetimes.csv.
"""
import csv
from dataclasses import dataclass
from importlib import resources

import numpy as np

STATES = ("3P1", "1P1")


def _read_csv(name, path = None):
    """Rows of a table as dictionaries. path = None: the table shipped with the package."""
    if path is None:
        text = resources.files(__package__).joinpath("data", name).read_text(encoding = "utf-8")
    else:
        with open(path, encoding = "utf-8", newline = "") as file:
            text = file.read()
    return list(csv.DictReader(text.splitlines()))


# ---------------------------------------------------------------------------------------------------
# Lifetimes
# ---------------------------------------------------------------------------------------------------
def load_lifetimes(state, path = None):
    """
    Lifetimes of the states coupled to `state` ('3P1' or '1P1'):
    {name: {'wavelength': m, 'lifetime': ns, 'uncertainty': ns, 'fit_bound': ns, 'source': str}}, in the order of the table.
    """
    if state not in STATES:
        raise ValueError(f"state must be one of {STATES}, got {state!r}")
    return {row["upper_state"]: {"wavelength": float(row["wavelength_nm"]) * 1e-9, "lifetime": float(row["lifetime_ns"]),
                                 "uncertainty": float(row["uncertainty_ns"]), "fit_bound": float(row["fit_bound_ns"]),
                                 "source": row["source"]}
            for row in _read_csv("lifetimes.csv", path) if row["lower_state"] == state}


ALL_LIFETIMES_3P1 = load_lifetimes("3P1")
ALL_LIFETIMES_1P1 = load_lifetimes("1P1")
ALL_LIFETIMES = {"3P1": ALL_LIFETIMES_3P1, "1P1": ALL_LIFETIMES_1P1}


def lifetimes_arrays(lifetimes_dict):
    """Names, lifetimes (ns) and uncertainties (ns) of a lifetimes dictionary, as three arrays in the same order."""
    names = np.array(list(lifetimes_dict))
    values = np.array([d["lifetime"] for d in lifetimes_dict.values()], dtype = float)
    unc = np.array([d["uncertainty"] for d in lifetimes_dict.values()], dtype = float)
    return names, values, unc


# ---------------------------------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------------------------------
def corrected(value, stat_unc, correction = 1.0, rel_cal_unc = 0.0):
    """
    Measured value and total uncertainty after the trap-depth correction:
    value * correction,  sqrt((stat_unc * correction)^2 + (rel_cal_unc * value * correction)^2)
    """
    corrected_value = value * correction
    return corrected_value, float(np.sqrt((stat_unc * correction)**2 + (rel_cal_unc * corrected_value)**2))


def load_measurements(path = None):
    """
    All the rows of the measurements table, as dictionaries with numbers converted and two more entries:
    'value_corrected' and 'uncertainty' (see `corrected`).
    """
    rows = []
    for row in _read_csv("measurements.csv", path):
        row = dict(row)
        row["isotope"] = int(row["isotope"])
        row["F"] = float(row["F"])
        row["m"] = float(row["m"]) if row["m"] != "" else None
        for key in ("wavelength_nm", "theta_deg", "value", "stat_unc", "correction", "rel_cal_unc"):
            row[key] = float(row[key])
        row["fit_constraint"] = row["fit_constraint"].strip().lower() == "yes"
        row["value_corrected"], row["uncertainty"] = corrected(row["value"], row["stat_unc"], row["correction"], row["rel_cal_unc"])
        rows.append(row)
    return rows


def select(measurements, **criteria):
    """
    The measurements whose columns have the given values, e.g.
    select(measurements, isotope = 171, state = '3P1', m = 0.5, wavelength_nm = 532, theta_deg = 0)
    """
    if measurements:
        unknown = [key for key in criteria if key not in measurements[0]]
        if unknown:
            raise KeyError(f'{unknown} are not columns of the measurements table: {list(measurements[0])}')
    return [row for row in measurements if all(row[key] == value for key, value in criteria.items())]


@dataclass(frozen=True)
class Constraint:
    """
    One measured quantity that the model has to reproduce.

    quantity:    'ratio'    -> Delta alpha_0 / Delta alpha_1 = (alpha_mJ0 - alpha_1S0)/(alpha_mJ1 - alpha_1S0)
                 'diff_mj0' -> Delta alpha_0 = (alpha_mJ0 - alpha_1S0)/alpha_1S0
                 'diff_mj1' -> Delta alpha_1 = (alpha_mJ1 - alpha_1S0)/alpha_1S0
    wavelength:  trap wavelength (nm)
    value, uncertainty: measured value and total uncertainty, after the trap-depth correction
    theta:       angle between the linear polarization and the quantization axis (degrees)
    """
    quantity: str
    wavelength: float
    value: float
    uncertainty: float
    theta: float = 0.0
    label: str = ""


def load_constraints(state, path = None):
    """The measurements used to tune the lifetimes of `state` ('3P1' or '1P1'): tuple of Constraint, in the order of the table."""
    if state not in STATES:
        raise ValueError(f"state must be one of {STATES}, got {state!r}")
    constraints = []
    for row in load_measurements(path):
        if not (row["fit_constraint"] and row["state"] == state):
            continue
        if row["isotope"] != 174:
            raise ValueError("the lifetimes are tuned on 174Yb: only 174Yb measurements can be fit constraints")
        quantity = "ratio" if row["quantity"] == "ratio" else f"diff_mj{int(row['m'])}"
        constraints.append(Constraint(quantity, row["wavelength_nm"], row["value_corrected"], row["uncertainty"], row["theta_deg"], row["source"]))
    return tuple(constraints)


CONSTRAINTS_3P1 = load_constraints("3P1")   # Table I of the paper
CONSTRAINTS_1P1 = load_constraints("1P1")   # Table II of the paper
CONSTRAINTS = {"3P1": CONSTRAINTS_3P1, "1P1": CONSTRAINTS_1P1}
