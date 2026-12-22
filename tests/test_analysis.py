"""Magic wavelengths and magic angles."""
import numpy as np
import pytest

from yb_polarizability import analysis, fitting, model
from yb_polarizability import polarizability as pollib


def test_zero_crossings_ignores_poles():
    x = np.linspace(0, 10, 10001)
    y = (x - 2.5)/(x - 6.2504)           # zero at 2.5, pole at 6.2504
    assert analysis.zero_crossings(x, y) == pytest.approx([2.5], abs = 1e-6)
    assert analysis.zero_crossings(x, np.sin(x)) == pytest.approx([np.pi, 2*np.pi, 3*np.pi], abs = 1e-6)
    assert analysis.zero_crossings(x, x + 1).size == 0


def test_interval():
    values = np.random.default_rng(0).normal(5, 2, 200000)
    median, minus, plus = analysis.interval(np.concatenate([values, [np.nan]]))
    assert (median, minus, plus) == pytest.approx((5, 2, 2), abs = 0.02)
    assert np.isnan(analysis.interval([np.nan])).all()


def test_crossing_samples():
    x = np.linspace(0, 10, 1001)
    y = np.array([x - 3, x - 3.4, x - 8, 0*x + 1])        # zeros at 3, 3.4, 8, none
    crossings = analysis.crossing_samples(x, y, nominal = 3.1, window = 1)
    assert crossings[:2] == pytest.approx([3, 3.4]) and np.isnan(crossings[2:]).all()


def test_magic_angle_solves_the_polarizability_equation():
    """At the magic angle the excited sublevel has the ground-state polarizability."""
    wavelengths = np.array([759.3e-9, 802e-9])
    ground = model.compute_gs_components(wavelengths)[0]
    for isotope, F, m_F in ((174, 1, 0), (174, 1, 1), (171, 3/2, 1/2)):
        components = model.compute_components("3P1", isotope, F, wavelengths)
        theta = analysis.magic_angle(ground, components[0], components[2], F, m_F)
        for k in np.flatnonzero(np.isfinite(theta)):
            total = pollib.total_polarizability(components[:, k:k + 1], F, m_F, theta = theta[k])
            assert total[0] == pytest.approx(ground[k], rel = 1e-9)
    with pytest.raises(ValueError):
        analysis.magic_angle(1, 1, 1, 1/2, 1/2)


def test_predictions_of_the_tuned_model(root):
    """Magic conditions of 3P1 with the tuned lifetimes, next to the measured ones."""
    fit = fitting.load_fit(root / "paper" / "data" / "fits" / "fit_3P1.npz")
    tuned = (fit["lifetimes_fin"], fit["tuned_names"])
    x_nm = np.arange(470, 900, 0.1)
    ground = model.compute_gs_polarizability(x_nm*1e-9)

    def magic_wavelengths(isotope, F, m_F, theta):
        components = model.compute_components("3P1", isotope, F, x_nm*1e-9, *tuned)
        total = pollib.polarizability_si(pollib.total_polarizability(components, F, m_F, theta = theta))
        return analysis.zero_crossings(x_nm, pollib.differential_polarizability(ground, total))

    def closest(values, target):
        return values[np.argmin(np.abs(values - target))]

    assert closest(magic_wavelengths(171, 3/2, 1/2, 0), 486.78) == pytest.approx(486.78, abs = 2)     # Ma et al.
    assert closest(magic_wavelengths(171, 3/2, 3/2, 90), 483) == pytest.approx(483, abs = 2)          # Norcia et al.
    assert closest(magic_wavelengths(174, 1, 0, 0), 532) == pytest.approx(532, abs = 3)               # magic at 532 nm
    # the two wavelengths where all the 3P1 sublevels are magic at 54.7 deg (paper: 480.3(1.2) nm and 802(5) nm)
    scalar = magic_wavelengths(174, 1, 1, np.rad2deg(np.arccos(1/np.sqrt(3))))
    assert closest(scalar, 480) == pytest.approx(480.3, abs = 0.5) and closest(scalar, 802) == pytest.approx(802, abs = 1.5)

    # magic angle of 174Yb 3P1 mJ = 0 at the clock-magic wavelength: measured 38.5(9) deg by Hoehn et al.
    wavelength = np.array([759.3e-9])
    components = model.compute_components("3P1", 174, 1, wavelength, *tuned)
    theta = analysis.magic_angle(model.compute_gs_components(wavelength)[0], components[0], components[2], 1, 0)
    assert theta[0] == pytest.approx(38.5, abs = 3)
