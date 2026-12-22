"""The one-call functions of api.py against the modules they are built on."""
import numpy as np
import pytest

import yb_polarizability as yb
from yb_polarizability import fitting, model
from yb_polarizability import polarizability as pollib

WAVELENGTHS_NM = np.array([480.0, 532.0, 759.3, 1064.0])


def test_packaged_lifetimes_are_the_fits_of_the_paper(root):
    """data/tuned_*.npz of the package are copies of the fits written by the fit notebooks."""
    for state in ("3P1", "1P1"):
        packaged = yb.tuned_fit(state)
        written = fitting.load_fit(root / "paper" / "data" / "fits" / f"fit_{state}.npz")
        assert packaged.keys() == written.keys()
        for key in packaged:
            assert np.array_equal(packaged[key], written[key]), f"{state}: {key}"


def test_ground_state():
    assert yb.alpha("1S0", 532) == pytest.approx(-11.913, abs = 1e-3)
    assert yb.alpha("1S0", 1e6, unit = "au") == pytest.approx(134.91, abs = 0.01)
    assert yb.alpha("1S0", 532, isotope = 171) == pytest.approx(yb.alpha("1S0", 532), rel = 1e-4)   # isotope shifts only


@pytest.mark.parametrize("state", ["3P1", "1P1"])
def test_same_numbers_as_the_model(state):
    fit = yb.tuned_fit(state)
    u_1s0, u_mj0, u_mj1, _ = model.compute_polarizability_174(state, WAVELENGTHS_NM*1e-9, fit["lifetimes_fin"], fit["tuned_names"], theta = 30)
    assert np.allclose(yb.alpha(state, WAVELENGTHS_NM, m_F = 0, theta = 30), u_mj0, rtol = 1e-12)
    assert np.allclose(yb.alpha(state, WAVELENGTHS_NM, m_F = 1, theta = 30), u_mj1, rtol = 1e-12)
    assert np.allclose(yb.delta_alpha(state, WAVELENGTHS_NM, m_F = 0, theta = 30), pollib.differential_polarizability(u_1s0, u_mj0), rtol = 1e-10)
    literature = model.compute_polarizability_174(state, WAVELENGTHS_NM*1e-9, theta = 30)[1]
    assert np.allclose(yb.alpha(state, WAVELENGTHS_NM, theta = 30, lifetimes = "literature"), literature, rtol = 1e-12)


def test_a_number_in_gives_a_number_out():
    assert isinstance(yb.alpha("3P1", 759.3), float)
    assert yb.alpha("3P1", [759.3]).shape == (1,)
    assert yb.alpha("3P1", 759.3) == yb.alpha("3P1", [532, 759.3])[1]
    assert len(yb.components("3P1", 759.3)) == 3 and yb.components("3P1", WAVELENGTHS_NM).shape == (3, 4)


def test_units_and_differences():
    hz, au = yb.alpha("3P1", 759.3, m_F = 1), yb.alpha("3P1", 759.3, m_F = 1, unit = "au")
    assert hz == pytest.approx(pollib.polarizability_si(au*pollib.au))
    assert hz*au < 0    # an attractive potential: negative light shift, positive polarizability
    relative = yb.delta_alpha("3P1", 759.3, m_F = 1)
    absolute = yb.delta_alpha("3P1", 759.3, m_F = 1, relative = False)
    assert relative == pytest.approx(absolute/yb.alpha("1S0", 759.3))


def test_a_lifetime_can_be_replaced():
    tuned = yb.alpha("3P1", 700, m_F = 1)
    assert yb.alpha("3P1", 700, m_F = 1, lifetimes = {"6s7s 3S1": 16.84}) == pytest.approx(tuned, rel = 1e-3)
    assert yb.alpha("3P1", 700, m_F = 1, lifetimes = {"6s7s 3S1": 30}) != pytest.approx(tuned, rel = 1e-2)
    # pi-polarized light does not couple m_J = 0 to a J' = 1 state: the 3S1 lifetime is irrelevant there
    assert yb.alpha("3P1", 700, m_F = 0, lifetimes = {"6s7s 3S1": 30}) == pytest.approx(yb.alpha("3P1", 700, m_F = 0), rel = 1e-12)
    with pytest.raises(KeyError, match = "not a state coupled"):
        yb.alpha("3P1", 700, lifetimes = {"6s7s 1S0": 30})


def test_magic_conditions_are_zeros_of_the_differential_polarizability():
    for kwargs in (dict(state = "1P1", m_F = 0), dict(state = "3P1", isotope = 171, F = 3/2, m_F = 1/2)):
        state = kwargs.pop("state")
        magic = yb.magic_wavelengths(state, (700, 900), **kwargs)
        assert len(magic) >= 1
        assert np.all(np.abs(yb.delta_alpha(state, magic, **kwargs)) < 1e-4)
    angle = yb.magic_angle("3P1", 759.3, m_F = 0)
    assert angle == pytest.approx(40.1, abs = 0.05)     # paper: 39.9 +1.1 -1.0 (median over the sampled lifetimes)
    assert abs(yb.delta_alpha("3P1", 759.3, m_F = 0, theta = angle)) < 1e-10
    assert np.isnan(yb.magic_angle("3P1", 532, m_F = 1))
    with pytest.raises(ValueError, match = "no tensor polarizability"):
        yb.magic_angle("3P1", 759.3, isotope = 171, F = 1/2, m_F = 1/2)


def test_uncertainties_are_reproducible_and_bracket_the_tuned_model():
    first = yb.with_uncertainty(yb.magic_angle, "3P1", 759.3, m_F = 0, n_samples = 100, seed = 3)
    assert first == yb.with_uncertainty(yb.magic_angle, "3P1", 759.3, m_F = 0, n_samples = 100, seed = 3)
    median, minus, plus = first
    assert median - 2*minus < yb.magic_angle("3P1", 759.3, m_F = 0) < median + 2*plus
    assert yb.sample(yb.alpha, "1P1", WAVELENGTHS_NM, n_samples = 5, seed = 0).shape == (5, 4)
    (median, minus, plus), = yb.magic_wavelengths_with_uncertainty("1P1", (760, 790), m_F = 0, n_samples = 50, seed = 0)
    assert median - 2*minus < yb.magic_wavelengths("1P1", (760, 790), m_F = 0)[0] < median + 2*plus


def test_angles_can_be_an_array_at_a_single_wavelength():
    angles = np.array([0.0, 38.5, 90.0])
    values = yb.delta_alpha("3P1", 759.3, m_F = 0, theta = angles)
    assert values.shape == (3,)
    assert values == pytest.approx([yb.delta_alpha("3P1", 759.3, m_F = 0, theta = angle) for angle in angles], rel = 1e-12)


def test_magic_wavelength_against_the_angle():
    """Same result as magic_wavelengths_with_uncertainty at each angle; all the sublevels meet where the tensor shift vanishes."""
    sublevel = dict(isotope = 171, F = 3/2, m_F = 1/2)
    median, minus, plus = yb.magic_wavelengths_vs_angle("3P1", [0, 30], (700, 900), n_samples = 40, seed = 5, step_nm = 0.05, **sublevel)
    for k, theta in enumerate((0, 30)):
        (expected,) = yb.magic_wavelengths_with_uncertainty("3P1", (700, 900), theta = theta, n_samples = 40, seed = 5, **sublevel)
        assert (median[k], minus[k], plus[k]) == pytest.approx(expected, abs = 0.02)
    tensor_free = np.rad2deg(np.arccos(1/np.sqrt(3)))
    low = yb.magic_wavelengths_vs_angle("3P1", [tensor_free], (700, 900), isotope = 171, F = 3/2, m_F = 1/2, n_samples = 20, seed = 0)
    high = yb.magic_wavelengths_vs_angle("3P1", [tensor_free], (700, 900), isotope = 171, F = 3/2, m_F = 3/2, n_samples = 20, seed = 0)
    assert low[0][0] == pytest.approx(high[0][0], abs = 0.01)
    assert np.isnan(yb.magic_wavelengths_vs_angle("3P1", [0], (700, 900), m_F = 0, n_samples = 5, seed = 0)[0][0])   # no magic wavelength there


def test_a_saved_fit_can_replace_the_tuned_lifetimes(tmp_path):
    result = fitting.fit_lifetimes(["6s7s 3S1"], state = "3P1")
    fitting.save_fit(tmp_path / "one_lifetime.npz", result, state = "3P1")
    paper = yb.magic_angle("3P1", 759.3, m_F = 0)
    try:
        yb.use_fit("3P1", tmp_path / "one_lifetime.npz")
        assert yb.transitions("3P1")[3]["lifetime_ns"] == pytest.approx(result["fit"][0])
        assert yb.magic_angle("3P1", 759.3, m_F = 0) != pytest.approx(paper, abs = 1e-3)
        with pytest.raises(ValueError, match = "not a fit of the lifetimes"):
            yb.use_fit("1P1", tmp_path / "one_lifetime.npz")
    finally:
        yb.use_fit("3P1")
        yb.use_fit("1P1")
    assert yb.magic_angle("3P1", 759.3, m_F = 0) == paper


def test_transition_tables():
    assert [len(yb.transitions(state)) for state in ("1S0", "3P1", "1P1")] == [5, 12, 23]
    lines = {line["state"]: line for line in yb.transitions("3P1")}
    assert lines["6s7s 3S1"]["lifetime_ns"] == pytest.approx(16.84, abs = 0.005)
    assert yb.transitions("3P1", lifetimes = "literature")[3]["lifetime_ns"] == pytest.approx(15.9)
    assert lines["1S0"]["wavelength_nm"] == pytest.approx(555.802)


def test_wrong_arguments_are_refused():
    with pytest.raises(ValueError, match = "several hyperfine states"):
        yb.alpha("3P1", 759.3, isotope = 171)
    with pytest.raises(ValueError, match = "not a sublevel"):
        yb.alpha("3P1", 759.3, m_F = 2)
    with pytest.raises(ValueError, match = "state must be"):
        yb.alpha("3P0", 759.3)
    with pytest.raises(ValueError, match = "unit must be"):
        yb.alpha("3P1", 759.3, unit = "SI")
    with pytest.raises(ValueError, match = "lifetimes must be"):
        yb.alpha("3P1", 759.3, lifetimes = "best")


def test_beam_helpers():
    assert yb.peak_intensity(1.0, 1e4/np.sqrt(np.pi/2)) == pytest.approx(1.0)   # w^2 = 2/pi cm^2
    assert yb.hz_to_uK(20836.6) == pytest.approx(1.0, rel = 1e-4)               # k_B/h = 20.8366 kHz/uK
