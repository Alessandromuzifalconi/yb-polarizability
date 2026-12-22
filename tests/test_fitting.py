"""The fits of the paper are reproduced from the data tables, and the saved fits are the ones the figures use."""
import numpy as np
import pytest

from yb_polarizability import fitting, inputs, sampling

TUNED = {"3P1": ["6s7s 3S1", "6p2 3P0", "6p2 3P2"], "1P1": ["6s11s 1S0", "6s6d 1D2", "6s9d 1D2"]}
# Tuned lifetimes and their uncertainties (ns)
EXPECTED = {"3P1": ([16.840, 4.927, 2.708], [0.415, 0.327, 0.306]), "1P1": ([7.508, 26.960, 11.158], [3.603, 1.314, 0.828])}


@pytest.fixture(scope="module")
def results():
    return {state: fitting.fit_lifetimes(TUNED[state], state = state) for state in TUNED}


def test_model_with_literature_lifetimes():
    """Distance between the bare model and the measurements, in units of the measurement uncertainties."""
    residuals = fitting.residual_function(state = "3P1")
    assert residuals == pytest.approx([3.091, -1.288, -2.852, -4.104, -38.556, 2.260], abs = 2e-3)
    assert fitting.cost(residuals) == pytest.approx(763.95, abs = 0.01)
    assert fitting.residual_function(state = "1P1") == pytest.approx([0.594, -1.019, -2.353, -8.435], abs = 2e-3)


@pytest.mark.parametrize("state", ["3P1", "1P1"])
def test_fit_gives_the_lifetimes_of_the_paper(results, state):
    result = results[state]
    lifetimes, uncertainties = EXPECTED[state]
    assert result["fit"] == pytest.approx(lifetimes, abs = 2e-3)
    assert result["std"] == pytest.approx(uncertainties, abs = 2e-3)
    assert not result["at_bound"].any()
    assert result["cost_fit"] < 0.01*result["cost_start"]


@pytest.mark.parametrize("state", ["3P1", "1P1"])
def test_saved_fit_is_the_result_of_the_fit(results, state, root):
    saved = fitting.load_fit(root / "paper" / "data" / "fits" / f"fit_{state}.npz")
    result = results[state]
    assert saved["tuned_names"] == TUNED[state]
    assert saved["lifetimes_fin"] == pytest.approx(result["fit"], rel = 1e-5)
    assert saved["covariance"] == pytest.approx(result["cov"], rel = 1e-3)
    assert saved["pulls"] == pytest.approx(result["residuals_fit"], abs = 1e-4)
    names, values, uncertainties = inputs.lifetimes_arrays(inputs.ALL_LIFETIMES[state])
    assert saved["all_lifetimes_names"] == list(names)
    assert np.array_equal(saved["all_lifetimes_values"], values) and np.array_equal(saved["all_lifetimes_unc"], uncertainties)
    assert [c.value for c in inputs.CONSTRAINTS[state]] == pytest.approx(saved["measurements"])


def test_save_and_load(results, tmp_path):
    fitting.save_fit(tmp_path / "fit.npz", results["3P1"], state = "3P1")
    loaded = fitting.load_fit(tmp_path / "fit.npz")
    assert loaded["tuned_names"] == TUNED["3P1"] and list(loaded["tuned_indices"]) == [2, 8, 10]
    assert np.array_equal(loaded["lifetimes_fin"], results["3P1"]["fit"])


def test_fit_stays_within_its_bounds():
    """6s6d 3D1 alone cannot reproduce the measurements: the fit stops on the bound (22.7 +- 0.7 ns)."""
    result = fitting.fit_lifetimes("6s6d 3D1", state = "3P1")
    assert result["at_bound"].all()
    assert abs(result["fit"][0] - 22.7) <= 0.7 + 1e-9


def test_triplets_from_pairs():
    lifetimes = inputs.ALL_LIFETIMES_3P1
    names = list(lifetimes)
    pair_results = {(names[i], names[j]): {"cost_fit": i + j} for i in range(4) for j in range(i + 1, 4)}
    triplets = fitting.triplets_from_pairs(pair_results, lifetimes, n_top_pairs = 1)
    assert len(triplets) == len(names) - 2
    assert all(triplet[:2] == (names[0], names[1]) and len(set(triplet)) == 3 for triplet in triplets)


def test_sampling_of_the_lifetimes(root):
    fit = fitting.load_fit(root / "paper" / "data" / "fits" / "fit_3P1.npz")
    covariance = sampling.full_covariance(fit)
    sigma = np.sqrt(np.diag(covariance))
    assert sigma[[2, 8, 10]] == pytest.approx(fit["std"])                  # tuned lifetimes: from the fit
    assert sigma[9] == 0.29 and sigma[0] == 7.1                            # the others: literature uncertainty
    assert covariance[8, 10] == fit["covariance"][1, 2] and covariance[0, 2] == 0
    assert np.sqrt(sampling.full_covariance(fit, {"6p2 3P1": 0.5})[9, 9]) == 0.5

    mean = sampling.full_lifetimes(fit)
    assert mean[[2, 8, 10]] == pytest.approx(fit["lifetimes_fin"]) and mean[0] == 329.3
    samples = sampling.sample_lifetimes(mean, covariance, 4000, seed = 1)
    assert np.array_equal(samples, sampling.sample_lifetimes(mean, covariance, 4000, seed = 1))
    assert (samples > 0).all()
    assert samples.mean(axis = 0) == pytest.approx(mean, rel = 0.02)
    assert samples.std(axis = 0) == pytest.approx(sigma, rel = 0.08)

    low, high, median = sampling.get_percentile_curves(samples)
    assert np.all(low < median) and np.all(median < high)
    assert (high - low)/2 == pytest.approx(sigma, rel = 0.08)
