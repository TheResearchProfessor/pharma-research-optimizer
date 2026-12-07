import numpy as np
import pytest

from pharma_optimizer import release
from pharma_optimizer import rheology as rh


@pytest.mark.parametrize(
    "model,parameters",
    [
        ("power_law", [3.2, 0.65]),
        ("herschel_bulkley", [2.0, 3.2, 0.65]),
        ("cross", [0.1, 9.9, 1.4, 0.8]),
    ],
)
def test_flow_parameter_recovery(model, parameters):
    x = np.geomspace(0.001, 1000, 100)
    fun = {
        "power_law": rh.power_law,
        "herschel_bulkley": rh.herschel_bulkley,
        "cross": rh.cross_viscosity,
    }[model]
    result = rh.fit_flow(x, fun(x, *parameters), model)
    np.testing.assert_allclose(list(result.parameters.values()), parameters, rtol=1e-4, atol=1e-6)
    assert result.metrics["rmse"] < 1e-5


def test_oscillatory_units_and_crossover():
    out = rh.oscillatory([2], [3], [4])
    assert out.complex_modulus_pa.iloc[0] == 5
    assert out.complex_viscosity_pa_s.iloc[0] == 2.5
    assert out.tan_delta.iloc[0] == pytest.approx(4 / 3)
    assert rh.crossover_points([20, 30, 40], [1, 3, 5], [3, 3, 3]) == [30]
    assert rh.crossover_points([20, 30], [1, 5], [3, 3]) == [25]
    assert rh.crossover_points([20, 30], [4, 5], [3, 3]) == []
    with pytest.raises(ValueError, match="interval"):
        rh.crossover_points([20, 30], [3, 3], [3, 3])


def test_lvr_and_hysteresis():
    r = rh.lvr_limit([0.01, 0.02, 0.05, 0.1, 0.2], [100, 101, 99, 98, 80])
    assert r["last_within_tolerance"] == 0.1
    assert r["first_outside_tolerance"] == 0.2
    assert not rh.lvr_limit([1, 2, 3, 4], [100] * 4)["limit_observed"]
    assert rh.hysteresis_area([0, 1, 2], [3, 4, 5], [1, 2, 3]) == 4


@pytest.mark.parametrize(
    "call",
    [
        lambda: rh.oscillatory([0], [1], [1]),
        lambda: rh.oscillatory([1], [0], [1]),
        lambda: rh.fit_flow([1, 2, 3], [1, np.nan, 4]),
        lambda: rh.fit_flow([1, 1, 1], [1, 2, 3]),
        lambda: rh.lvr_limit([1, 2, 3, 4], [100, 50, 20, 10]),
        lambda: rh.crossover_points([2, 1], [1, 2], [2, 1]),
        lambda: rh.hysteresis_area([2, 1], [1, 2], [2, 1]),
    ],
)
def test_rheology_rejections(call):
    with pytest.raises(ValueError):
        call()


@pytest.mark.parametrize(
    "model,k,n",
    [
        ("zero_order", 0.02, 1),
        ("first_order", 0.06, 1),
        ("higuchi", 0.12, 0.5),
        ("peppas", 0.1, 0.65),
    ],
)
def test_release_recovery(model, k, n):
    t = np.linspace(0, 20, 21)
    y = -np.expm1(-k * t) if model == "first_order" else k * t**n
    r = release.fit_release(t, y, model)
    assert r.parameters["k"] == pytest.approx(k, rel=1e-5)
    if model == "peppas":
        assert r.parameters["n"] == pytest.approx(n, rel=1e-5)
        assert (r.observations.observed <= 0.6).all()
        assert (r.observations.time_h > 0).all()
        assert r.metrics["n"] < len(t)
    assert r.metrics["r_squared"] == pytest.approx(1)


def test_sampling_correction_mass_balance():
    np.testing.assert_allclose(
        release.sampling_corrected_fraction([1, 2, 3], 10, 1, 100), [0.1, 0.21, 0.33]
    )


@pytest.mark.parametrize(
    "t,y,model",
    [
        ([0, 1, 2], [0, 30, 60], "higuchi"),
        ([0, 1, 1], [0, 0.1, 0.2], "higuchi"),
        ([0, 1, 2], [0.1, 0.2, 0.3], "higuchi"),
        ([0, 1, 2, 3], [0, 0.7, 0.8, 0.9], "peppas"),
        ([0, 1, 2], [0, np.nan, 0.2], "higuchi"),
    ],
)
def test_release_rejections(t, y, model):
    with pytest.raises(ValueError):
        release.fit_release(t, y, model)
