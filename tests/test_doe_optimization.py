import numpy as np
import pandas as pd
import pytest

from pharma_optimizer import doe
from pharma_optimizer import optimization as opt


def test_factorial_balance_and_fraction_alias():
    f = doe.full_factorial(3)
    np.testing.assert_allclose(f.mean(), 0)
    np.testing.assert_allclose(f.T @ f, np.eye(3) * 8)
    half = doe.half_fraction(4)
    assert len(half) == 8
    np.testing.assert_allclose(half.prod(axis=1), 1)


@pytest.mark.parametrize("k,count", [(3, 15), (4, 27)])
def test_box_behnken_geometry(k, count):
    d = doe.box_behnken(k)
    assert len(d) == count
    assert set((d != 0).sum(axis=1)) == {0, 2}
    assert np.linalg.matrix_rank(opt.quadratic_matrix(d)) == 1 + 2 * k + k * (k - 1) // 2


def test_ccd_rotatable_and_face():
    d = doe.central_composite(3)
    assert d.shape == (19, 3)
    assert d.max().max() == pytest.approx(8**0.25)
    assert doe.central_composite(3, alpha="face").max().max() == 1


def test_mixture_and_decode_randomization():
    mixture = doe.simplex_lattice(3, 2)
    assert len(mixture) == 6
    np.testing.assert_allclose(mixture.sum(axis=1), 1)
    design = doe.full_factorial(2)
    decoded = doe.decode(design, {"x1": (10, 20), "x2": (100, 200)})
    assert decoded.min().tolist() == [10, 100]
    assert decoded.max().tolist() == [20, 200]
    pd.testing.assert_frame_equal(doe.randomize(design), doe.randomize(design))
    assert sorted(doe.randomize(design).standard_run) == [1, 2, 3, 4]


@pytest.mark.parametrize(
    "call",
    [
        lambda: doe.full_factorial(0),
        lambda: doe.full_factorial(9, 5),
        lambda: doe.box_behnken(5),
        lambda: doe.box_behnken(3, 0),
        lambda: doe.half_fraction(2),
        lambda: doe.central_composite(2, alpha="bad"),
        lambda: doe.simplex_lattice(1),
        lambda: doe.decode(doe.full_factorial(1), {"wrong": (0, 1)}),
    ],
)
def test_invalid_designs(call):
    with pytest.raises(ValueError):
        call()


def surface():
    x = doe.central_composite(2, centers=5, alpha="face")
    y = 10 - (x.x1 - 0.25) ** 2 - 2 * (x.x2 + 0.4) ** 2
    return x, y, opt.fit_quadratic(x, y)


def test_quadratic_known_surface_and_optimum():
    x, y, model = surface()
    np.testing.assert_allclose(model.predict(x)["mean"], y, atol=1e-10)
    result = opt.optimize(
        {"yield": model},
        {"yield": {"goal": "maximize", "low": 0, "high": 11}},
        {"x1": (-1, 1), "x2": (-1, 1)},
    )
    assert result["converged"]
    assert result["factors"]["x1"] == pytest.approx(0.25, abs=2e-4)
    assert result["factors"]["x2"] == pytest.approx(-0.4, abs=2e-4)
    assert model.anova().iloc[1]["df"] == len(x) - 6
    assert len(model.diagnostics()) == len(x)


def test_rank_and_prediction_guards():
    x, _y, model = surface()
    with pytest.raises(ValueError, match="Rank"):
        opt.fit_quadratic(pd.DataFrame({"a": range(12), "b": range(12)}), range(12))
    with pytest.raises(ValueError, match="outside"):
        model.predict(pd.DataFrame({"x1": [4], "x2": [0]}))
    with pytest.raises(ValueError, match="names"):
        model.predict(x[["x2", "x1"]])
    with pytest.raises(ValueError, match="replication"):
        model.lack_of_fit()
    with pytest.raises(ValueError, match="vary"):
        opt.fit_quadratic(x, np.ones(len(x)))


def test_lack_of_fit_with_replication():
    x = doe.central_composite(2, centers=6, alpha="face")
    y = 4 + x.x1 + 2 * x.x2 + x.x1**2 + np.random.default_rng(2).normal(0, 0.1, len(x))
    test = opt.fit_quadratic(x, y).lack_of_fit()
    assert test["pure_error_df"] == 5
    assert 0 <= test["p_value"] <= 1


def test_desirability_edges_and_multiresponse():
    np.testing.assert_allclose(
        opt.desirability([-1, 0, 5, 10, 11], "maximize", 0, 10), [0, 0, 0.5, 1, 1]
    )
    np.testing.assert_allclose(opt.desirability([0, 5, 10], "minimize", 0, 10), [1, 0.5, 0])
    np.testing.assert_allclose(opt.desirability([0, 5, 10], "target", 0, 10, 5), [0, 1, 0])
    with pytest.raises(ValueError):
        opt.desirability(2, "target", 0, 1, 5)
    _, _, m = surface()
    with pytest.raises(ValueError, match="positive-desirability"):
        opt.optimize(
            {"a": m},
            {"a": {"goal": "maximize", "low": 100, "high": 101}},
            {"x1": (-1, 1), "x2": (-1, 1)},
        )


def test_weighted_multiresponse_tradeoff():
    x = doe.central_composite(2, centers=5, alpha="face")
    models = {"a": opt.fit_quadratic(x, x.x1), "b": opt.fit_quadratic(x, -x.x1)}
    specifications = {name: {"goal": "maximize", "low": -1, "high": 1} for name in models}
    result = opt.optimize(models, specifications, {"x1": (-1, 1), "x2": (-1, 1)}, weights=[3, 1])
    # Maximize ((1+x)/2)^3 * ((1-x)/2): analytical solution x=0.5.
    assert result["factors"]["x1"] == pytest.approx(0.5, abs=2e-4)
