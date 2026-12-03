import pytest

from platform_optimization.engine import analyze


def test_analytic_two_asset_minimum_variance_and_turnover(example):
    r = analyze(example)
    assert (
        r["status"] == "optimal_within_tolerance"
        and r["weights"]["A"] == pytest.approx(9 / 13, abs=1e-6)
        and sum(r["weights"].values()) == pytest.approx(1)
    )
    example["max_turnover"] = "0"
    r = analyze(example)
    assert r["weights"] == pytest.approx({"A": 0.5, "B": 0.5}, abs=1e-8)
    example["max_turnover"] = "2"
    example["expected_returns"] = [".01", ".1"]
    example["target_return"] = ".2"
    assert analyze(example)["status"] == "infeasible"
    example["target_return"] = ".06"
    assert analyze(example)["expected_return"] >= 0.06 - 1e-7
    example["covariance"] = [["0", "0"], ["0", "0"]]
    example["target_return"] = None
    assert analyze(example)["weights"]["B"] == pytest.approx(1, abs=1e-6)


@pytest.mark.parametrize(
    "mutation", ["duplicate", "dimension", "psd", "symmetry", "bounds", "current"]
)
def test_invalid_optimization_problem(example, mutation):
    if mutation == "duplicate":
        example["assets"] = ["A", "A"]
    elif mutation == "dimension":
        example["expected_returns"] = ["0"]
    elif mutation == "psd":
        example["covariance"][0][0] = "-1"
    elif mutation == "symmetry":
        example["covariance"][0][1] = ".1"
    elif mutation == "bounds":
        example["lower_bounds"][0] = "-1"
    else:
        example["current_weights"] = ["0", "0"]
    with pytest.raises(ValueError):
        analyze(example)


def test_solver_failures_do_not_publish_weights(example, monkeypatch):
    import types

    import platform_optimization.engine as engine

    original = engine.linprog
    monkeypatch.setattr(
        engine, "linprog", lambda *a, **kw: types.SimpleNamespace(status=4, success=False)
    )
    assert analyze(example)["status"] == "solver_failure"
    monkeypatch.setattr(engine, "linprog", original)
    monkeypatch.setattr(
        engine, "minimize", lambda function, x, **kw: types.SimpleNamespace(success=False, x=x)
    )
    assert analyze(example)["status"] == "not_converged"
