"""Long-only convex quadratic allocation with LP feasibility and independent postchecks."""

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, minimize

from .common import num, obj, precision, rows, text


@precision
def analyze(request):
    obj(
        request,
        [
            "assets",
            "expected_returns",
            "covariance",
            "lower_bounds",
            "upper_bounds",
            "risk_aversion",
            "target_return",
            "current_weights",
            "max_turnover",
        ],
    )
    assets = [text(a) for a in rows(request["assets"], maximum=30)]
    n = len(assets)
    if len(set(assets)) != n:
        raise ValueError("Unique asset IDs required")
    vectors = []
    for key in ["expected_returns", "lower_bounds", "upper_bounds", "current_weights"]:
        values = [float(num(v)) for v in rows(request[key], maximum=30)]
        if len(values) != n:
            raise ValueError("Matching asset vector dimensions required")
        vectors.append(np.array(values))
    mu, lower, upper, current = vectors
    matrix = np.array(
        [
            [float(num(v)) for v in rows(row, maximum=30)]
            for row in rows(request["covariance"], maximum=30)
        ]
    )
    aversion = float(num(request["risk_aversion"], minimum=0, maximum=10000))
    turnover = float(num(request["max_turnover"], minimum=0, maximum=2))
    target = None if request["target_return"] is None else float(num(request["target_return"]))
    if (
        matrix.shape != (n, n)
        or not np.allclose(matrix, matrix.T, rtol=0, atol=1e-12)
        or np.linalg.eigvalsh(matrix).min() < -1e-10
        or np.any(lower < 0)
        or np.any(upper > 1)
        or np.any(lower > upper)
        or np.any(current < 0)
        or abs(current.sum() - 1) > 1e-9
    ):
        raise ValueError("PSD covariance and valid long-only bounds/current allocation required")
    # Auxiliary u variables encode |w-current| without a nonsmooth objective.
    a = []
    b = []
    for i in range(n):
        row = np.zeros(2 * n)
        row[i] = 1
        row[n + i] = -1
        a.append(row)
        b.append(current[i])
        row = np.zeros(2 * n)
        row[i] = -1
        row[n + i] = -1
        a.append(row)
        b.append(-current[i])
    a.append(np.r_[np.zeros(n), np.ones(n)])
    b.append(turnover)
    if target is not None:
        a.append(np.r_[-mu, np.zeros(n)])
        b.append(-target)
    a = np.array(a)
    b = np.array(b)
    equal = np.r_[np.ones(n), np.zeros(n)][None, :]
    bounds = list(zip(lower, upper, strict=True)) + [(0, 2)] * n
    feasible = linprog(
        np.zeros(2 * n),
        A_ub=a,
        b_ub=b,
        A_eq=equal,
        b_eq=[1],
        bounds=bounds,
        method="highs",
        options={"time_limit": 5},
    )
    if feasible.status == 2:
        return {
            "status": "infeasible",
            "weights": None,
            "message": "Linear budget/bounds/return/turnover constraints infeasible",
        }
    if not feasible.success:
        return {
            "status": "solver_failure",
            "weights": None,
            "message": "Feasibility solver did not certify a solution",
        }

    def objective(x):
        return float(aversion * 0.5 * x[:n] @ matrix @ x[:n] - mu @ x[:n])

    def gradient(x):
        return np.r_[aversion * matrix @ x[:n] - mu, np.zeros(n)]

    result = minimize(
        objective,
        feasible.x,
        jac=gradient,
        method="SLSQP",
        bounds=Bounds([v[0] for v in bounds], [v[1] for v in bounds]),
        constraints=[LinearConstraint(equal, [1], [1]), LinearConstraint(a, -np.inf, b)],
        options={"ftol": 1e-11, "maxiter": 500},
    )
    x = result.x
    w = x[:n]
    tolerance = 1e-7
    valid = (
        result.success
        and np.isfinite(x).all()
        and abs(w.sum() - 1) <= tolerance
        and np.all(w >= lower - tolerance)
        and np.all(w <= upper + tolerance)
        and np.all(a @ x <= b + tolerance)
        and np.abs(w - current).sum() <= turnover + tolerance
        and (target is None or mu @ w >= target - tolerance)
    )
    if not valid:
        return {
            "status": "not_converged",
            "weights": None,
            "message": "Optimization or independent feasibility postcheck failed",
        }
    return {
        "status": "optimal_within_tolerance",
        "weights": {a: float(v) for a, v in zip(assets, w, strict=True)},
        "expected_return": float(mu @ w),
        "variance": float(w @ matrix @ w),
        "turnover_l1": float(np.abs(w - current).sum()),
        "objective": objective(x),
        "tolerance": tolerance,
        "assumptions": "supplied one-period moments, long-only fully invested convex quadratic; no estimated return validity or transaction execution",
    }
