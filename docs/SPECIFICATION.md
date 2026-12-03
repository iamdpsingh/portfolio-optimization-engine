# Portfolio Optimization Engine — local v0.1 contract

Supply unique assets, expected returns, symmetric PSD covariance, per-asset long-only lower/upper bounds, current fully invested weights, risk_aversion, optional target_return and max_turnover (L1). LP feasibility with HiGHS checks linear budget/bounds/target/turnover constraints first. Auxiliary nonnegative variables encode absolute turnover. SLSQP minimizes .5×risk_aversion×variance−expected_return using analytic gradients. Independent finite/budget/bound/target/turnover checks must pass at 1e−7 before publishing weights. Return infeasible, solver_failure or not_converged explicitly; never publish unchecked failed weights. Singular PSD matrices are permitted and solutions may not be unique. Inputs are supplied moments, not valid expected-return estimates; no leverage/shorting, integer lots, live rebalancing or optimization-performance guarantee is claimed.

## Common interface

`portfolio-optimization-engine run --file request.json` returns component_id, contract=`local-analysis-v1`, input_sha256 and result. SDK: `platform_optimization.engine.analyze(request)`. Financial inputs are finite exact decimal strings/integers within the documented helper bounds, not bool/binary floats. External decimals are capped at 34 digits/18 exponent places; internal arithmetic uses a 60-digit context. Statistical/solver functions explicitly use binary64. Unknown fields, duplicate JSON keys, nonfinite constants and requests over 10 MiB fail. Invalid/unavailable CLI operations exit 2 with generic redacted errors; SDK errors raise. State failures are not silently converted into successful execution.


## Evidence and rights

[Primary design reference](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html) informs conventions or scope; it is not a claim of complete standard/venue compliance, current rules, data rights or empirical validity. No third-party corpus, personal account or vendor market dataset is redistributed. Source metadata, model assumptions, roles and benchmark/rule choices must be reviewed by the operator. Tests and the executable example define the bounded release contract.
