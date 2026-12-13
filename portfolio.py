"""Portfolio statistics, constrained optimization, and risk measures."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def annualized_inputs(returns: pd.DataFrame, trading_days: int = 252):
    """Estimate annualized arithmetic mean returns and covariance matrix."""
    mu = returns.mean() * trading_days
    cov = returns.cov() * trading_days
    return mu, cov


def portfolio_stats(weights, expected_returns, covariance, risk_free_rate=0.0):
    weights = np.asarray(weights, dtype=float)
    mu = np.asarray(expected_returns, dtype=float)
    cov = np.asarray(covariance, dtype=float)
    annual_return = float(weights @ mu)
    variance = float(weights @ cov @ weights)
    volatility = float(np.sqrt(max(variance, 0.0)))
    sharpe = (annual_return - risk_free_rate) / volatility if volatility > 0 else np.nan
    return annual_return, volatility, sharpe


def _constraints(n_assets):
    return [
        {"type": "eq", "fun": lambda weights: np.sum(weights) - 1.0},
    ]


def optimize_minimum_volatility(expected_returns, covariance, max_weight=1.0):
    n = len(expected_returns)
    bounds = [(0.0, max_weight)] * n
    initial = np.repeat(1.0 / n, n)
    result = minimize(
        lambda w: portfolio_stats(w, expected_returns, covariance)[1],
        initial,
        method="SLSQP",
        bounds=bounds,
        constraints=_constraints(n),
        options={"maxiter": 2000, "ftol": 1e-12},
    )
    if not result.success:
        raise RuntimeError(f"Minimum-volatility optimization failed: {result.message}")
    return result.x


def optimize_maximum_sharpe(expected_returns, covariance, risk_free_rate, max_weight=1.0):
    n = len(expected_returns)
    bounds = [(0.0, max_weight)] * n
    initial = np.repeat(1.0 / n, n)

    def negative_sharpe(weights):
        return -portfolio_stats(weights, expected_returns, covariance, risk_free_rate)[2]

    result = minimize(
        negative_sharpe,
        initial,
        method="SLSQP",
        bounds=bounds,
        constraints=_constraints(n),
        options={"maxiter": 2000, "ftol": 1e-12},
    )
    if not result.success:
        raise RuntimeError(f"Maximum-Sharpe optimization failed: {result.message}")
    return result.x


def calculate_efficient_frontier(expected_returns, covariance, points=40, max_weight=1.0):
    """Trace the minimum-volatility portfolio for each feasible target return."""
    n = len(expected_returns)
    bounds = [(0.0, max_weight)] * n
    constraints = _constraints(n)
    min_target = float(np.min(expected_returns))
    max_target = float(np.max(expected_returns))
    targets = np.linspace(min_target, max_target, points)
    rows = []
    start = np.repeat(1.0 / n, n)

    for target in targets:
        target_constraints = constraints + [
            {"type": "eq", "fun": lambda w, t=target: float(w @ expected_returns) - t}
        ]
        result = minimize(
            lambda w: portfolio_stats(w, expected_returns, covariance)[1],
            start,
            method="SLSQP",
            bounds=bounds,
            constraints=target_constraints,
            options={"maxiter": 2000, "ftol": 1e-11},
        )
        if result.success:
            ret, vol, sharpe = portfolio_stats(
                result.x, expected_returns, covariance
            )
            rows.append({
                "target_return": target,
                "expected_return": ret,
                "volatility": vol,
                "sharpe_ratio": sharpe,
            })
            start = result.x

    if len(rows) < 2:
        raise RuntimeError(
            "Could not trace the efficient frontier. Try fewer assets or check the data."
        )
    return pd.DataFrame(rows)


def historical_risk_metrics(portfolio_daily_returns, confidence=0.95, trading_days=252):
    """Historical VaR, CVaR, annualized volatility, and maximum drawdown."""
    series = pd.Series(portfolio_daily_returns).dropna()
    cutoff = series.quantile(1.0 - confidence)
    tail = series[series <= cutoff]
    wealth = (1.0 + series).cumprod()
    drawdown = wealth / wealth.cummax() - 1.0
    return {
        "Daily Historical VaR": float(-cutoff),
        "Daily Historical CVaR": float(-tail.mean()) if not tail.empty else np.nan,
        "Annualized Volatility": float(series.std() * np.sqrt(trading_days)),
        "Maximum Drawdown": float(drawdown.min()),
    }
