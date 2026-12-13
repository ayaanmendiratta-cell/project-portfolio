"""Run the complete portfolio optimization and risk analysis workflow."""
from pathlib import Path
import numpy as np
import pandas as pd

from config import (
    TICKERS, LOOKBACK_PERIOD, TRADING_DAYS, RISK_FREE_RATE,
    MAX_WEIGHT, FRONTIER_POINTS, RANDOM_PORTFOLIOS, CONFIDENCE_LEVEL
)
from src.data import download_adjusted_prices, calculate_returns
from src.portfolio import (
    annualized_inputs, portfolio_stats, optimize_minimum_volatility,
    optimize_maximum_sharpe, calculate_efficient_frontier,
    historical_risk_metrics,
)
from src.visualization import create_charts


def main():
    output = Path("outputs")
    output.mkdir(exist_ok=True)

    ticker_list = list(TICKERS.keys())
    print("Downloading historical market data...")
    prices = download_adjusted_prices(ticker_list, LOOKBACK_PERIOD)
    returns = calculate_returns(prices)

    # Keep labels for assets actually returned by the data provider.
    asset_names = {ticker: TICKERS[ticker] for ticker in prices.columns}
    prices.to_csv(output / "adjusted_prices.csv")
    returns.to_csv(output / "daily_returns.csv")

    mu, covariance = annualized_inputs(returns, TRADING_DAYS)
    correlation = returns.corr()
    correlation.to_csv(output / "correlation_matrix.csv")

    min_weights = optimize_minimum_volatility(mu.values, covariance.values, MAX_WEIGHT)
    max_weights = optimize_maximum_sharpe(
        mu.values, covariance.values, RISK_FREE_RATE, MAX_WEIGHT
    )

    min_stats = portfolio_stats(min_weights, mu.values, covariance.values, RISK_FREE_RATE)
    max_stats = portfolio_stats(max_weights, mu.values, covariance.values, RISK_FREE_RATE)

    # Portfolio-level historical daily returns using each optimized static weight vector.
    min_daily = returns.values @ min_weights
    max_daily = returns.values @ max_weights
    min_risk = historical_risk_metrics(min_daily, CONFIDENCE_LEVEL, TRADING_DAYS)
    max_risk = historical_risk_metrics(max_daily, CONFIDENCE_LEVEL, TRADING_DAYS)

    summary = pd.DataFrame([
        {
            "Portfolio": "Minimum Volatility",
            "Expected Annual Return": min_stats[0],
            "Annualized Volatility": min_stats[1],
            "Sharpe Ratio": min_stats[2],
            **min_risk,
        },
        {
            "Portfolio": "Maximum Sharpe",
            "Expected Annual Return": max_stats[0],
            "Annualized Volatility": max_stats[1],
            "Sharpe Ratio": max_stats[2],
            **max_risk,
        },
    ])
    summary.to_csv(output / "summary_metrics.csv", index=False)

    weights = pd.DataFrame({
        "Asset": [asset_names[t] for t in prices.columns],
        "Ticker": prices.columns,
        "Minimum Volatility Weight": min_weights,
        "Maximum Sharpe Weight": max_weights,
    })
    weights.to_csv(output / "portfolio_weights.csv", index=False)

    frontier = calculate_efficient_frontier(
        mu.values, covariance.values, FRONTIER_POINTS, MAX_WEIGHT
    )
    frontier.to_csv(output / "efficient_frontier.csv", index=False)

    # Simulated feasible portfolios for visual context; frontier itself is optimized.
    rng = np.random.default_rng(42)
    simulated = []
    for _ in range(RANDOM_PORTFOLIOS):
        w = rng.dirichlet(np.ones(len(mu)))
        ret, vol, sharpe = portfolio_stats(
            w, mu.values, covariance.values, RISK_FREE_RATE
        )
        simulated.append({
            "expected_return": ret,
            "volatility": vol,
            "sharpe_ratio": sharpe,
        })
    simulated = pd.DataFrame(simulated)

    create_charts(
        frontier, simulated, max_stats, min_stats, correlation, output
    )

    print("\n=== Optimized portfolio summary ===")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== Portfolio weights ===")
    print(weights.to_string(index=False, float_format=lambda x: f"{x:.2%}"))
    print(f"\nCompleted. Results and charts are saved in: {output.resolve()}")


if __name__ == "__main__":
    main()
