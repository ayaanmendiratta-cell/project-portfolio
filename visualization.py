"""Charts for portfolio analysis."""
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns


def create_charts(frontier, random_portfolios, max_sharpe_stats,
                  min_vol_stats, correlation, output_dir="outputs"):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    scatter = ax.scatter(
        random_portfolios["volatility"] * 100,
        random_portfolios["expected_return"] * 100,
        c=random_portfolios["sharpe_ratio"],
        cmap="viridis",
        alpha=0.35,
        s=12,
        label="Simulated portfolios",
    )
    ax.plot(
        frontier["volatility"] * 100,
        frontier["expected_return"] * 100,
        linewidth=2.5,
        label="Optimized efficient frontier",
    )
    ax.scatter(
        max_sharpe_stats[1] * 100, max_sharpe_stats[0] * 100,
        marker="*", s=240, label="Maximum Sharpe"
    )
    ax.scatter(
        min_vol_stats[1] * 100, min_vol_stats[0] * 100,
        marker="X", s=120, label="Minimum volatility"
    )
    fig.colorbar(scatter, ax=ax, label="Sharpe ratio")
    ax.set(
        title="Portfolio Opportunity Set and Efficient Frontier",
        xlabel="Annualized volatility (%)",
        ylabel="Annualized expected return (%)",
    )
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "efficient_frontier.png", dpi=250)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(correlation, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, square=True, ax=ax)
    ax.set_title("Asset Return Correlation Matrix")
    fig.tight_layout()
    fig.savefig(output / "correlation_heatmap.png", dpi=250)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    names = ["Minimum Volatility", "Maximum Sharpe"]
    returns = [min_vol_stats[0] * 100, max_sharpe_stats[0] * 100]
    vols = [min_vol_stats[1] * 100, max_sharpe_stats[1] * 100]
    x = range(len(names))
    width = 0.35
    ax.bar([i - width/2 for i in x], returns, width, label="Expected return (%)")
    ax.bar([i + width/2 for i in x], vols, width, label="Volatility (%)")
    ax.set_xticks(list(x), names)
    ax.set_title("Optimized Portfolio Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "portfolio_comparison.png", dpi=250)
    plt.close(fig)
