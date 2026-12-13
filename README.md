# Portfolio Optimization and Risk Analysis

A Python project applying **Modern Portfolio Theory (Markowitz)** to a basket of Indian equities. It downloads adjusted historical prices, estimates return and risk, solves constrained portfolio optimization problems, and visualizes the efficient frontier.

## Project objectives

- Collect historical adjusted prices for selected NSE-listed equities.
- Calculate daily and annualized returns, volatility, covariance, and correlation.
- Construct long-only portfolios with fully invested weights.
- Find the global minimum-volatility and maximum-Sharpe portfolios.
- Trace an optimized efficient frontier across target-return levels.
- Estimate historical Value at Risk (VaR), Conditional VaR (CVaR), and maximum drawdown.

## Universe and assumptions

| Company | Yahoo Finance ticker |
|---|---|
| Reliance Industries | `RELIANCE.NS` |
| Tata Consultancy Services | `TCS.NS` |
| Infosys | `INFY.NS` |
| HDFC Bank | `HDFCBANK.NS` |
| ICICI Bank | `ICICIBANK.NS` |

- Five years of historical data, subject to provider availability.
- 252 trading days per year.
- Long-only portfolios; weights range from 0% to 100% and sum to 100%.
- Illustrative annual risk-free rate: 6.5%, configurable in `config.py`.
- Historical estimates are backward-looking, not forecasts.

## Repository structure

```text
project-portfolio/
├── README.md
├── requirements.txt
├── .gitignore
├── config.py
├── main.py
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── portfolio.py
│   └── visualization.py
├── data/
│   └── README.md
└── outputs/
    └── .gitkeep
```

## Setup (macOS)

Python 3.10+ is recommended.

```bash
git clone https://github.com/ayaanmendiratta-cell/project-portfolio.git
cd project-portfolio
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

## Outputs

Running `python main.py` downloads market data and creates:

- Adjusted prices and daily returns (CSV)
- Optimized portfolio weights and summary metrics (CSV)
- Efficient frontier (PNG and CSV)
- Correlation heatmap (PNG)
- Minimum-volatility vs maximum-Sharpe comparison (PNG)

Generated data and charts are saved in `outputs/`.

## Methodology

For annualized expected returns `mu`, covariance matrix `Sigma`, portfolio weights `w`, and risk-free rate `Rf`:

- Expected portfolio return: `w.T @ mu`
- Portfolio volatility: `sqrt(w.T @ Sigma @ w)`
- Sharpe ratio: `(portfolio return - Rf) / portfolio volatility`

The optimizer uses SciPy's SLSQP algorithm subject to full-investment and long-only constraints. The efficient frontier is traced by minimizing volatility at a sequence of target returns. Randomly simulated portfolios are shown only as visual context.

## Limitations

The analysis does not model transaction costs, taxes, liquidity constraints, corporate-action errors, or rebalancing costs. Data availability and estimates can change. Historical performance does not guarantee future results. This project is for educational purposes and is not investment advice.

## Technologies

Python, NumPy, Pandas, yfinance, SciPy, Matplotlib, Seaborn.

## Author

**Ayaan Mendiratta**  
BSc Statistics (Hons) | Financial Modelling | Quantitative Finance
