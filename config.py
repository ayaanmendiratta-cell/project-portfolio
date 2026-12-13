# Project configuration
TICKERS = {
    "RELIANCE.NS": "Reliance Industries",
    "TCS.NS": "Tata Consultancy Services",
    "INFY.NS": "Infosys",
    "HDFCBANK.NS": "HDFC Bank",
    "ICICIBANK.NS": "ICICI Bank",
}

LOOKBACK_PERIOD = "5y"
TRADING_DAYS = 252
RISK_FREE_RATE = 0.065  # Illustrative annual risk-free rate; update before interpreting results.
MAX_WEIGHT = 1.0        # Long-only, fully invested portfolio.
FRONTIER_POINTS = 40
RANDOM_PORTFOLIOS = 5000
CONFIDENCE_LEVEL = 0.95
