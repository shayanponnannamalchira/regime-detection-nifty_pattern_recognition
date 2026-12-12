"""
NIFTY 50 constituents (Yahoo Finance symbols).

IMPORTANT - survivorship bias: this is an APPROXIMATE list of current and recent
constituents (2024-2026). Index membership changes every six months and tickers get
renamed/merged (Zomato -> ETERNAL; after the Oct-2025 Tata Motors demerger the old
TATAMOTORS.NS history continues as TMPV.NS, passenger vehicles). Historical membership is not
available from Yahoo, so we only use constituents for *market-structure*
features (correlation, volume) and trade only the index itself.
The loader silently skips symbols that fail to download and reports coverage.
"""

NIFTY50 = [
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK",
    "BAJAJ-AUTO", "BAJFINANCE", "BAJAJFINSV", "BEL", "BHARTIARTL",
    "CIPLA", "COALINDIA", "DRREDDY", "EICHERMOT", "GRASIM",
    "HCLTECH", "HDFCBANK", "HDFCLIFE", "HEROMOTOCO", "HINDALCO",
    "HINDUNILVR", "ICICIBANK", "INDUSINDBK", "INFY", "ITC",
    "JSWSTEEL", "KOTAKBANK", "LT", "M&M", "MARUTI",
    "NESTLEIND", "NTPC", "ONGC", "POWERGRID", "RELIANCE",
    "SBILIFE", "SBIN", "SHRIRAMFIN", "SUNPHARMA", "TATACONSUM",
    "TMPV", "TATASTEEL", "TCS", "TECHM", "TITAN",
    "TRENT", "ULTRACEMCO", "WIPRO", "BPCL", "BRITANNIA",
    # recent entrants: short histories, so the coverage filter normally drops them
    "ETERNAL", "JIOFIN", "INDIGO", "MAXHEALTH",
]

NIFTY50_YF = [t + ".NS" for t in NIFTY50]
