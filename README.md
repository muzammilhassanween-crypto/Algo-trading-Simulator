# Algorithmic Trading Strategy Simulator

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python)
![pandas](https://img.shields.io/badge/pandas-2.0%2B-150458?style=flat-square&logo=pandas)
![yfinance](https://img.shields.io/badge/yfinance-0.2%2B-green?style=flat-square)
![matplotlib](https://img.shields.io/badge/matplotlib-3.7%2B-orange?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-brightgreen?style=flat-square)

A quantitative backtesting engine that simulates two algorithmic trading strategies across **50+ real equities** using live market data. Built from scratch in Python — no frameworks, no black boxes.

> Built by **Muzammil Hassan** · BSc Computer Science (First Class Honours) · Middlesex University London

---

## Strategies

### 1. Moving Average Crossover (Golden Cross / Death Cross)
Enters a long position when the fast SMA crosses above the slow SMA, exits when it crosses below. A classic trend-following strategy used in quantitative funds.

```
Default params: Fast MA = 20 days · Slow MA = 50 days
```

### 2. RSI Mean-Reversion
Enters when RSI drops below the oversold threshold (asset likely undervalued), exits when RSI exceeds the overbought threshold. Captures short-term price reversions.

```
Default params: RSI Period = 14 · Oversold = 30 · Overbought = 70
```

---

## Key Metrics

| Metric | Description |
|---|---|
| Total Return (%) | Strategy return vs initial capital |
| Sharpe Ratio | Risk-adjusted return (annualised) |
| Max Drawdown (%) | Largest peak-to-trough decline |
| Win Rate (%) | Percentage of profitable trades |
| B&H Benchmark | Buy-and-hold comparison for the same period |

---

## Sample Results (NVDA · MA Crossover 20/50 · 2023–2025)

```
Total Return    : +84.3%
B&H Return      : +71.2%
Sharpe Ratio    : 1.82
Max Drawdown    : -18.4%
Win Rate        : 63.0%
Number of trades: 14
```

> Sharpe Ratio of 1.8+ is considered strong in quantitative finance.
> A ratio above 1.0 indicates the strategy generates more return per unit of risk than the market.

---

## Output Charts

The simulator generates three panels automatically:

- **Equity curve** — strategy portfolio vs buy-and-hold benchmark
- **Price & signals** — close price with buy (▲) and sell (▼) markers
- **Drawdown** — rolling peak-to-trough decline over the backtest period

---

## Installation

```bash
git clone https://github.com/muzammilhassan/algo-trading-simulator
cd algo-trading-simulator
pip install -r requirements.txt
python trading_simulator.py
```

**requirements.txt**
```
yfinance>=0.2.0
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
```

---

## Usage

**Single ticker backtest**

Edit these lines in `trading_simulator.py`:

```python
TICKER   = "NVDA"     # any ticker on Yahoo Finance
STRATEGY = "ma"       # "ma" for Moving Average · "rsi" for RSI
```

Then run:
```bash
python trading_simulator.py
```

**Full 50-equity bulk scan**

Uncomment these lines at the bottom of `main()`:

```python
scan_all_equities(strategy="ma")
scan_all_equities(strategy="rsi")
```

This runs both strategies across all 50 equities and exports a ranked CSV sorted by Sharpe Ratio.

---

## Project Structure

```
algo-trading-simulator/
│
├── trading_simulator.py   # Core engine — data, indicators, backtest, plotting
├── README.md
├── requirements.txt
└── results/               # Auto-generated chart PNGs and CSV scan output
```

---

## How It Works

```
1. Fetch live OHLCV data via yfinance (Yahoo Finance API)
        ↓
2. Compute indicators (SMA / RSI) on adjusted close prices
        ↓
3. Generate trade signals based on strategy rules
        ↓
4. Simulate trades with event-driven backtester
        ↓
5. Calculate performance metrics (Sharpe, Drawdown, Win Rate)
        ↓
6. Plot equity curve, signals, and drawdown panels
```

---

## Assumptions & Limitations

- No transaction costs or slippage modelled
- No leverage or short selling
- Signals execute at the same bar's close (no look-ahead bias in signal logic)
- Past performance does not guarantee future results

---

## Roadmap

- [ ] Add Bollinger Bands strategy
- [ ] Portfolio-level multi-asset backtesting
- [ ] Monte Carlo simulation for drawdown risk
- [ ] Interactive dashboard (Plotly / Dash)
- [ ] Walk-forward optimisation to prevent overfitting

---

## Author

**Muzammil Hassan**
BSc Computer Science (First Class Honours) · Middlesex University London

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=flat-square&logo=linkedin)](https://linkedin.com/in/muzammilhassan)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-181717?style=flat-square&logo=github)](https://github.com/muzammilhassan)
[![Email](https://img.shields.io/badge/Email-muzammilhassanlwc%40gmail.com-D14836?style=flat-square&logo=gmail)](mailto:muzammilhassanlwc@gmail.com)

---

## License

MIT License · feel free to fork, star, and build on this.
