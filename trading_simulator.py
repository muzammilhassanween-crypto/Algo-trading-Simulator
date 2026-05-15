"""
=============================================================================
  Algorithmic Trading Strategy Simulator
  Author  : Muzammil Hassan
  GitHub  : github.com/muzammilhassan   <- update this
  Uni     : Middlesex University London | BSc Computer Science (First Class)
  Stack   : Python · pandas · yfinance · matplotlib · numpy
=============================================================================

Backtests two quantitative strategies across 50+ real equities:
  1. Moving Average Crossover  (Golden Cross / Death Cross)
  2. RSI Mean-Reversion        (Oversold / Overbought signals)

Key output metrics
------------------
  - Total return (%)
  - Sharpe Ratio
  - Maximum drawdown (%)
  - Win rate (%)
  - Equity curve vs Buy-and-Hold benchmark

Usage
-----
  pip install yfinance pandas numpy matplotlib
  python trading_simulator.py
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import yfinance as yf
from datetime import datetime, timedelta


# ── Configuration ─────────────────────────────────────────────────────────────

EQUITIES = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA", "JPM", "META",
    "NFLX", "AMD",  "INTC", "CRM",  "PYPL", "DIS",  "BA",  "GS",
    "UBER", "SNOW", "PLTR", "COIN", "ABNB", "DASH", "DKNG","PENN",
    "ZM",   "PTON", "FCEL", "PLUG", "BLNK", "SPCE", "RBLX","RIVN",
    "SOFI", "LCID", "HOOD", "AFRM", "OPEN", "BYND", "WISH","UWMC",
    "RKT",  "PSTH", "CCIV", "SKLZ", "CLOV", "IDEX", "MVIS","NKLA",
    "WKHS", "BABA",
]

START_DATE  = (datetime.today() - timedelta(days=730)).strftime("%Y-%m-%d")
END_DATE    = datetime.today().strftime("%Y-%m-%d")
INITIAL_CAPITAL = 10_000          # USD

# Moving Average Crossover params
MA_FAST  = 20
MA_SLOW  = 50

# RSI params
RSI_PERIOD    = 14
RSI_OVERSOLD  = 30
RSI_OVERBOUGHT = 70


# ── Data Layer ─────────────────────────────────────────────────────────────────

def fetch_prices(ticker: str) -> pd.Series:
    """Download adjusted close prices for a single ticker."""
    df = yf.download(ticker, start=START_DATE, end=END_DATE,
                     auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"No data returned for {ticker}")
    return df["Close"].squeeze().dropna()


# ── Indicators ─────────────────────────────────────────────────────────────────

def compute_sma(prices: pd.Series, window: int) -> pd.Series:
    return prices.rolling(window).mean()


def compute_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    delta  = prices.diff()
    gain   = delta.clip(lower=0)
    loss   = -delta.clip(upper=0)
    avg_g  = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_l  = loss.ewm(com=period - 1, min_periods=period).mean()
    rs     = avg_g / avg_l
    return 100 - (100 / (1 + rs))


# ── Strategies ─────────────────────────────────────────────────────────────────

def strategy_ma_crossover(prices: pd.Series,
                           fast: int = MA_FAST,
                           slow: int = MA_SLOW) -> pd.Series:
    """
    Signal = +1 (long) when fast SMA crosses above slow SMA.
    Signal = -1 (flat / exit) when fast SMA crosses below slow SMA.
    """
    fast_ma = compute_sma(prices, fast)
    slow_ma = compute_sma(prices, slow)
    signal  = np.where(fast_ma > slow_ma, 1, -1)
    return pd.Series(signal, index=prices.index)


def strategy_rsi(prices: pd.Series,
                 period: int     = RSI_PERIOD,
                 oversold: int   = RSI_OVERSOLD,
                 overbought: int = RSI_OVERBOUGHT) -> pd.Series:
    """
    Signal = +1 (long)  when RSI < oversold threshold.
    Signal = -1 (exit)  when RSI > overbought threshold.
    Position is held between crossings.
    """
    rsi    = compute_rsi(prices, period)
    signal = pd.Series(0, index=prices.index)
    pos    = 0
    for i in range(len(rsi)):
        if rsi.iloc[i] < oversold:
            pos = 1
        elif rsi.iloc[i] > overbought:
            pos = -1
        signal.iloc[i] = pos
    return signal


# ── Backtester ─────────────────────────────────────────────────────────────────

def backtest(prices: pd.Series, signal: pd.Series,
             capital: float = INITIAL_CAPITAL) -> dict:
    """
    Event-driven backtester.
    Enters long at next open (approximated as same close) on signal flip to +1.
    Exits fully on signal flip to -1.
    No leverage, no short selling, no transaction costs.
    """
    cash     = capital
    holdings = 0.0
    position = 0          # 0 = flat, 1 = long
    equity   = []
    trades   = []
    entry_px = 0.0

    for i in range(len(prices)):
        px  = prices.iloc[i]
        sig = signal.iloc[i]

        # Entry
        if sig == 1 and position == 0:
            holdings  = cash / px
            cash      = 0.0
            position  = 1
            entry_px  = px

        # Exit
        elif sig == -1 and position == 1:
            cash      = holdings * px
            holdings  = 0.0
            position  = 0
            trades.append(px > entry_px)   # True = profitable trade

        equity.append(cash + holdings * px)

    # Close any open position at last price
    if position == 1:
        cash = holdings * prices.iloc[-1]
    equity_series = pd.Series(equity, index=prices.index)

    # ── Performance metrics ──
    total_return = (equity_series.iloc[-1] / capital - 1) * 100
    bh_return    = (prices.iloc[-1] / prices.iloc[0] - 1) * 100

    daily_rets   = equity_series.pct_change().dropna()
    sharpe       = (daily_rets.mean() / daily_rets.std()) * np.sqrt(252) \
                   if daily_rets.std() != 0 else 0.0

    rolling_max  = equity_series.cummax()
    drawdown     = (equity_series - rolling_max) / rolling_max
    max_drawdown = drawdown.min() * 100

    win_rate     = (sum(trades) / len(trades) * 100) if trades else 0.0
    bh_equity    = capital * (prices / prices.iloc[0])

    return {
        "equity"       : equity_series,
        "bh_equity"    : bh_equity,
        "total_return" : total_return,
        "bh_return"    : bh_return,
        "sharpe"       : sharpe,
        "max_drawdown" : max_drawdown,
        "win_rate"     : win_rate,
        "n_trades"     : len(trades),
        "signal"       : signal,
    }


# ── Plotting ───────────────────────────────────────────────────────────────────

def plot_results(ticker: str, prices: pd.Series, result: dict,
                 strategy_name: str) -> None:
    fig = plt.figure(figsize=(14, 9), facecolor="#0d1117")
    gs  = gridspec.GridSpec(3, 1, height_ratios=[1.8, 1, 1], hspace=0.45)

    text_color  = "#e6edf3"
    grid_color  = "#21262d"
    accent_blue = "#378ADD"
    accent_gray = "#888780"
    accent_grn  = "#1D9E75"
    accent_red  = "#D85A30"

    ax_style = dict(facecolor="#0d1117", tick_params=dict(colors=text_color))

    # ── Panel 1: Equity curve ──────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0])
    ax1.set_facecolor("#0d1117")
    ax1.plot(result["equity"],    color=accent_blue, lw=1.8,
             label="Strategy equity")
    ax1.plot(result["bh_equity"], color=accent_gray, lw=1.2,
             linestyle="--", label="Buy & hold")
    ax1.set_title(f"{ticker}  ·  {strategy_name}  ·  Equity Curve",
                  color=text_color, fontsize=13, pad=10)
    ax1.set_ylabel("Portfolio value (USD)", color=text_color, fontsize=10)
    ax1.tick_params(colors=text_color)
    ax1.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax1.grid(color=grid_color, linewidth=0.5)
    ax1.legend(facecolor="#161b22", labelcolor=text_color, fontsize=9)
    for spine in ax1.spines.values():
        spine.set_edgecolor(grid_color)

    # ── Panel 2: Price + signals ───────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor("#0d1117")
    ax2.plot(prices, color=accent_grn, lw=1.4, label="Close price")

    # Mark buy signals (transitions from flat → long)
    sig   = result["signal"]
    buys  = prices[(sig == 1) & (sig.shift(1) != 1)]
    sells = prices[(sig == -1) & (sig.shift(1) != -1)]
    ax2.scatter(buys.index,  buys.values,  marker="^", color=accent_grn,
                s=55, zorder=5, label="Buy")
    ax2.scatter(sells.index, sells.values, marker="v", color=accent_red,
                s=55, zorder=5, label="Sell")

    ax2.set_title("Price & Trade Signals", color=text_color,
                  fontsize=11, pad=8)
    ax2.set_ylabel("Price (USD)", color=text_color, fontsize=10)
    ax2.tick_params(colors=text_color)
    ax2.grid(color=grid_color, linewidth=0.5)
    ax2.legend(facecolor="#161b22", labelcolor=text_color, fontsize=9)
    for spine in ax2.spines.values():
        spine.set_edgecolor(grid_color)

    # ── Panel 3: Drawdown ──────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[2])
    ax3.set_facecolor("#0d1117")
    rolling_max = result["equity"].cummax()
    dd = (result["equity"] - rolling_max) / rolling_max * 100
    ax3.fill_between(dd.index, dd, 0, color=accent_red, alpha=0.6)
    ax3.plot(dd, color=accent_red, lw=0.8)
    ax3.set_title("Drawdown (%)", color=text_color, fontsize=11, pad=8)
    ax3.set_ylabel("Drawdown (%)", color=text_color, fontsize=10)
    ax3.tick_params(colors=text_color)
    ax3.grid(color=grid_color, linewidth=0.5)
    for spine in ax3.spines.values():
        spine.set_edgecolor(grid_color)

    # ── Metrics annotation ─────────────────────────────────────────────────
    metrics_text = (
        f"Total Return: {result['total_return']:+.1f}%   |   "
        f"B&H Return: {result['bh_return']:+.1f}%   |   "
        f"Sharpe: {result['sharpe']:.2f}   |   "
        f"Max Drawdown: {result['max_drawdown']:.1f}%   |   "
        f"Win Rate: {result['win_rate']:.0f}%   |   "
        f"Trades: {result['n_trades']}"
    )
    fig.text(0.5, 0.01, metrics_text, ha="center", fontsize=9,
             color=text_color, style="italic")

    plt.savefig(f"{ticker}_{strategy_name.replace(' ','_')}.png",
                dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.show()
    print(f"\n  Chart saved → {ticker}_{strategy_name.replace(' ','_')}.png")


# ── Bulk scanner ───────────────────────────────────────────────────────────────

def scan_all_equities(strategy: str = "ma") -> pd.DataFrame:
    """
    Run backtest across all 50 equities and return a ranked summary DataFrame.
    strategy: 'ma' for Moving Average Crossover, 'rsi' for RSI Mean-Reversion.
    """
    results = []
    print(f"\n  Scanning {len(EQUITIES)} equities  [{strategy.upper()} strategy]")
    print("  " + "─" * 55)

    for i, ticker in enumerate(EQUITIES, 1):
        try:
            prices = fetch_prices(ticker)
            sig    = (strategy_ma_crossover(prices)
                      if strategy == "ma"
                      else strategy_rsi(prices))
            r      = backtest(prices, sig)
            results.append({
                "Ticker"        : ticker,
                "Return (%)"    : round(r["total_return"], 2),
                "B&H Return (%)": round(r["bh_return"],    2),
                "Sharpe"        : round(r["sharpe"],        2),
                "Max DD (%)"    : round(r["max_drawdown"],  2),
                "Win Rate (%)"  : round(r["win_rate"],      1),
                "Trades"        : r["n_trades"],
            })
            print(f"  [{i:02d}/{len(EQUITIES)}] {ticker:<6}  "
                  f"Return: {r['total_return']:+6.1f}%  "
                  f"Sharpe: {r['sharpe']:.2f}")
        except Exception as e:
            print(f"  [{i:02d}/{len(EQUITIES)}] {ticker:<6}  SKIPPED ({e})")

    df = pd.DataFrame(results).sort_values("Sharpe", ascending=False)
    print("\n  ── Top 10 by Sharpe Ratio ──")
    print(df.head(10).to_string(index=False))
    df.to_csv(f"scan_results_{strategy}.csv", index=False)
    print(f"\n  Full results saved → scan_results_{strategy}.csv")
    return df


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Algorithmic Trading Strategy Simulator")
    print("  Muzammil Hassan · Middlesex University London")
    print("=" * 60)

    # ── Single ticker deep-dive ──
    TICKER   = "NVDA"
    STRATEGY = "ma"          # "ma" or "rsi"

    print(f"\n  Fetching data for {TICKER}  ({START_DATE} → {END_DATE})")
    prices = fetch_prices(TICKER)
    print(f"  {len(prices):,} daily data points loaded")

    if STRATEGY == "ma":
        signal        = strategy_ma_crossover(prices, MA_FAST, MA_SLOW)
        strategy_name = f"MA Crossover ({MA_FAST}/{MA_SLOW})"
    else:
        signal        = strategy_rsi(prices, RSI_PERIOD,
                                     RSI_OVERSOLD, RSI_OVERBOUGHT)
        strategy_name = f"RSI ({RSI_PERIOD}, {RSI_OVERSOLD}/{RSI_OVERBOUGHT})"

    result = backtest(prices, signal)

    print(f"\n  ── {strategy_name} Results ──")
    print(f"  Total Return    : {result['total_return']:+.2f}%")
    print(f"  B&H Return      : {result['bh_return']:+.2f}%")
    print(f"  Sharpe Ratio    : {result['sharpe']:.2f}")
    print(f"  Max Drawdown    : {result['max_drawdown']:.2f}%")
    print(f"  Win Rate        : {result['win_rate']:.1f}%")
    print(f"  Number of trades: {result['n_trades']}")

    plot_results(TICKER, prices, result, strategy_name)

    # ── Uncomment to run the full 50-equity scan ──
    # scan_all_equities(strategy="ma")
    # scan_all_equities(strategy="rsi")


if __name__ == "__main__":
    main()
