import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import logging
from dataclasses import dataclass


# --- Config ---
@dataclass
class StrategyConfig:
    start_capital: float = 10000.0
    fee_pct: float = 0.001
    trailing_stop_pct: float = 0.10
    atr_window: int = 14
    volatility_limit: float = 0.07


# --- Logging Setup ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filename='backtest_results.log',
    filemode='w'
)
logger = logging.getLogger("TradingBot")


def run_backtest_with_trailing(df: pd.DataFrame, config: StrategyConfig, ticker: str):
    df = df.copy()
    df['SMA_Short'] = df['Close'].rolling(window=50).mean()
    df['SMA_Long'] = df['Close'].rolling(window=200).mean()
    df.dropna(inplace=True)

    capital = config.start_capital
    position = 0.0
    peak_price = 0.0
    trades = []
    equity_curve = []

    # MDD tracking
    peak_equity = config.start_capital
    max_drawdown = 0.0

    for row in df.itertuples():
        current_price = row.Close

        # EXIT LOGICA
        if position > 0:
            peak_price = max(peak_price, current_price)
            if (row.SMA_Short < row.SMA_Long) or (current_price <= peak_price * (1 - config.trailing_stop_pct)):
                sell_type = 'SELL (Trailing Stop)' if current_price <= peak_price * (
                            1 - config.trailing_stop_pct) else 'SELL (Trend)'
                capital = (position * current_price) * (1 - config.fee_pct)
                trades.append({'date': row.Index, 'price': current_price, 'type': sell_type})

                logger.info(f"[{ticker}] {sell_type} op {row.Index.date()}: Prijs ${current_price:.2f}")

                position = 0.0
                peak_price = 0.0

        # ENTRY LOGICA
        elif position == 0:
            if row.SMA_Short > row.SMA_Long:
                position = (capital * (1 - config.fee_pct)) / current_price
                capital = 0.0
                peak_price = current_price
                trades.append({'date': row.Index, 'price': current_price, 'type': 'BUY'})
                logger.info(f"[{ticker}] BUY op {row.Index.date()}: Prijs ${current_price:.2f}")

        # Equity berekening
        current_equity = capital + (position * current_price)
        equity_curve.append(current_equity)

        peak_equity = max(peak_equity, current_equity)
        drawdown = (peak_equity - current_equity) / peak_equity
        max_drawdown = max(max_drawdown, drawdown)

    df['Equity'] = equity_curve
    metrics = {
        'ROI': ((equity_curve[-1] - config.start_capital) / config.start_capital) * 100,
        'MaxDrawdown': max_drawdown * 100
    }
    return df, trades, metrics


def main():
    tickers = ["BTC-USD", "ETH-USD", "MSTR", "GC=F"]
    config = StrategyConfig()

    # Opzet voor visualisatie
    fig_price, axes_price = plt.subplots(2, 2, figsize=(16, 10))
    axes_price = axes_price.flatten()
    fig_equity, axes_equity = plt.subplots(2, 2, figsize=(16, 10))
    axes_equity = axes_equity.flatten()

    print(f"Start simulatie... Logs worden geschreven naar 'backtest_results.log'")

    for i, ticker in enumerate(tickers):
        print(f"--- Analyseren van: {ticker} ---")
        data = yf.download(ticker, period="5y", interval="1d")
        if isinstance(data.columns, pd.MultiIndex): data.columns = data.columns.get_level_values(0)

        df_result, trades, metrics = run_backtest_with_trailing(data, config, ticker)

        # Grafiek 1: Koers & Trades
        axes_price[i].plot(df_result.index, df_result['Close'], label='Prijs', color='gray', alpha=0.5)
        for trade in trades:
            axes_price[i].scatter(trade['date'], trade['price'],
                                  color='green' if trade['type'] == 'BUY' else 'red',
                                  marker='^' if trade['type'] == 'BUY' else 'v', s=40)
        axes_price[i].set_title(f"{ticker} | ROI: {metrics['ROI']:.1f}% | MDD: {metrics['MaxDrawdown']:.1f}%")

        # Grafiek 2: Kapitaalgroei
        axes_equity[i].plot(df_result.index, df_result['Equity'], label='Portfolio', color='blue')
        axes_equity[i].axhline(y=config.start_capital, color='red', linestyle='--')
        axes_equity[i].set_title(f"{ticker} | Max Drawdown: {metrics['MaxDrawdown']:.1f}%")

    fig_price.suptitle("Koersgrafieken met Transactiemomenten", fontsize=16)
    fig_equity.suptitle("Kapitaalgroei per Asset", fontsize=16)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
