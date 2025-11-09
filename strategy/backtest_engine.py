"""
Backtesting Engine
20-day rolling window backtest with buy-and-hold benchmark comparison
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')


class BacktestEngine:
    """Backtest engine for cross-sectional + timing strategy"""

    def __init__(self, initial_capital: float = 100000.0,
                 transaction_cost: float = 0.001,  # 0.1% per trade
                 rebalance_period: int = 20):
        """
        Args:
            initial_capital: Starting capital
            transaction_cost: Transaction cost as fraction of trade value
            rebalance_period: Days between rebalancing
        """
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.rebalance_period = rebalance_period

    def calculate_returns(self, price_data: pd.DataFrame,
                         holdings: Dict[str, float],
                         start_date: pd.Timestamp,
                         end_date: pd.Timestamp,
                         session: str = 'PM') -> Dict[str, float]:
        """
        Calculate returns for a portfolio over a period

        Args:
            price_data: DataFrame with [symbol, date, session, open, close]
            holdings: Dict of {symbol: weight}
            start_date: Start date for holding period
            end_date: End date for holding period
            session: Which session to use for prices

        Returns:
            Dict with return statistics
        """
        returns = {}

        for symbol, weight in holdings.items():
            # Get start and end prices
            start_price_data = price_data[
                (price_data['symbol'] == symbol) &
                (price_data['date'] == start_date) &
                (price_data['session'] == session)
            ]

            end_price_data = price_data[
                (price_data['symbol'] == symbol) &
                (price_data['date'] == end_date) &
                (price_data['session'] == session)
            ]

            if len(start_price_data) == 0 or len(end_price_data) == 0:
                returns[symbol] = {
                    'return': 0.0,
                    'start_price': np.nan,
                    'end_price': np.nan,
                    'weight': weight
                }
                continue

            start_price = start_price_data.iloc[0]['close']
            end_price = end_price_data.iloc[0]['close']

            stock_return = (end_price - start_price) / start_price
            returns[symbol] = {
                'return': stock_return,
                'start_price': start_price,
                'end_price': end_price,
                'weight': weight,
                'weighted_return': stock_return * weight
            }

        # Portfolio return
        portfolio_return = sum([r['weighted_return'] for r in returns.values()])

        return {
            'portfolio_return': portfolio_return,
            'stock_returns': returns
        }

    def run_strategy_backtest(self,
                             price_data: pd.DataFrame,
                             selection_history: Dict[pd.Timestamp, List[str]],
                             weight_history: Dict[pd.Timestamp, Dict[str, float]],
                             start_date: pd.Timestamp,
                             end_date: pd.Timestamp) -> pd.DataFrame:
        """
        Run backtest for the strategy

        Args:
            price_data: Price data
            selection_history: Dict mapping rebalance_date -> list of selected stocks
            weight_history: Dict mapping rebalance_date -> {symbol: weight}
            start_date: Backtest start date
            end_date: Backtest end date

        Returns:
            DataFrame with backtest results per period
        """
        # Get all dates
        all_dates = sorted(price_data['date'].unique())
        all_dates = [d for d in all_dates if start_date <= d <= end_date]

        rebalance_dates = sorted(selection_history.keys())
        rebalance_dates = [d for d in rebalance_dates if start_date <= d <= end_date]

        results = []
        capital = self.initial_capital

        for i, rebal_date in enumerate(rebalance_dates):
            # Get holdings for this period
            selected_stocks = selection_history[rebal_date]
            weights = weight_history.get(rebal_date, {})

            # If no weights provided, use equal weight
            if len(weights) == 0:
                weights = {s: 1.0 / len(selected_stocks) for s in selected_stocks}

            # Calculate transaction costs (assume full rebalance)
            if i > 0:
                turnover_cost = capital * self.transaction_cost * 2  # Buy and sell
            else:
                turnover_cost = capital * self.transaction_cost  # Initial purchase only

            capital -= turnover_cost

            # Determine holding period end date
            if i + 1 < len(rebalance_dates):
                period_end = rebalance_dates[i + 1]
            else:
                # Last period: use end_date or rebalance_period days later
                future_dates = [d for d in all_dates if d > rebal_date]
                if len(future_dates) >= self.rebalance_period:
                    period_end = future_dates[self.rebalance_period - 1]
                else:
                    period_end = future_dates[-1] if len(future_dates) > 0 else rebal_date

            # Calculate returns for this period
            period_returns = self.calculate_returns(
                price_data, weights, rebal_date, period_end, session='PM'
            )

            portfolio_return = period_returns['portfolio_return']
            period_profit = capital * portfolio_return
            capital += period_profit

            results.append({
                'rebalance_date': rebal_date,
                'period_end': period_end,
                'holdings': len(selected_stocks),
                'capital': capital,
                'period_return': portfolio_return,
                'period_profit': period_profit,
                'transaction_cost': turnover_cost,
                'selected_stocks': selected_stocks,
                'weights': weights
            })

        return pd.DataFrame(results)

    def run_buyhold_benchmark(self,
                             price_data: pd.DataFrame,
                             benchmark_stocks: List[str],
                             start_date: pd.Timestamp,
                             end_date: pd.Timestamp,
                             rebalance_period: Optional[int] = None) -> pd.DataFrame:
        """
        Run buy-and-hold benchmark strategy

        Args:
            price_data: Price data
            benchmark_stocks: List of stocks to buy and hold (e.g., from first selection)
            start_date: Start date
            end_date: End date
            rebalance_period: If provided, rebalance every N days. If None, pure buy-and-hold

        Returns:
            DataFrame with benchmark results
        """
        all_dates = sorted(price_data['date'].unique())
        all_dates = [d for d in all_dates if start_date <= d <= end_date]

        if rebalance_period is None:
            # Pure buy and hold
            rebalance_dates = [start_date]
        else:
            # Regular rebalancing
            date_idx = [i for i, d in enumerate(all_dates) if d >= start_date]
            rebalance_dates = [all_dates[idx] for idx in date_idx[::rebalance_period]]

        results = []
        capital = self.initial_capital

        # Equal weight portfolio
        weights = {s: 1.0 / len(benchmark_stocks) for s in benchmark_stocks}

        for i, rebal_date in enumerate(rebalance_dates):
            # Transaction costs
            if i > 0:
                turnover_cost = capital * self.transaction_cost * 2
            else:
                turnover_cost = capital * self.transaction_cost

            capital -= turnover_cost

            # Period end
            if i + 1 < len(rebalance_dates):
                period_end = rebalance_dates[i + 1]
            else:
                # Last period
                future_dates = [d for d in all_dates if d > rebal_date]
                if len(future_dates) >= self.rebalance_period:
                    period_end = future_dates[self.rebalance_period - 1]
                else:
                    period_end = future_dates[-1] if len(future_dates) > 0 else rebal_date

            # Calculate returns
            period_returns = self.calculate_returns(
                price_data, weights, rebal_date, period_end, session='PM'
            )

            portfolio_return = period_returns['portfolio_return']
            period_profit = capital * portfolio_return
            capital += period_profit

            results.append({
                'rebalance_date': rebal_date,
                'period_end': period_end,
                'capital': capital,
                'period_return': portfolio_return,
                'period_profit': period_profit,
                'transaction_cost': turnover_cost
            })

        return pd.DataFrame(results)

    def calculate_performance_metrics(self, backtest_results: pd.DataFrame) -> Dict[str, float]:
        """
        Calculate performance metrics from backtest results

        Returns:
            Dict with performance metrics
        """
        if len(backtest_results) == 0:
            return {}

        returns = backtest_results['period_return'].values
        capital_series = backtest_results['capital'].values

        # Total return
        total_return = (capital_series[-1] - self.initial_capital) / self.initial_capital

        # Annualized return (assume 252 trading days per year)
        n_periods = len(returns)
        days_per_period = self.rebalance_period
        years = (n_periods * days_per_period) / 252
        if years > 0:
            annualized_return = (1 + total_return) ** (1 / years) - 1
        else:
            annualized_return = 0

        # Volatility
        returns_std = np.std(returns)
        annualized_vol = returns_std * np.sqrt(252 / days_per_period)

        # Sharpe ratio (assume 0% risk-free rate)
        sharpe_ratio = annualized_return / annualized_vol if annualized_vol > 0 else 0

        # Max drawdown
        cumulative = np.cumprod(1 + returns)
        running_max = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = np.min(drawdown)

        # Win rate
        win_rate = np.mean(returns > 0)

        # Average win/loss
        wins = returns[returns > 0]
        losses = returns[returns < 0]
        avg_win = np.mean(wins) if len(wins) > 0 else 0
        avg_loss = np.mean(losses) if len(losses) > 0 else 0

        return {
            'total_return': total_return,
            'annualized_return': annualized_return,
            'annualized_volatility': annualized_vol,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': abs(avg_win / avg_loss) if avg_loss != 0 else 0,
            'n_periods': n_periods,
            'final_capital': capital_series[-1]
        }

    def compare_strategies(self, strategy_results: pd.DataFrame,
                          benchmark_results: pd.DataFrame) -> pd.DataFrame:
        """
        Compare strategy vs benchmark

        Returns:
            DataFrame with comparison metrics
        """
        strategy_metrics = self.calculate_performance_metrics(strategy_results)
        benchmark_metrics = self.calculate_performance_metrics(benchmark_results)

        comparison = []

        for metric_name in strategy_metrics.keys():
            strategy_val = strategy_metrics[metric_name]
            benchmark_val = benchmark_metrics[metric_name]

            if metric_name in ['max_drawdown', 'annualized_volatility', 'avg_loss']:
                # Lower is better
                improvement = benchmark_val - strategy_val
                improvement_pct = improvement / abs(benchmark_val) if benchmark_val != 0 else 0
            else:
                # Higher is better
                improvement = strategy_val - benchmark_val
                improvement_pct = improvement / abs(benchmark_val) if benchmark_val != 0 else 0

            comparison.append({
                'metric': metric_name,
                'strategy': strategy_val,
                'benchmark': benchmark_val,
                'difference': improvement,
                'improvement_pct': improvement_pct * 100
            })

        return pd.DataFrame(comparison)

    def plot_equity_curves(self, strategy_results: pd.DataFrame,
                          benchmark_results: pd.DataFrame,
                          save_path: Optional[str] = None):
        """
        Plot equity curves for strategy vs benchmark
        """
        try:
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(2, 1, figsize=(12, 8))

            # Equity curve
            axes[0].plot(strategy_results['rebalance_date'],
                        strategy_results['capital'],
                        label='Strategy', linewidth=2)
            axes[0].plot(benchmark_results['rebalance_date'],
                        benchmark_results['capital'],
                        label='Buy & Hold', linewidth=2, linestyle='--')
            axes[0].axhline(y=self.initial_capital, color='gray', linestyle=':', alpha=0.5)
            axes[0].set_ylabel('Capital ($)')
            axes[0].set_title('Equity Curve: Strategy vs Buy & Hold')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)

            # Returns distribution
            axes[1].hist(strategy_results['period_return'], bins=20, alpha=0.5, label='Strategy')
            axes[1].hist(benchmark_results['period_return'], bins=20, alpha=0.5, label='Buy & Hold')
            axes[1].axvline(x=0, color='red', linestyle='--', alpha=0.5)
            axes[1].set_xlabel('Period Return')
            axes[1].set_ylabel('Frequency')
            axes[1].set_title('Return Distribution')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)

            plt.tight_layout()

            if save_path:
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                print(f"Plot saved to {save_path}")

            plt.show()

        except ImportError:
            print("matplotlib not available, skipping plot")


if __name__ == "__main__":
    # Test backtest engine
    print("Testing BacktestEngine...")

    # Create sample data
    dates = pd.date_range('2024-01-01', periods=100, freq='D')
    symbols = ['AAPL', 'GOOGL', 'MSFT', 'NVDA', 'TSLA', 'AMZN', 'META', 'NFLX']

    price_data = []
    for symbol in symbols:
        base_price = 100 + (hash(symbol) % 50)
        for i, date in enumerate(dates):
            for session in ['AM', 'PM']:
                # Add some trend and noise
                trend = 0.001 * i
                noise = 0.02 * np.random.randn()
                price = base_price * (1 + trend + noise)
                price_data.append({
                    'symbol': symbol,
                    'date': date.date(),
                    'session': session,
                    'open': price * 0.99,
                    'close': price
                })

    price_df = pd.DataFrame(price_data)

    # Create sample selection history (rebalance every 20 days)
    rebalance_dates = dates[::20]
    selection_history = {}
    weight_history = {}

    np.random.seed(42)
    for rebal_date in rebalance_dates:
        # Randomly select 8 stocks
        selected = np.random.choice(symbols, size=min(8, len(symbols)), replace=False).tolist()
        selection_history[rebal_date.date()] = selected
        # Equal weight
        weight_history[rebal_date.date()] = {s: 1.0/len(selected) for s in selected}

    # Run backtest
    engine = BacktestEngine(initial_capital=100000, rebalance_period=20)

    strategy_results = engine.run_strategy_backtest(
        price_df,
        selection_history,
        weight_history,
        start_date=dates[0].date(),
        end_date=dates[-1].date()
    )

    print("\nStrategy Results:")
    print(strategy_results[['rebalance_date', 'period_return', 'capital']].head(10))

    # Run benchmark
    benchmark_stocks = selection_history[rebalance_dates[0].date()]
    benchmark_results = engine.run_buyhold_benchmark(
        price_df,
        benchmark_stocks,
        start_date=dates[0].date(),
        end_date=dates[-1].date(),
        rebalance_period=20
    )

    print("\n\nBenchmark Results:")
    print(benchmark_results[['rebalance_date', 'period_return', 'capital']].head(10))

    # Compare
    comparison = engine.compare_strategies(strategy_results, benchmark_results)
    print("\n\nStrategy vs Benchmark:")
    print(comparison)

    # Metrics
    print("\n\nStrategy Metrics:")
    metrics = engine.calculate_performance_metrics(strategy_results)
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
