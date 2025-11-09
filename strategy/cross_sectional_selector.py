"""
Cross-Sectional Stock Selector
Selects top N stocks based on factor values
"""
import pandas as pd
import numpy as np
from typing import List, Dict


class CrossSectionalSelector:
    """Select stocks based on cross-sectional factor ranking"""

    def __init__(self, top_n: int = 8):
        """
        Args:
            top_n: Number of top stocks to select
        """
        self.top_n = top_n

    def select_stocks(self, factor_df: pd.DataFrame, rebalance_date: pd.Timestamp,
                     session: str = 'PM') -> List[str]:
        """
        Select top N stocks based on factor values

        Args:
            factor_df: DataFrame with columns [symbol, date, session, factor_value]
            rebalance_date: Date to select stocks
            session: 'AM' or 'PM'

        Returns:
            List of selected stock symbols
        """
        # Filter to rebalance date and session
        date_data = factor_df[
            (factor_df['date'] == rebalance_date) &
            (factor_df['session'] == session)
        ].copy()

        if len(date_data) == 0:
            print(f"Warning: No data available for {rebalance_date} {session}")
            return []

        # Remove NaN values
        date_data = date_data.dropna(subset=['factor_value'])

        if len(date_data) < self.top_n:
            print(f"Warning: Only {len(date_data)} stocks available, less than {self.top_n}")

        # Rank and select top N
        date_data = date_data.sort_values('factor_value', ascending=False)
        selected_stocks = date_data.head(self.top_n)['symbol'].tolist()

        return selected_stocks

    def generate_selection_history(self, factor_df: pd.DataFrame,
                                   start_date: pd.Timestamp,
                                   end_date: pd.Timestamp,
                                   rebalance_freq: int = 20,
                                   session: str = 'PM') -> pd.DataFrame:
        """
        Generate stock selection history for backtesting

        Args:
            factor_df: DataFrame with factor values
            start_date: Start date for selection
            end_date: End date for selection
            rebalance_freq: Rebalance frequency in trading days
            session: Session to use for selection ('AM' or 'PM')

        Returns:
            DataFrame with columns [rebalance_date, symbol, factor_value, rank]
        """
        # Get all unique dates
        all_dates = sorted(factor_df['date'].unique())
        all_dates = [d for d in all_dates if start_date <= d <= end_date]

        if len(all_dates) == 0:
            raise ValueError(f"No dates found between {start_date} and {end_date}")

        # Generate rebalance dates (every rebalance_freq days)
        rebalance_dates = all_dates[::rebalance_freq]

        selection_history = []

        for rebal_date in rebalance_dates:
            selected_stocks = self.select_stocks(factor_df, rebal_date, session)

            # Get factor values for selected stocks
            date_data = factor_df[
                (factor_df['date'] == rebal_date) &
                (factor_df['session'] == session) &
                (factor_df['symbol'].isin(selected_stocks))
            ].copy()

            date_data['rebalance_date'] = rebal_date
            date_data['rank'] = date_data['factor_value'].rank(ascending=False, method='dense')

            selection_history.append(date_data[['rebalance_date', 'symbol', 'factor_value', 'rank']])

        if len(selection_history) == 0:
            return pd.DataFrame(columns=['rebalance_date', 'symbol', 'factor_value', 'rank'])

        return pd.concat(selection_history, ignore_index=True)

    def get_selection_pool_timeseries(self, factor_df: pd.DataFrame,
                                      start_date: pd.Timestamp,
                                      end_date: pd.Timestamp,
                                      rebalance_freq: int = 20,
                                      session: str = 'PM') -> Dict[pd.Timestamp, List[str]]:
        """
        Get time series of selected stock pools

        Returns:
            Dictionary mapping rebalance_date -> list of selected symbols
        """
        selection_history = self.generate_selection_history(
            factor_df, start_date, end_date, rebalance_freq, session
        )

        # Group by rebalance date
        pool_timeseries = {}
        for rebal_date, group in selection_history.groupby('rebalance_date'):
            pool_timeseries[rebal_date] = group.sort_values('rank')['symbol'].tolist()

        return pool_timeseries

    def analyze_selection_turnover(self, pool_timeseries: Dict[pd.Timestamp, List[str]]) -> pd.DataFrame:
        """
        Analyze turnover rate between rebalance periods

        Returns:
            DataFrame with turnover statistics
        """
        rebalance_dates = sorted(pool_timeseries.keys())
        turnover_stats = []

        for i in range(1, len(rebalance_dates)):
            prev_date = rebalance_dates[i - 1]
            curr_date = rebalance_dates[i]

            prev_pool = set(pool_timeseries[prev_date])
            curr_pool = set(pool_timeseries[curr_date])

            new_stocks = curr_pool - prev_pool
            removed_stocks = prev_pool - curr_pool
            unchanged_stocks = prev_pool & curr_pool

            turnover_rate = len(new_stocks) / len(prev_pool) if len(prev_pool) > 0 else 0

            turnover_stats.append({
                'rebalance_date': curr_date,
                'prev_date': prev_date,
                'new_stocks': len(new_stocks),
                'removed_stocks': len(removed_stocks),
                'unchanged_stocks': len(unchanged_stocks),
                'turnover_rate': turnover_rate,
                'new_symbols': list(new_stocks),
                'removed_symbols': list(removed_stocks)
            })

        return pd.DataFrame(turnover_stats)


if __name__ == "__main__":
    # Test with sample data
    np.random.seed(42)

    # Create sample factor data
    dates = pd.date_range('2024-01-01', periods=100, freq='D')
    symbols = ['AAPL', 'GOOGL', 'MSFT', 'NVDA', 'TSLA', 'AMZN', 'META', 'NFLX', 'AMD', 'INTC']

    factor_data = []
    for date in dates:
        for session in ['AM', 'PM']:
            for symbol in symbols:
                factor_data.append({
                    'symbol': symbol,
                    'date': date.date(),
                    'session': session,
                    'factor_value': np.random.randn() + (hash(symbol) % 100) / 100
                })

    factor_df = pd.DataFrame(factor_data)

    # Test selector
    selector = CrossSectionalSelector(top_n=8)

    # Generate selection history
    selection_history = selector.generate_selection_history(
        factor_df,
        start_date=dates[0].date(),
        end_date=dates[-1].date(),
        rebalance_freq=20,
        session='PM'
    )

    print("Selection History:")
    print(selection_history.head(20))

    # Get pool timeseries
    pool_timeseries = selector.get_selection_pool_timeseries(
        factor_df,
        start_date=dates[0].date(),
        end_date=dates[-1].date(),
        rebalance_freq=20,
        session='PM'
    )

    print("\n\nPool Timeseries:")
    for date, stocks in list(pool_timeseries.items())[:3]:
        print(f"{date}: {stocks}")

    # Analyze turnover
    turnover_df = selector.analyze_selection_turnover(pool_timeseries)
    print("\n\nTurnover Analysis:")
    print(turnover_df)
