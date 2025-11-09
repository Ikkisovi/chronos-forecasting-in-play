"""
Main Strategy Orchestration
Combines factor-based selection with Chronos timing for CS strategy
"""
import sys
import os
import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from strategy.factor_engine import FactorEngine
from strategy.cross_sectional_selector import CrossSectionalSelector
from strategy.chronos_predictor import ChronosPredictor, TimingDecisionMaker
from strategy.backtest_engine import BacktestEngine


class IntegratedStrategy:
    """
    Integrated cross-sectional + time-series strategy

    Flow:
    1. Calculate factors from pool_36m.json for all stocks
    2. Cross-sectionally rank and select top N stocks every rebalance period
    3. Use Chronos to predict future returns for selected stocks
    4. Allocate weights based on predictions (timing)
    5. Backtest vs buy-and-hold benchmark
    """

    def __init__(self,
                 factor_file: str = "pool_36m.json",
                 top_n_stocks: int = 8,
                 rebalance_period: int = 20,
                 prediction_horizon: int = 20,
                 lookback_window: int = 60,
                 weighting_strategy: str = "sharpe_weighted",
                 chronos_model: str = "amazon/chronos-bolt-small",
                 initial_capital: float = 100000.0,
                 transaction_cost: float = 0.001):
        """
        Args:
            factor_file: Path to factor definition JSON (pool_36m.json)
            top_n_stocks: Number of stocks to select cross-sectionally
            rebalance_period: Days between rebalancing
            prediction_horizon: Days to predict forward
            lookback_window: Days of history for prediction
            weighting_strategy: How to weight selected stocks
            chronos_model: Chronos model to use
            initial_capital: Starting capital
            transaction_cost: Transaction cost fraction
        """
        self.factor_file = factor_file
        self.top_n_stocks = top_n_stocks
        self.rebalance_period = rebalance_period
        self.prediction_horizon = prediction_horizon
        self.lookback_window = lookback_window
        self.weighting_strategy = weighting_strategy
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost

        # Load factor definition
        with open(factor_file, 'r') as f:
            self.factor_def = json.load(f)

        print(f"Loaded {len(self.factor_def['exprs'])} factor expressions")

        # Initialize components
        self.selector = CrossSectionalSelector(top_n=top_n_stocks)
        self.predictor = ChronosPredictor(model_name=chronos_model)
        self.decision_maker = TimingDecisionMaker()
        self.backtest_engine = BacktestEngine(
            initial_capital=initial_capital,
            transaction_cost=transaction_cost,
            rebalance_period=rebalance_period
        )

    def load_data(self, data_path: str, date_column: str = 'date') -> pd.DataFrame:
        """
        Load data from alphagen pipeline or CSV

        Expected columns: symbol, date, session, open, high, low, close, volume, vwap
        """
        print(f"\nLoading data from {data_path}...")

        if data_path.endswith('.parquet'):
            data = pd.read_parquet(data_path)
        elif data_path.endswith('.csv'):
            data = pd.read_csv(data_path)
        elif os.path.isdir(data_path):
            # Load from feature store directory (partitioned parquet)
            data = pd.read_parquet(data_path)
        else:
            raise ValueError(f"Unsupported data format: {data_path}")

        # Ensure date is proper type
        if date_column in data.columns:
            data[date_column] = pd.to_datetime(data[date_column]).dt.date

        print(f"Loaded {len(data)} rows")
        print(f"Date range: {data[date_column].min()} to {data[date_column].max()}")
        print(f"Symbols: {data['symbol'].nunique()}")

        return data

    def run_full_strategy(self,
                         data: pd.DataFrame,
                         start_date: pd.Timestamp,
                         end_date: pd.Timestamp,
                         use_predictions: bool = True,
                         verbose: bool = True) -> Dict:
        """
        Run the full integrated strategy

        Args:
            data: Input data with OHLCV
            start_date: Backtest start date
            end_date: Backtest end date
            use_predictions: If True, use Chronos predictions for weighting; if False, equal weight
            verbose: Print progress

        Returns:
            Dict with results and metrics
        """
        print("\n" + "=" * 80)
        print("RUNNING INTEGRATED CROSS-SECTIONAL + TIMING STRATEGY")
        print("=" * 80)

        # Step 1: Calculate factors
        if verbose:
            print(f"\n[1/5] Calculating factors from {len(self.factor_def['exprs'])} expressions...")

        factor_engine = FactorEngine(data)
        factor_df = factor_engine.calculate_composite_factor(
            self.factor_def['exprs'],
            self.factor_def['weights']
        )

        if verbose:
            print(f"  Calculated factors for {factor_df['symbol'].nunique()} symbols")

        # Step 2: Cross-sectional selection
        if verbose:
            print(f"\n[2/5] Cross-sectional stock selection (top {self.top_n_stocks})...")

        pool_timeseries = self.selector.get_selection_pool_timeseries(
            factor_df,
            start_date=start_date,
            end_date=end_date,
            rebalance_freq=self.rebalance_period,
            session='PM'
        )

        if verbose:
            print(f"  Generated {len(pool_timeseries)} rebalance periods")
            if len(pool_timeseries) > 0:
                first_date = sorted(pool_timeseries.keys())[0]
                print(f"  First selection ({first_date}): {pool_timeseries[first_date]}")

        # Step 3: Time-series predictions for selected stocks
        weight_history = {}

        if use_predictions:
            if verbose:
                print(f"\n[3/5] Generating Chronos predictions for selected stocks...")

            for rebal_date, selected_stocks in pool_timeseries.items():
                if verbose:
                    print(f"\n  Rebalance date: {rebal_date}")
                    print(f"  Selected stocks: {selected_stocks}")

                # Generate predictions
                predictions = self.predictor.predict_portfolio(
                    data,
                    selected_stocks,
                    pd.Timestamp(rebal_date),
                    prediction_horizon=self.prediction_horizon,
                    lookback_window=self.lookback_window
                )

                if len(predictions) == 0:
                    # Fallback to equal weight
                    weights = {s: 1.0 / len(selected_stocks) for s in selected_stocks}
                else:
                    # Rank and allocate weights
                    ranked_predictions = self.predictor.rank_by_prediction(predictions)
                    weighted_portfolio = self.decision_maker.allocate_weights(
                        ranked_predictions,
                        strategy=self.weighting_strategy
                    )

                    weights = dict(zip(
                        weighted_portfolio['symbol'],
                        weighted_portfolio['weight']
                    ))

                    if verbose:
                        print(f"  Predictions summary:")
                        for _, row in weighted_portfolio.iterrows():
                            print(f"    {row['symbol']}: return={row['mean_return']:.4f}, "
                                  f"sharpe={row['sharpe_estimate']:.4f}, weight={row['weight']:.4f}")

                weight_history[rebal_date] = weights

        else:
            if verbose:
                print(f"\n[3/5] Using equal weights (no predictions)...")

            # Equal weight
            for rebal_date, selected_stocks in pool_timeseries.items():
                weight_history[rebal_date] = {s: 1.0 / len(selected_stocks) for s in selected_stocks}

        # Step 4: Backtest strategy
        if verbose:
            print(f"\n[4/5] Running strategy backtest...")

        strategy_results = self.backtest_engine.run_strategy_backtest(
            data,
            pool_timeseries,
            weight_history,
            start_date=start_date,
            end_date=end_date
        )

        if verbose:
            print(f"  Completed {len(strategy_results)} periods")

        # Step 5: Run buy-and-hold benchmark
        if verbose:
            print(f"\n[5/5] Running buy-and-hold benchmark...")

        # Use first selection as benchmark
        first_date = sorted(pool_timeseries.keys())[0]
        benchmark_stocks = pool_timeseries[first_date]

        benchmark_results = self.backtest_engine.run_buyhold_benchmark(
            data,
            benchmark_stocks,
            start_date=start_date,
            end_date=end_date,
            rebalance_period=self.rebalance_period
        )

        # Calculate metrics and comparison
        strategy_metrics = self.backtest_engine.calculate_performance_metrics(strategy_results)
        benchmark_metrics = self.backtest_engine.calculate_performance_metrics(benchmark_results)
        comparison = self.backtest_engine.compare_strategies(strategy_results, benchmark_results)

        # Print results
        print("\n" + "=" * 80)
        print("RESULTS SUMMARY")
        print("=" * 80)

        print("\nSTRATEGY PERFORMANCE:")
        for k, v in strategy_metrics.items():
            print(f"  {k:25s}: {v:10.4f}")

        print("\n\nBENCHMARK PERFORMANCE (Buy & Hold):")
        for k, v in benchmark_metrics.items():
            print(f"  {k:25s}: {v:10.4f}")

        print("\n\nCOMPARISON (Strategy vs Benchmark):")
        print(comparison.to_string(index=False))

        # Check if beat benchmark
        if strategy_metrics['total_return'] > benchmark_metrics['total_return']:
            print("\n✓ SUCCESS: Strategy beat buy-and-hold benchmark!")
            print(f"  Excess return: {(strategy_metrics['total_return'] - benchmark_metrics['total_return']) * 100:.2f}%")
        else:
            print("\n✗ Strategy underperformed buy-and-hold benchmark")
            print(f"  Shortfall: {(benchmark_metrics['total_return'] - strategy_metrics['total_return']) * 100:.2f}%")

        return {
            'strategy_results': strategy_results,
            'benchmark_results': benchmark_results,
            'strategy_metrics': strategy_metrics,
            'benchmark_metrics': benchmark_metrics,
            'comparison': comparison,
            'pool_timeseries': pool_timeseries,
            'weight_history': weight_history,
            'factor_df': factor_df
        }

    def save_results(self, results: Dict, output_dir: str = "strategy_results"):
        """Save results to disk"""
        os.makedirs(output_dir, exist_ok=True)

        # Save dataframes
        results['strategy_results'].to_csv(f"{output_dir}/strategy_results.csv", index=False)
        results['benchmark_results'].to_csv(f"{output_dir}/benchmark_results.csv", index=False)
        results['comparison'].to_csv(f"{output_dir}/comparison.csv", index=False)

        # Save metrics
        with open(f"{output_dir}/metrics.json", 'w') as f:
            json.dump({
                'strategy': results['strategy_metrics'],
                'benchmark': results['benchmark_metrics']
            }, f, indent=2, default=str)

        # Save pool timeseries
        pool_df = pd.DataFrame([
            {'rebalance_date': k, 'stocks': ','.join(v)}
            for k, v in results['pool_timeseries'].items()
        ])
        pool_df.to_csv(f"{output_dir}/pool_timeseries.csv", index=False)

        print(f"\nResults saved to {output_dir}/")


def main():
    """Main execution"""
    import argparse

    parser = argparse.ArgumentParser(description="Run integrated CS + timing strategy")
    parser.add_argument('--data', type=str, required=True,
                       help='Path to data file or feature store directory')
    parser.add_argument('--factor-file', type=str, default='pool_36m.json',
                       help='Path to factor definition JSON')
    parser.add_argument('--start-date', type=str, required=True,
                       help='Backtest start date (YYYY-MM-DD)')
    parser.add_argument('--end-date', type=str, required=True,
                       help='Backtest end date (YYYY-MM-DD)')
    parser.add_argument('--top-n', type=int, default=8,
                       help='Number of stocks to select')
    parser.add_argument('--rebalance-period', type=int, default=20,
                       help='Rebalance frequency in days')
    parser.add_argument('--no-predictions', action='store_true',
                       help='Disable Chronos predictions (equal weight)')
    parser.add_argument('--chronos-model', type=str, default='amazon/chronos-bolt-small',
                       help='Chronos model to use')
    parser.add_argument('--weighting', type=str, default='sharpe_weighted',
                       choices=['equal_weight', 'return_weighted', 'confidence_weighted',
                               'sharpe_weighted', 'top_half'],
                       help='Weighting strategy')
    parser.add_argument('--output-dir', type=str, default='strategy_results',
                       help='Output directory for results')
    parser.add_argument('--plot', action='store_true',
                       help='Generate plots')

    args = parser.parse_args()

    # Create strategy
    strategy = IntegratedStrategy(
        factor_file=args.factor_file,
        top_n_stocks=args.top_n,
        rebalance_period=args.rebalance_period,
        weighting_strategy=args.weighting,
        chronos_model=args.chronos_model
    )

    # Load data
    data = strategy.load_data(args.data)

    # Run strategy
    results = strategy.run_full_strategy(
        data,
        start_date=pd.Timestamp(args.start_date),
        end_date=pd.Timestamp(args.end_date),
        use_predictions=not args.no_predictions,
        verbose=True
    )

    # Save results
    strategy.save_results(results, output_dir=args.output_dir)

    # Plot if requested
    if args.plot:
        strategy.backtest_engine.plot_equity_curves(
            results['strategy_results'],
            results['benchmark_results'],
            save_path=f"{args.output_dir}/equity_curve.png"
        )


if __name__ == "__main__":
    main()
