"""
Example: Running the Integrated Cross-Sectional + Timing Strategy

This example demonstrates how to use the framework with your alphagen data.
"""
import sys
import pandas as pd
from pathlib import Path

# Add strategy to path
sys.path.insert(0, str(Path(__file__).parent))

from strategy import IntegratedStrategy


def run_example():
    """Run a simple example of the strategy"""

    print("=" * 80)
    print("EXAMPLE: Integrated Cross-Sectional + Chronos Timing Strategy")
    print("=" * 80)

    # Configuration
    config = {
        'factor_file': 'pool_36m.json',
        'data_file': 'am_pm_base_data.csv',  # From alphagen_data_pipeline
        'start_date': '2024-01-01',
        'end_date': '2024-12-31',
        'top_n_stocks': 8,
        'rebalance_period': 20,
        'prediction_horizon': 20,
        'lookback_window': 60,
        'weighting_strategy': 'sharpe_weighted',
        'chronos_model': 'amazon/chronos-bolt-small',
        'initial_capital': 100000.0,
        'transaction_cost': 0.001,
        'output_dir': 'strategy_results'
    }

    print("\nConfiguration:")
    for k, v in config.items():
        print(f"  {k:25s}: {v}")

    # Step 1: Check if data file exists
    if not Path(config['data_file']).exists():
        print(f"\n[ERROR] Data file not found: {config['data_file']}")
        print("\nPlease run the alphagen data pipeline first:")
        print("  cd alphagen_data_pipeline")
        print("  python main_build.py")
        print("\nOr create sample data for testing...")

        # Create sample data for demonstration
        print("\nCreating sample data for demonstration...")
        sample_data = create_sample_data()
        sample_data.to_csv(config['data_file'], index=False)
        print(f"Sample data saved to {config['data_file']}")

    # Step 2: Initialize strategy
    print("\n" + "-" * 80)
    print("Step 1: Initializing Strategy")
    print("-" * 80)

    strategy = IntegratedStrategy(
        factor_file=config['factor_file'],
        top_n_stocks=config['top_n_stocks'],
        rebalance_period=config['rebalance_period'],
        prediction_horizon=config['prediction_horizon'],
        lookback_window=config['lookback_window'],
        weighting_strategy=config['weighting_strategy'],
        chronos_model=config['chronos_model'],
        initial_capital=config['initial_capital'],
        transaction_cost=config['transaction_cost']
    )

    # Step 3: Load data
    print("\n" + "-" * 80)
    print("Step 2: Loading Data")
    print("-" * 80)

    data = strategy.load_data(config['data_file'])

    print(f"\nData summary:")
    print(f"  Shape: {data.shape}")
    print(f"  Columns: {list(data.columns)}")
    print(f"  Date range: {data['date'].min()} to {data['date'].max()}")
    print(f"  Symbols: {sorted(data['symbol'].unique())}")

    # Step 4: Run strategy
    print("\n" + "-" * 80)
    print("Step 3: Running Strategy")
    print("-" * 80)

    results = strategy.run_full_strategy(
        data,
        start_date=pd.Timestamp(config['start_date']),
        end_date=pd.Timestamp(config['end_date']),
        use_predictions=True,  # Set to False to test without Chronos predictions
        verbose=True
    )

    # Step 5: Save results
    print("\n" + "-" * 80)
    print("Step 4: Saving Results")
    print("-" * 80)

    strategy.save_results(results, output_dir=config['output_dir'])

    # Step 6: Summary
    print("\n" + "=" * 80)
    print("EXAMPLE COMPLETED SUCCESSFULLY!")
    print("=" * 80)

    print(f"\nResults saved to: {config['output_dir']}/")
    print("\nFiles generated:")
    print(f"  - strategy_results.csv: Strategy performance per period")
    print(f"  - benchmark_results.csv: Buy-and-hold benchmark performance")
    print(f"  - comparison.csv: Head-to-head comparison")
    print(f"  - metrics.json: Performance metrics")
    print(f"  - pool_timeseries.csv: Stock selection history")

    # Print key metrics
    strategy_metrics = results['strategy_metrics']
    benchmark_metrics = results['benchmark_metrics']

    print("\n" + "=" * 80)
    print("KEY METRICS")
    print("=" * 80)

    print("\n{:40s} {:>15s} {:>15s} {:>15s}".format(
        "Metric", "Strategy", "Benchmark", "Difference"
    ))
    print("-" * 80)

    key_metrics = [
        'total_return',
        'annualized_return',
        'sharpe_ratio',
        'max_drawdown',
        'win_rate'
    ]

    for metric in key_metrics:
        strat_val = strategy_metrics.get(metric, 0)
        bench_val = benchmark_metrics.get(metric, 0)
        diff = strat_val - bench_val

        print("{:40s} {:>15.4f} {:>15.4f} {:>15.4f}".format(
            metric, strat_val, bench_val, diff
        ))

    # Final verdict
    print("\n" + "=" * 80)
    if strategy_metrics['total_return'] > benchmark_metrics['total_return']:
        print("✓ SUCCESS: Strategy outperformed buy-and-hold benchmark!")
        excess = (strategy_metrics['total_return'] - benchmark_metrics['total_return']) * 100
        print(f"  Excess return: {excess:.2f}%")
    else:
        print("✗ Strategy underperformed buy-and-hold benchmark")
        shortfall = (benchmark_metrics['total_return'] - strategy_metrics['total_return']) * 100
        print(f"  Shortfall: {shortfall:.2f}%")
    print("=" * 80)

    print("\n\nNext steps:")
    print("1. Analyze the results in the output directory")
    print("2. Tune parameters (top_n, rebalance_period, weighting_strategy)")
    print("3. Try different Chronos models")
    print("4. Modify factor expressions in pool_36m.json")
    print("5. Add risk management rules")

    return results


def create_sample_data():
    """Create sample data for demonstration"""
    import numpy as np
    from alphagen_data_pipeline.config import UNIVERSE_STOCKS

    print("\nGenerating sample data...")

    # Use stocks from config if available, otherwise use a default set
    try:
        symbols = UNIVERSE_STOCKS[:10]  # Use first 10 from universe
    except:
        symbols = ['AAPL', 'GOOGL', 'MSFT', 'NVDA', 'TSLA', 'AMZN', 'META', 'NFLX', 'AMD', 'INTC']

    # Generate dates (1 year of trading days)
    dates = pd.date_range('2024-01-01', '2024-12-31', freq='B')  # Business days

    data_list = []

    for symbol in symbols:
        # Random walk for prices
        base_price = 100 + np.random.rand() * 50
        returns = np.random.randn(len(dates)) * 0.02  # 2% daily volatility
        prices = base_price * np.exp(np.cumsum(returns))

        for i, date in enumerate(dates):
            price = prices[i]

            # AM session
            am_open = price * (1 + np.random.randn() * 0.005)
            am_high = am_open * (1 + abs(np.random.randn()) * 0.01)
            am_low = am_open * (1 - abs(np.random.randn()) * 0.01)
            am_close = am_open * (1 + np.random.randn() * 0.005)
            am_volume = 1000000 + np.random.randint(-200000, 200000)
            am_vwap = (am_open + am_high + am_low + am_close) / 4

            data_list.append({
                'symbol': symbol,
                'date': date.date(),
                'session': 'AM',
                'open': max(1, am_open),
                'high': max(1, am_high),
                'low': max(1, am_low),
                'close': max(1, am_close),
                'volume': max(0, am_volume),
                'vwap': max(1, am_vwap)
            })

            # PM session
            pm_open = am_close
            pm_high = pm_open * (1 + abs(np.random.randn()) * 0.01)
            pm_low = pm_open * (1 - abs(np.random.randn()) * 0.01)
            pm_close = pm_open * (1 + np.random.randn() * 0.005)
            pm_volume = 1000000 + np.random.randint(-200000, 200000)
            pm_vwap = (pm_open + pm_high + pm_low + pm_close) / 4

            data_list.append({
                'symbol': symbol,
                'date': date.date(),
                'session': 'PM',
                'open': max(1, pm_open),
                'high': max(1, pm_high),
                'low': max(1, pm_low),
                'close': max(1, pm_close),
                'volume': max(0, pm_volume),
                'vwap': max(1, pm_vwap)
            })

    return pd.DataFrame(data_list)


if __name__ == "__main__":
    try:
        results = run_example()
    except KeyboardInterrupt:
        print("\n\nExecution interrupted by user")
    except Exception as e:
        print(f"\n\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
