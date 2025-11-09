"""
Factor Calculation Engine
Parses and evaluates factor expressions from pool_36m.json
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Callable
import warnings
warnings.filterwarnings('ignore')


class FactorEngine:
    """Calculate factor values from alphagen-style expressions"""

    def __init__(self, data: pd.DataFrame):
        """
        Args:
            data: DataFrame with columns [symbol, date, session, open, high, low, close, volume, vwap]
        """
        self.data = data.sort_values(['symbol', 'date', 'session']).reset_index(drop=True)
        self._register_operators()

    def _register_operators(self):
        """Register all operators used in factor expressions"""
        self.ops = {
            # Basic arithmetic
            'Add': lambda a, b: a + b,
            'Sub': lambda a, b: a - b,
            'Mul': lambda a, b: a * b,
            'Div': lambda a, b: np.where(np.abs(b) < 1e-10, np.nan, a / b),
            'Pow': lambda a, b: np.sign(a) * (np.abs(a) ** b),

            # Comparisons
            'Greater': lambda a, b: (a > b).astype(float),
            'Less': lambda a, b: (a < b).astype(float),

            # Statistical functions
            'Abs': lambda x: np.abs(x),
            'Sign': lambda x: np.sign(x),
            'Log': lambda x: np.log(np.abs(x) + 1e-10),
            'Rank': self._rank,
            'CSRank': self._csrank,

            # Time series functions
            'Sum': self._sum,
            'Mean': self._mean,
            'Std': self._std,
            'Var': self._var,
            'Max': self._max,
            'Min': self._min,
            'Med': self._med,
            'Mad': self._mad,
            'Skew': self._skew,
            'Kurt': self._kurt,
            'Delta': self._delta,

            # Technical indicators
            'RSI': self._rsi,
            'EMA': self._ema,
            'DEMA': self._dema,
            'TEMA': self._tema,
            'WMA': self._wma,
        }

    def _parse_window(self, window_str: str) -> int:
        """Parse window string like '20d' to integer"""
        if isinstance(window_str, (int, float)):
            return int(window_str)
        if isinstance(window_str, str) and window_str.endswith('d'):
            return int(window_str[:-1])
        return int(window_str)

    def _rolling_apply(self, series: pd.Series, window: int, func: Callable) -> pd.Series:
        """Apply rolling function per symbol"""
        result = series.groupby(self.data['symbol']).transform(
            lambda x: x.rolling(window, min_periods=max(1, window//2)).apply(func, raw=True)
        )
        return result

    # Time series operators
    def _sum(self, x: pd.Series, window: str) -> pd.Series:
        w = self._parse_window(window)
        return self.data.groupby('symbol')[x.name if hasattr(x, 'name') else 'temp'].transform(
            lambda s: pd.Series(x[s.index]).rolling(w, min_periods=1).sum()
        )

    def _mean(self, x: pd.Series, window: str) -> pd.Series:
        w = self._parse_window(window)
        return self.data.groupby('symbol')[x.name if hasattr(x, 'name') else 'temp'].transform(
            lambda s: pd.Series(x[s.index]).rolling(w, min_periods=1).mean()
        )

    def _std(self, x: pd.Series, window: str) -> pd.Series:
        w = self._parse_window(window)
        return self.data.groupby('symbol')[x.name if hasattr(x, 'name') else 'temp'].transform(
            lambda s: pd.Series(x[s.index]).rolling(w, min_periods=max(2, w//2)).std()
        )

    def _var(self, x: pd.Series, window: str) -> pd.Series:
        w = self._parse_window(window)
        return self.data.groupby('symbol')[x.name if hasattr(x, 'name') else 'temp'].transform(
            lambda s: pd.Series(x[s.index]).rolling(w, min_periods=max(2, w//2)).var()
        )

    def _max(self, x: pd.Series, window: str) -> pd.Series:
        w = self._parse_window(window)
        return self.data.groupby('symbol')[x.name if hasattr(x, 'name') else 'temp'].transform(
            lambda s: pd.Series(x[s.index]).rolling(w, min_periods=1).max()
        )

    def _min(self, x: pd.Series, window: str) -> pd.Series:
        w = self._parse_window(window)
        return self.data.groupby('symbol')[x.name if hasattr(x, 'name') else 'temp'].transform(
            lambda s: pd.Series(x[s.index]).rolling(w, min_periods=1).min()
        )

    def _med(self, x: pd.Series, window: str) -> pd.Series:
        w = self._parse_window(window)
        return self.data.groupby('symbol')[x.name if hasattr(x, 'name') else 'temp'].transform(
            lambda s: pd.Series(x[s.index]).rolling(w, min_periods=1).median()
        )

    def _mad(self, x: pd.Series, window: str) -> pd.Series:
        """Mean Absolute Deviation"""
        w = self._parse_window(window)
        def mad(vals):
            return np.nanmean(np.abs(vals - np.nanmean(vals)))
        return self._rolling_apply(x, w, mad)

    def _skew(self, x: pd.Series, window: str) -> pd.Series:
        w = self._parse_window(window)
        return self.data.groupby('symbol')[x.name if hasattr(x, 'name') else 'temp'].transform(
            lambda s: pd.Series(x[s.index]).rolling(w, min_periods=max(3, w//2)).skew()
        )

    def _kurt(self, x: pd.Series, window: str) -> pd.Series:
        w = self._parse_window(window)
        return self.data.groupby('symbol')[x.name if hasattr(x, 'name') else 'temp'].transform(
            lambda s: pd.Series(x[s.index]).rolling(w, min_periods=max(4, w//2)).kurt()
        )

    def _delta(self, x: pd.Series, window: str) -> pd.Series:
        """Difference from N periods ago"""
        w = self._parse_window(window)
        return self.data.groupby('symbol')[x.name if hasattr(x, 'name') else 'temp'].transform(
            lambda s: pd.Series(x[s.index]).diff(w)
        )

    def _rank(self, x: pd.Series, window: str) -> pd.Series:
        """Time series rank within window"""
        w = self._parse_window(window)
        def rank_func(vals):
            return pd.Series(vals).rank(pct=True).iloc[-1] if len(vals) > 0 else np.nan
        return self._rolling_apply(x, w, rank_func)

    def _csrank(self, x: pd.Series) -> pd.Series:
        """Cross-sectional rank (per date)"""
        temp_df = self.data.copy()
        temp_df['_x'] = x
        return temp_df.groupby(['date', 'session'])['_x'].rank(pct=True)

    # Technical indicators
    def _rsi(self, x: pd.Series, window: str) -> pd.Series:
        """Relative Strength Index"""
        w = self._parse_window(window)
        def rsi_calc(series):
            delta = series.diff()
            gain = (delta.where(delta > 0, 0)).rolling(w, min_periods=1).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(w, min_periods=1).mean()
            rs = gain / (loss + 1e-10)
            return 100 - (100 / (1 + rs))

        return self.data.groupby('symbol')[x.name if hasattr(x, 'name') else 'temp'].transform(
            lambda s: rsi_calc(pd.Series(x[s.index]))
        )

    def _ema(self, x: pd.Series, window: str) -> pd.Series:
        """Exponential Moving Average"""
        w = self._parse_window(window)
        return self.data.groupby('symbol')[x.name if hasattr(x, 'name') else 'temp'].transform(
            lambda s: pd.Series(x[s.index]).ewm(span=w, adjust=False).mean()
        )

    def _dema(self, x: pd.Series, window: str) -> pd.Series:
        """Double Exponential Moving Average"""
        ema1 = self._ema(x, window)
        ema2 = self._ema(ema1, window)
        return 2 * ema1 - ema2

    def _tema(self, x: pd.Series, window: str) -> pd.Series:
        """Triple Exponential Moving Average"""
        ema1 = self._ema(x, window)
        ema2 = self._ema(ema1, window)
        ema3 = self._ema(ema2, window)
        return 3 * ema1 - 3 * ema2 + ema3

    def _wma(self, x: pd.Series, window: str) -> pd.Series:
        """Weighted Moving Average"""
        w = self._parse_window(window)
        weights = np.arange(1, w + 1)

        def wma_func(vals):
            if len(vals) < w:
                w_actual = len(vals)
                weights_actual = np.arange(1, w_actual + 1)
                return np.dot(vals, weights_actual) / weights_actual.sum()
            return np.dot(vals, weights) / weights.sum()

        return self._rolling_apply(x, w, wma_func)

    def _get_field(self, field: str) -> pd.Series:
        """Get data field (e.g., $open, $close, $volume)"""
        if field.startswith('$'):
            field = field[1:]
        if field in self.data.columns:
            return self.data[field]
        else:
            raise ValueError(f"Field {field} not found in data")

    def evaluate_expression(self, expr: str) -> pd.Series:
        """
        Recursively evaluate a factor expression
        Example: "Add(Log($close), Mul($volume, 2.0))"
        """
        expr = expr.strip()

        # Handle constants
        try:
            return pd.Series(float(expr), index=self.data.index)
        except ValueError:
            pass

        # Handle field references
        if expr.startswith('$'):
            return self._get_field(expr)

        # Handle function calls
        if '(' in expr:
            func_name = expr[:expr.index('(')]
            args_str = expr[expr.index('(') + 1:expr.rindex(')')]
            args = self._parse_args(args_str)

            if func_name in self.ops:
                evaluated_args = []
                for arg in args:
                    if isinstance(arg, str) and arg.endswith('d'):
                        # Keep window strings as-is
                        evaluated_args.append(arg)
                    else:
                        evaluated_args.append(self.evaluate_expression(str(arg)))

                result = self.ops[func_name](*evaluated_args)
                if not isinstance(result, pd.Series):
                    result = pd.Series(result, index=self.data.index)
                return result
            else:
                raise ValueError(f"Unknown function: {func_name}")

        raise ValueError(f"Cannot parse expression: {expr}")

    def _parse_args(self, args_str: str) -> List[str]:
        """Parse comma-separated arguments, respecting nested parentheses"""
        args = []
        current_arg = ""
        depth = 0

        for char in args_str:
            if char == ',' and depth == 0:
                args.append(current_arg.strip())
                current_arg = ""
            else:
                if char == '(':
                    depth += 1
                elif char == ')':
                    depth -= 1
                current_arg += char

        if current_arg.strip():
            args.append(current_arg.strip())

        return args

    def calculate_composite_factor(self, expressions: List[str], weights: List[float]) -> pd.DataFrame:
        """
        Calculate composite factor from multiple expressions

        Returns:
            DataFrame with columns [symbol, date, session, factor_value]
        """
        factor_values = []

        for i, expr in enumerate(expressions):
            print(f"Evaluating expression {i+1}/{len(expressions)}: {expr[:60]}...")
            try:
                factor_series = self.evaluate_expression(expr)
                # Normalize to [-1, 1] per date cross-sectionally
                normalized = self.data.groupby(['date', 'session']).apply(
                    lambda g: pd.Series(
                        (factor_series[g.index] - factor_series[g.index].mean()) / (factor_series[g.index].std() + 1e-8),
                        index=g.index
                    )
                ).reset_index(level=[0, 1], drop=True)
                factor_values.append(normalized * weights[i])
            except Exception as e:
                print(f"  Warning: Failed to evaluate expression {i+1}: {e}")
                factor_values.append(pd.Series(0.0, index=self.data.index))

        # Combine weighted factors
        composite_factor = sum(factor_values)

        result_df = self.data[['symbol', 'date', 'session']].copy()
        result_df['factor_value'] = composite_factor

        # Replace inf and extreme values
        result_df['factor_value'] = result_df['factor_value'].replace([np.inf, -np.inf], np.nan)
        result_df['factor_value'] = result_df.groupby(['date', 'session'])['factor_value'].transform(
            lambda x: x.clip(lower=x.quantile(0.01), upper=x.quantile(0.99))
        )

        return result_df


if __name__ == "__main__":
    # Test with sample data
    import json

    # Create sample data
    dates = pd.date_range('2024-01-01', periods=100, freq='D')
    symbols = ['AAPL', 'GOOGL', 'MSFT', 'NVDA', 'TSLA']

    data_list = []
    for symbol in symbols:
        for date in dates:
            for session in ['AM', 'PM']:
                data_list.append({
                    'symbol': symbol,
                    'date': date.date(),
                    'session': session,
                    'open': 100 + np.random.randn(),
                    'high': 102 + np.random.randn(),
                    'low': 98 + np.random.randn(),
                    'close': 100 + np.random.randn(),
                    'volume': 1000000 + np.random.randn() * 100000,
                    'vwap': 100 + np.random.randn(),
                })

    sample_data = pd.DataFrame(data_list)

    # Load factor definition
    with open('../pool_36m.json', 'r') as f:
        factor_def = json.load(f)

    # Calculate factors
    engine = FactorEngine(sample_data)
    factor_df = engine.calculate_composite_factor(
        factor_def['exprs'][:3],  # Test with first 3 expressions
        factor_def['weights'][:3]
    )

    print("\nFactor calculation completed!")
    print(factor_df.head(20))
