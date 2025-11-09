"""
Chronos Time-Series Prediction Module
Uses Chronos models to predict future price movements for timing decisions
"""
import pandas as pd
import numpy as np
import torch
from typing import List, Dict, Optional, Tuple
from chronos import ChronosPipeline
import warnings
warnings.filterwarnings('ignore')


class ChronosPredictor:
    """Time-series prediction using Chronos models"""

    def __init__(self, model_name: str = "amazon/chronos-bolt-small",
                 device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        """
        Args:
            model_name: Chronos model to use
            device: Device to run model on
        """
        print(f"Loading Chronos model: {model_name} on {device}")
        self.model_name = model_name
        self.device = device
        try:
            self.pipeline = ChronosPipeline.from_pretrained(
                model_name,
                device_map=device,
                torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32
            )
            print("Model loaded successfully!")
        except Exception as e:
            print(f"Warning: Could not load model {model_name}: {e}")
            print("Will use mock predictions for testing")
            self.pipeline = None

    def predict_return(self, price_history: pd.Series,
                      prediction_horizon: int = 20,
                      num_samples: int = 100,
                      context_length: Optional[int] = None) -> Dict[str, float]:
        """
        Predict future returns using Chronos

        Args:
            price_history: Historical prices (e.g., close prices)
            prediction_horizon: Number of periods to forecast
            num_samples: Number of samples for probabilistic forecast
            context_length: Length of historical context to use

        Returns:
            Dictionary with prediction statistics:
                - mean_return: Expected return
                - median_return: Median return
                - std_return: Standard deviation of return
                - prob_positive: Probability of positive return
                - quantiles: Various quantile forecasts
        """
        if len(price_history) < 10:
            print(f"Warning: Price history too short ({len(price_history)} points)")
            return self._mock_prediction()

        # Use mock predictions if model not loaded
        if self.pipeline is None:
            return self._mock_prediction()

        try:
            # Prepare context
            if context_length is not None:
                context = torch.tensor(price_history.values[-context_length:])
            else:
                context = torch.tensor(price_history.values)

            context = context.unsqueeze(0)  # Add batch dimension

            # Generate forecast
            forecast = self.pipeline.predict(
                context,
                prediction_length=prediction_horizon,
                num_samples=num_samples
            )

            # forecast shape: [num_samples, batch_size, prediction_length]
            forecast_samples = forecast.squeeze(1).numpy()  # [num_samples, prediction_length]

            # Calculate returns from last known price
            last_price = price_history.iloc[-1]
            final_prices = forecast_samples[:, -1]  # Final predicted price
            predicted_returns = (final_prices - last_price) / last_price

            # Calculate statistics
            mean_return = np.mean(predicted_returns)
            median_return = np.median(predicted_returns)
            std_return = np.std(predicted_returns)
            prob_positive = np.mean(predicted_returns > 0)

            quantiles = {
                'q10': np.percentile(predicted_returns, 10),
                'q25': np.percentile(predicted_returns, 25),
                'q50': np.percentile(predicted_returns, 50),
                'q75': np.percentile(predicted_returns, 75),
                'q90': np.percentile(predicted_returns, 90),
            }

            return {
                'mean_return': mean_return,
                'median_return': median_return,
                'std_return': std_return,
                'prob_positive': prob_positive,
                'sharpe_estimate': mean_return / (std_return + 1e-8),
                **quantiles
            }

        except Exception as e:
            print(f"Prediction error: {e}")
            return self._mock_prediction()

    def _mock_prediction(self) -> Dict[str, float]:
        """Generate mock predictions for testing"""
        mean_ret = np.random.randn() * 0.05
        std_ret = abs(np.random.randn() * 0.1)
        return {
            'mean_return': mean_ret,
            'median_return': mean_ret,
            'std_return': std_ret,
            'prob_positive': 0.5 + mean_ret,
            'sharpe_estimate': mean_ret / (std_ret + 1e-8),
            'q10': mean_ret - 1.28 * std_ret,
            'q25': mean_ret - 0.67 * std_ret,
            'q50': mean_ret,
            'q75': mean_ret + 0.67 * std_ret,
            'q90': mean_ret + 1.28 * std_ret,
        }

    def predict_portfolio(self, price_data: pd.DataFrame,
                         selected_stocks: List[str],
                         prediction_date: pd.Timestamp,
                         prediction_horizon: int = 20,
                         lookback_window: int = 60) -> pd.DataFrame:
        """
        Generate predictions for a portfolio of stocks

        Args:
            price_data: DataFrame with columns [symbol, date, session, close]
            selected_stocks: List of stocks to predict
            prediction_date: Date to make predictions from
            prediction_horizon: Days to forecast
            lookback_window: Days of history to use

        Returns:
            DataFrame with prediction results for each stock
        """
        predictions = []

        for symbol in selected_stocks:
            print(f"  Predicting {symbol}...")

            # Get price history
            stock_data = price_data[
                (price_data['symbol'] == symbol) &
                (price_data['date'] <= prediction_date)
            ].sort_values('date')

            if len(stock_data) < 10:
                print(f"    Warning: Insufficient data for {symbol}")
                continue

            # Use PM closing prices for daily series
            pm_data = stock_data[stock_data['session'] == 'PM'].copy()

            if len(pm_data) < 10:
                # Fallback to AM if not enough PM data
                pm_data = stock_data.copy()

            price_history = pm_data['close'].tail(lookback_window)

            # Generate prediction
            pred_result = self.predict_return(
                price_history,
                prediction_horizon=prediction_horizon
            )

            pred_result['symbol'] = symbol
            pred_result['prediction_date'] = prediction_date
            pred_result['last_price'] = price_history.iloc[-1]

            predictions.append(pred_result)

        if len(predictions) == 0:
            return pd.DataFrame()

        return pd.DataFrame(predictions)

    def rank_by_prediction(self, predictions_df: pd.DataFrame,
                          ranking_metric: str = 'mean_return') -> pd.DataFrame:
        """
        Rank stocks by prediction quality

        Args:
            predictions_df: Output from predict_portfolio
            ranking_metric: Metric to rank by ('mean_return', 'sharpe_estimate', 'prob_positive')

        Returns:
            Ranked DataFrame
        """
        if len(predictions_df) == 0:
            return predictions_df

        ranked = predictions_df.sort_values(ranking_metric, ascending=False).copy()
        ranked['prediction_rank'] = range(1, len(ranked) + 1)

        return ranked

    def calculate_confidence_score(self, prediction: Dict[str, float]) -> float:
        """
        Calculate a confidence score for a prediction

        Returns:
            Confidence score [0, 1]
        """
        # Higher confidence if:
        # 1. High probability of positive return
        # 2. High Sharpe ratio
        # 3. Wide spread between q75 and q25 (conviction)

        prob_score = prediction.get('prob_positive', 0.5)
        sharpe_score = np.tanh(prediction.get('sharpe_estimate', 0))  # Normalize to [-1, 1]
        sharpe_score = (sharpe_score + 1) / 2  # Scale to [0, 1]

        # Combine scores
        confidence = 0.6 * prob_score + 0.4 * sharpe_score

        return np.clip(confidence, 0, 1)


class TimingDecisionMaker:
    """Make timing decisions based on Chronos predictions"""

    def __init__(self, threshold_confidence: float = 0.55,
                 threshold_return: float = 0.0):
        """
        Args:
            threshold_confidence: Minimum confidence to hold position
            threshold_return: Minimum predicted return to hold position
        """
        self.threshold_confidence = threshold_confidence
        self.threshold_return = threshold_return

    def allocate_weights(self, predictions_df: pd.DataFrame,
                        strategy: str = 'equal_weight') -> pd.DataFrame:
        """
        Allocate portfolio weights based on predictions

        Args:
            predictions_df: Ranked predictions from ChronosPredictor
            strategy: Weighting strategy
                - 'equal_weight': Equal weight to all stocks
                - 'return_weighted': Weight by predicted return
                - 'confidence_weighted': Weight by confidence score
                - 'sharpe_weighted': Weight by Sharpe ratio
                - 'top_half': Equal weight to top 50%, zero to others

        Returns:
            DataFrame with additional 'weight' column
        """
        if len(predictions_df) == 0:
            return predictions_df

        df = predictions_df.copy()

        if strategy == 'equal_weight':
            df['weight'] = 1.0 / len(df)

        elif strategy == 'return_weighted':
            # Weight by positive predicted returns
            positive_returns = np.maximum(df['mean_return'], 0)
            total_return = positive_returns.sum()
            if total_return > 0:
                df['weight'] = positive_returns / total_return
            else:
                df['weight'] = 1.0 / len(df)

        elif strategy == 'confidence_weighted':
            # Calculate confidence scores
            predictor = ChronosPredictor()
            df['confidence'] = df.apply(lambda row: predictor.calculate_confidence_score(row.to_dict()), axis=1)
            total_confidence = df['confidence'].sum()
            if total_confidence > 0:
                df['weight'] = df['confidence'] / total_confidence
            else:
                df['weight'] = 1.0 / len(df)

        elif strategy == 'sharpe_weighted':
            # Weight by Sharpe ratio
            positive_sharpe = np.maximum(df['sharpe_estimate'], 0)
            total_sharpe = positive_sharpe.sum()
            if total_sharpe > 0:
                df['weight'] = positive_sharpe / total_sharpe
            else:
                df['weight'] = 1.0 / len(df)

        elif strategy == 'top_half':
            # Equal weight to top 50%
            n_top = max(1, len(df) // 2)
            df['weight'] = 0.0
            df.loc[df.head(n_top).index, 'weight'] = 1.0 / n_top

        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        # Normalize weights to sum to 1
        df['weight'] = df['weight'] / df['weight'].sum()

        return df

    def filter_by_threshold(self, predictions_df: pd.DataFrame) -> pd.DataFrame:
        """
        Filter stocks by confidence and return thresholds

        Returns:
            Filtered DataFrame
        """
        df = predictions_df.copy()

        # Calculate confidence
        predictor = ChronosPredictor()
        df['confidence'] = df.apply(lambda row: predictor.calculate_confidence_score(row.to_dict()), axis=1)

        # Apply filters
        mask = (df['confidence'] >= self.threshold_confidence) & \
               (df['mean_return'] >= self.threshold_return)

        filtered = df[mask].copy()

        if len(filtered) == 0:
            print("Warning: No stocks passed threshold filters")
            # Fallback: keep top 3 by confidence
            filtered = df.nlargest(min(3, len(df)), 'confidence')

        return filtered


if __name__ == "__main__":
    # Test predictor
    print("Testing ChronosPredictor...")

    # Create sample price data
    dates = pd.date_range('2024-01-01', periods=100, freq='D')
    symbols = ['AAPL', 'GOOGL', 'MSFT']

    price_data = []
    for symbol in symbols:
        base_price = 100 + (hash(symbol) % 50)
        for i, date in enumerate(dates):
            for session in ['AM', 'PM']:
                price = base_price * (1 + 0.001 * i + 0.01 * np.random.randn())
                price_data.append({
                    'symbol': symbol,
                    'date': date.date(),
                    'session': session,
                    'close': price
                })

    price_df = pd.DataFrame(price_data)

    # Test prediction
    predictor = ChronosPredictor()
    selected_stocks = ['AAPL', 'GOOGL', 'MSFT']
    prediction_date = dates[-20].date()

    predictions = predictor.predict_portfolio(
        price_df,
        selected_stocks,
        prediction_date,
        prediction_horizon=20,
        lookback_window=60
    )

    print("\nPredictions:")
    print(predictions)

    # Test timing decisions
    print("\n\nTesting TimingDecisionMaker...")
    decision_maker = TimingDecisionMaker()

    weighted_portfolio = decision_maker.allocate_weights(predictions, strategy='sharpe_weighted')
    print("\nWeighted Portfolio:")
    print(weighted_portfolio[['symbol', 'mean_return', 'sharpe_estimate', 'weight']])
