# Integrated Cross-Sectional + Chronos Timing Strategy

## 概述 (Overview)

这是一个结合**截面选股**和**时序择时**的综合交易策略框架，具体流程：

1. **因子计算**: 使用 `pool_36m.json` 中定义的因子表达式计算每只股票的综合因子值
2. **截面选股**: 每20个交易日根据因子值截面排序，选出 top 8 只股票
3. **时序预测**: 对选出的8只股票，使用 Chronos 模型预测未来20天的收益率
4. **择时决策**: 根据预测结果分配仓位权重（可选多种策略）
5. **回测对比**: 与买入并持有策略对比，目标是超越基准

## 框架结构 (Framework Structure)

```
strategy/
├── factor_engine.py              # 因子计算引擎
├── cross_sectional_selector.py  # 截面选股模块
├── chronos_predictor.py          # Chronos 时序预测模块
├── backtest_engine.py            # 回测引擎
└── main_strategy.py              # 主策略编排
```

### 1. Factor Engine (因子引擎)

**功能**: 解析并计算 `pool_36m.json` 中的因子表达式

```python
from strategy import FactorEngine

# 初始化
engine = FactorEngine(data)  # data: DataFrame with [symbol, date, session, open, high, low, close, volume, vwap]

# 计算综合因子
factor_df = engine.calculate_composite_factor(
    expressions=['Log(Add($close, $volume))', ...],
    weights=[0.2, 0.3, ...]
)
# 输出: DataFrame with [symbol, date, session, factor_value]
```

**支持的算子**:
- 基本运算: `Add`, `Sub`, `Mul`, `Div`, `Pow`
- 比较: `Greater`, `Less`
- 统计: `Abs`, `Sign`, `Log`, `Rank`, `CSRank`
- 时间序列: `Sum`, `Mean`, `Std`, `Var`, `Max`, `Min`, `Med`, `Mad`, `Skew`, `Kurt`, `Delta`
- 技术指标: `RSI`, `EMA`, `DEMA`, `TEMA`, `WMA`

### 2. Cross-Sectional Selector (截面选股)

**功能**: 根据因子值截面排序选出 top N 股票

```python
from strategy import CrossSectionalSelector

selector = CrossSectionalSelector(top_n=8)

# 生成选股时间序列
pool_timeseries = selector.get_selection_pool_timeseries(
    factor_df,
    start_date=pd.Timestamp('2024-01-01'),
    end_date=pd.Timestamp('2024-12-31'),
    rebalance_freq=20,  # 每20天rebalance
    session='PM'
)
# 输出: {rebalance_date: [list of selected symbols]}
```

**分析工具**:
- `generate_selection_history()`: 生成选股历史
- `analyze_selection_turnover()`: 分析换手率

### 3. Chronos Predictor (时序预测)

**功能**: 使用 Chronos 模型预测股票未来收益

```python
from strategy import ChronosPredictor, TimingDecisionMaker

# 初始化预测器
predictor = ChronosPredictor(
    model_name="amazon/chronos-bolt-small",
    device="cuda"  # or "cpu"
)

# 对选中的股票组合预测
predictions = predictor.predict_portfolio(
    price_data,
    selected_stocks=['AAPL', 'GOOGL', ...],
    prediction_date=pd.Timestamp('2024-06-01'),
    prediction_horizon=20,  # 预测20天
    lookback_window=60      # 使用60天历史
)
# 输出: DataFrame with [symbol, mean_return, median_return, std_return, prob_positive, sharpe_estimate, ...]

# 择时决策：根据预测分配权重
decision_maker = TimingDecisionMaker()
weighted_portfolio = decision_maker.allocate_weights(
    predictions,
    strategy='sharpe_weighted'  # 或 'equal_weight', 'return_weighted', 'confidence_weighted', 'top_half'
)
# 输出: DataFrame with additional 'weight' column
```

**权重策略**:
- `equal_weight`: 等权重
- `return_weighted`: 按预测收益率加权
- `confidence_weighted`: 按置信度加权
- `sharpe_weighted`: 按夏普比率加权 (推荐)
- `top_half`: 等权配置前50%，其余为0

### 4. Backtest Engine (回测引擎)

**功能**: 20天滚动窗口回测，对比买入持有基准

```python
from strategy import BacktestEngine

engine = BacktestEngine(
    initial_capital=100000.0,
    transaction_cost=0.001,  # 0.1% 交易成本
    rebalance_period=20
)

# 策略回测
strategy_results = engine.run_strategy_backtest(
    price_data,
    selection_history,  # 选股历史
    weight_history,     # 权重历史
    start_date,
    end_date
)

# 基准回测 (买入并持有)
benchmark_results = engine.run_buyhold_benchmark(
    price_data,
    benchmark_stocks,  # 初始选中的8只股票
    start_date,
    end_date,
    rebalance_period=20
)

# 性能指标
metrics = engine.calculate_performance_metrics(strategy_results)
# 输出: {total_return, annualized_return, sharpe_ratio, max_drawdown, win_rate, ...}

# 对比分析
comparison = engine.compare_strategies(strategy_results, benchmark_results)
```

### 5. Integrated Strategy (主策略)

**功能**: 一键运行完整策略

```python
from strategy import IntegratedStrategy

strategy = IntegratedStrategy(
    factor_file='pool_36m.json',
    top_n_stocks=8,
    rebalance_period=20,
    prediction_horizon=20,
    lookback_window=60,
    weighting_strategy='sharpe_weighted',
    chronos_model='amazon/chronos-bolt-small',
    initial_capital=100000.0,
    transaction_cost=0.001
)

# 加载数据
data = strategy.load_data('am_pm_base_data.csv')

# 运行完整策略
results = strategy.run_full_strategy(
    data,
    start_date=pd.Timestamp('2024-01-01'),
    end_date=pd.Timestamp('2024-12-31'),
    use_predictions=True,  # True: 使用Chronos预测; False: 等权重
    verbose=True
)

# 保存结果
strategy.save_results(results, output_dir='strategy_results')
```

## 命令行使用 (CLI Usage)

```bash
# 运行策略 (使用 Chronos 预测)
python strategy/main_strategy.py \
    --data am_pm_base_data.csv \
    --factor-file pool_36m.json \
    --start-date 2024-01-01 \
    --end-date 2024-12-31 \
    --top-n 8 \
    --rebalance-period 20 \
    --weighting sharpe_weighted \
    --chronos-model amazon/chronos-bolt-small \
    --output-dir strategy_results \
    --plot

# 运行策略 (不使用预测，等权重)
python strategy/main_strategy.py \
    --data am_pm_base_data.csv \
    --factor-file pool_36m.json \
    --start-date 2024-01-01 \
    --end-date 2024-12-31 \
    --top-n 8 \
    --no-predictions \
    --output-dir strategy_results_baseline

# 参数说明
# --data: 数据文件路径 (CSV/Parquet 或 feature store 目录)
# --factor-file: 因子定义文件 (默认 pool_36m.json)
# --start-date: 回测开始日期
# --end-date: 回测结束日期
# --top-n: 选股数量 (默认 8)
# --rebalance-period: 调仓周期（天）(默认 20)
# --weighting: 权重策略 (默认 sharpe_weighted)
# --chronos-model: Chronos 模型名称
# --no-predictions: 禁用预测，使用等权重
# --plot: 生成图表
# --output-dir: 输出目录
```

## 数据要求 (Data Requirements)

输入数据需要包含以下列：

- `symbol`: 股票代码
- `date`: 日期
- `session`: 交易时段 ('AM' 或 'PM')
- `open`: 开盘价
- `high`: 最高价
- `low`: 最低价
- `close`: 收盘价
- `volume`: 成交量
- `vwap`: 成交均价

可以使用 `alphagen_data_pipeline/main_build.py` 生成这种格式的数据。

## 输出结果 (Output Results)

运行后会在输出目录生成：

```
strategy_results/
├── strategy_results.csv      # 策略每期结果
├── benchmark_results.csv     # 基准每期结果
├── comparison.csv            # 策略vs基准对比
├── metrics.json              # 性能指标
├── pool_timeseries.csv       # 选股历史
└── equity_curve.png          # 资金曲线图 (如果使用 --plot)
```

## 性能指标 (Performance Metrics)

- **total_return**: 总收益率
- **annualized_return**: 年化收益率
- **annualized_volatility**: 年化波动率
- **sharpe_ratio**: 夏普比率
- **max_drawdown**: 最大回撤
- **win_rate**: 胜率
- **profit_factor**: 盈亏比
- **avg_win**: 平均盈利
- **avg_loss**: 平均亏损

## 策略优化建议 (Optimization Tips)

1. **因子优化**:
   - 调整 `pool_36m.json` 中的表达式
   - 尝试不同的因子权重组合
   - 添加新的因子表达式

2. **选股优化**:
   - 调整 `top_n` 参数（选股数量）
   - 尝试不同的 `rebalance_period`
   - 分析换手率，平衡收益与交易成本

3. **预测优化**:
   - 尝试不同的 Chronos 模型:
     - `amazon/chronos-bolt-tiny` (快速)
     - `amazon/chronos-bolt-small` (平衡，推荐)
     - `amazon/chronos-bolt-base` (高精度)
     - `amazon/chronos-2` (最新，多变量支持)
   - 调整 `prediction_horizon` 和 `lookback_window`
   - 尝试不同的 `weighting_strategy`

4. **风控优化**:
   - 设置止损/止盈规则
   - 添加仓位限制
   - 考虑行业/市值分散

## 示例工作流 (Example Workflow)

```python
import pandas as pd
from strategy import IntegratedStrategy

# 1. 创建策略实例
strategy = IntegratedStrategy(
    factor_file='pool_36m.json',
    top_n_stocks=8,
    rebalance_period=20,
    weighting_strategy='sharpe_weighted'
)

# 2. 加载数据
data = pd.read_csv('am_pm_base_data.csv')
data['date'] = pd.to_datetime(data['date']).dt.date

# 3. 运行策略
results = strategy.run_full_strategy(
    data,
    start_date=pd.Timestamp('2024-01-01'),
    end_date=pd.Timestamp('2024-12-31'),
    use_predictions=True
)

# 4. 查看结果
print("Strategy Metrics:")
for k, v in results['strategy_metrics'].items():
    print(f"  {k}: {v:.4f}")

print("\nBenchmark Metrics:")
for k, v in results['benchmark_metrics'].items():
    print(f"  {k}: {v:.4f}")

# 5. 检查是否超越基准
if results['strategy_metrics']['total_return'] > results['benchmark_metrics']['total_return']:
    print("\n✓ SUCCESS: Beat buy-and-hold!")
else:
    print("\n✗ Underperformed benchmark")

# 6. 保存结果
strategy.save_results(results)
```

## 依赖安装 (Dependencies)

```bash
# 核心依赖
pip install chronos-forecasting pandas numpy torch scikit-learn

# 可选依赖（用于绘图）
pip install matplotlib seaborn
```

## 故障排除 (Troubleshooting)

### 问题1: Chronos 模型加载失败

如果无法下载 Chronos 模型，系统会自动使用 mock predictions 进行测试。

```python
# 手动下载模型
from chronos import ChronosPipeline
pipeline = ChronosPipeline.from_pretrained(
    "amazon/chronos-bolt-small",
    device_map="cpu"
)
```

### 问题2: 数据格式不匹配

确保数据包含所需列：`symbol, date, session, open, high, low, close, volume, vwap`

```python
# 检查数据
print(data.columns)
print(data.head())
```

### 问题3: 内存不足

如果数据量太大，可以：
- 减少回测时间范围
- 减少股票池大小
- 使用更小的 Chronos 模型 (`chronos-bolt-tiny`)

## 下一步 (Next Steps)

1. **Fine-tuning**: 使用您的数据微调 Chronos 模型
2. **Feature Engineering**: 添加更多特征到 alphagen pipeline
3. **Multi-factor**: 组合多个因子文件
4. **Risk Management**: 添加风险管理模块
5. **Live Trading**: 连接实盘交易接口

## 联系 (Contact)

如有问题或建议，请参考项目 README 或提交 issue。
