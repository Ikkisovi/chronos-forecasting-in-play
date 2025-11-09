# Quick Start Guide

## 快速上手指南

### 1. 安装依赖 (Install Dependencies)

```bash
# 安装策略框架所需依赖
pip install -r requirements_strategy.txt

# 或者手动安装核心依赖
pip install chronos-forecasting pandas numpy torch scikit-learn matplotlib
```

### 2. 准备数据 (Prepare Data)

#### 选项 A: 使用 AlphaGen Pipeline 生成真实数据

```bash
# 配置数据路径 (编辑 alphagen_data_pipeline/config.py)
# 设置 LEAN_DATA_PATH, START_DATE, END_DATE 等

# 运行数据pipeline
cd alphagen_data_pipeline
python main_build.py
cd ..

# 这将生成 am_pm_base_data.csv 和 feature store
```

#### 选项 B: 使用示例自动生成模拟数据

```bash
# 运行示例脚本会自动生成样本数据
python example_strategy_run.py
```

### 3. 运行策略 (Run Strategy)

#### 方式 1: 使用示例脚本 (推荐新手)

```bash
python example_strategy_run.py
```

这将运行完整的策略流程并在 `strategy_results/` 目录下生成结果。

#### 方式 2: 使用命令行

```bash
python strategy/main_strategy.py \
    --data am_pm_base_data.csv \
    --factor-file pool_36m.json \
    --start-date 2024-01-01 \
    --end-date 2024-12-31 \
    --top-n 8 \
    --rebalance-period 20 \
    --weighting sharpe_weighted \
    --output-dir strategy_results \
    --plot
```

#### 方式 3: Python 脚本

```python
import pandas as pd
from strategy import IntegratedStrategy

# 初始化策略
strategy = IntegratedStrategy(
    factor_file='pool_36m.json',
    top_n_stocks=8,
    rebalance_period=20,
    weighting_strategy='sharpe_weighted'
)

# 加载数据
data = strategy.load_data('am_pm_base_data.csv')

# 运行
results = strategy.run_full_strategy(
    data,
    start_date=pd.Timestamp('2024-01-01'),
    end_date=pd.Timestamp('2024-12-31'),
    use_predictions=True
)

# 查看结果
print(results['strategy_metrics'])
```

### 4. 查看结果 (View Results)

运行后，查看 `strategy_results/` 目录：

```bash
ls -l strategy_results/

# 查看性能指标
cat strategy_results/metrics.json

# 查看每期收益
head strategy_results/strategy_results.csv

# 查看选股历史
cat strategy_results/pool_timeseries.csv
```

### 5. 理解结果 (Understand Results)

策略会输出以下关键指标：

- **total_return**: 总收益率 (越高越好)
- **annualized_return**: 年化收益率
- **sharpe_ratio**: 夏普比率 (风险调整后收益，越高越好)
- **max_drawdown**: 最大回撤 (越小越好)
- **win_rate**: 胜率

**目标**: `strategy.total_return > benchmark.total_return`

### 6. 调优策略 (Tune Strategy)

#### 调整选股数量

```bash
# 选10只股票而不是8只
python strategy/main_strategy.py \
    --data am_pm_base_data.csv \
    --top-n 10 \
    --output-dir strategy_results_top10
```

#### 调整调仓周期

```bash
# 每10天调仓而不是20天
python strategy/main_strategy.py \
    --data am_pm_base_data.csv \
    --rebalance-period 10 \
    --output-dir strategy_results_10d
```

#### 尝试不同的权重策略

```bash
# 使用等权重
python strategy/main_strategy.py \
    --data am_pm_base_data.csv \
    --weighting equal_weight \
    --output-dir strategy_results_equal

# 使用预测收益加权
python strategy/main_strategy.py \
    --data am_pm_base_data.csv \
    --weighting return_weighted \
    --output-dir strategy_results_return

# 使用夏普比率加权 (推荐)
python strategy/main_strategy.py \
    --data am_pm_base_data.csv \
    --weighting sharpe_weighted \
    --output-dir strategy_results_sharpe
```

#### 不使用Chronos预测（纯因子策略）

```bash
python strategy/main_strategy.py \
    --data am_pm_base_data.csv \
    --no-predictions \
    --output-dir strategy_results_factor_only
```

#### 使用不同的Chronos模型

```bash
# 使用更快但精度略低的tiny模型
python strategy/main_strategy.py \
    --data am_pm_base_data.csv \
    --chronos-model amazon/chronos-bolt-tiny \
    --output-dir strategy_results_tiny

# 使用更大更准确的base模型
python strategy/main_strategy.py \
    --data am_pm_base_data.csv \
    --chronos-model amazon/chronos-bolt-base \
    --output-dir strategy_results_base

# 使用最新的Chronos-2模型
python strategy/main_strategy.py \
    --data am_pm_base_data.csv \
    --chronos-model amazon/chronos-2 \
    --output-dir strategy_results_chronos2
```

### 7. 故障排除 (Troubleshooting)

#### 问题: 找不到数据文件

```bash
# 确认文件存在
ls -l am_pm_base_data.csv

# 或生成样本数据
python example_strategy_run.py
```

#### 问题: Chronos模型下载失败

```bash
# 设置HuggingFace镜像（中国大陆）
export HF_ENDPOINT=https://hf-mirror.com

# 或者使用CPU版本
python strategy/main_strategy.py \
    --data am_pm_base_data.csv \
    --chronos-model amazon/chronos-bolt-tiny  # 更小的模型
```

#### 问题: GPU内存不足

```bash
# 使用CPU
export CUDA_VISIBLE_DEVICES=""

# 或使用更小的模型
python strategy/main_strategy.py \
    --data am_pm_base_data.csv \
    --chronos-model amazon/chronos-bolt-tiny
```

### 8. 下一步 (Next Steps)

1. **优化因子**: 修改 `pool_36m.json` 中的因子表达式
2. **特征工程**: 在 `alphagen_data_pipeline` 中添加新特征
3. **回测分析**: 详细分析 `strategy_results/` 中的结果
4. **参数优化**: 网格搜索最佳参数组合
5. **风险管理**: 添加止损、止盈、仓位控制等规则

### 9. 参考资料 (References)

- 详细文档: `STRATEGY_README.md`
- Chronos 文档: [GitHub](https://github.com/amazon-science/chronos-forecasting)
- 策略代码: `strategy/` 目录
- 示例代码: `example_strategy_run.py`

### 10. 常见问题 (FAQ)

**Q: 策略没有跑赢基准怎么办？**

A: 尝试以下方法：
- 调整 `top_n` 和 `rebalance_period`
- 尝试不同的 `weighting_strategy`
- 优化 `pool_36m.json` 中的因子
- 增加 `lookback_window` 和 `prediction_horizon`

**Q: 如何加速回测？**

A:
- 使用更小的Chronos模型 (`chronos-bolt-tiny`)
- 减少回测时间范围
- 增加 `rebalance_period` (减少调仓次数)
- 使用 `--no-predictions` 禁用预测

**Q: 如何处理缺失数据？**

A: 框架会自动处理NaN值，但建议：
- 确保数据质量
- 检查 `alphagen_data_pipeline` 的输出
- 使用更长的历史数据

**Q: 能否实盘交易？**

A: 当前框架用于回测。实盘交易需要：
- 连接交易API
- 添加实时数据源
- 实现订单管理
- 增强风险控制

---

**开始你的量化之旅！祝你好运！🚀**
