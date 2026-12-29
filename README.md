# factor-evaluation 开发规格 v1

**状态 · 2026-12-15 · 已实现 v1.0.0**　|　包名 `factor-evaluation`　|　导入名 `factor_evaluation`　|　方法版本 `1.0`

这个库评估**截面选股因子**。给定当时可见的信号和股票池，它要同时说明预测能力、可获得的分组收益、调仓成本、样本稳定性，以及相对现有信号的增量。使用者可以从汇总数字追到具体日期、组别、证券和费用。

本页及以下五章共同取代此前的两份草案。**实现完成的标准包括统计、收益路径和对照实验**。只有 IC 和分组均值时，仍属于中间版本。当前包已按规格实现并可通过 `pip install -e .` 或构建 wheel 安装；第 3 章研究实验辅助函数另提供于 `factor_evaluation.research`（不扩充根包导出）。

## 开发导航

[因子版本比较、批量准入与诊断](docs/research-comparison.md) 介绍三个独立研究子模块。它们复用 FE 2.0 的统计与准入逻辑，安装时请锁定包含这些子模块的提交。

| 实现顺序 | 规格 | 完成后应能回答 |
|---|---|---|
| 0 | [从旧工程固定基线](docs/migration.md) | 从哪些代码提取行为，哪些旧结果需要有意改变？ |
| 1 | [面板与统计](docs/statistics.md) | 谁进入样本？信号能否排序？缺失是否改变了组别？ |
| 2 | [组合与收益](factor-return-design.md) | 当时选了谁？何时成交？毛收益、超额、费用、净值如何复算？ |
| 3 | [完整实验](docs/research.md) | 持续多久？是否稳健？去掉风格暴露后如何？加入基线是否有改善？ |
| 4 | [验收与反例](docs/acceptance.md) | 数值、时点、缺失、费用、样本外边界和迁移结果是否符合预期？ |
| 5 | [框架契约与红线](docs/framework_contracts.md) | 全仓统一校验底座、不可变容器、退化边界与因果红线有哪些？ |

**开发起点**。先读第 4 章的迁移地图，运行 [数值样例](docs/examples/acceptance.py) 的 `--reference` 模式。先实现一次单因子调用并核对逐日结果，再实现组合路径。交付前用同一组输入执行 `--package` 模式，再完成第 5 章其余测试。不要先写批处理、注册框架或可视化。

## 一、责任归属

| 责任方 | 拥有的逻辑 | 与本库的交界 |
|---|---|---|
| 数据平台与数据评估 | 快照、复权、数据源可信度、发布时间、历史修订 | 调用方准备点时可见的完整交易日历、入池掩码、收益和基准 |
| `factor-compute` | 因子表达式、字段映射、计算、缓存 | 按 `date × symbol` 传数值。原始字段只要满足同一可用时间要求也可以直接评估 |
| `quant-core` | 无状态数学函数 | 复用截面相关、显著性、重采样、绩效等同口径函数。差异见第 4 章 |
| **本库** | 样本计数、统一分组、截面检验、固定规则的等权因子组合与可复核的收益路径 | 接收内存面板，返回结构化证据。不预设哪个方向赚钱，不发布证书 |
| 研究应用、`qsearch` | 样本外窗口、方向选择、基准和成本假设、试验全集、并行、报告、组合合成 | 按第 3 章重复调用与配对比较。保存试验和输入版本，负责多重检验 |
| 回测与策略评估、准入系统 | 交易约束、账户、执行模拟、完整策略绩效、准入和退出 | 不把标准因子组合当作实际账户，不在本库做订单撮合或审批 |

**业务边界**。支持日频截面、离散和连续信号、分位组、多头、低组、高减低、相对基准、等权组内持有、线性非对称成本。时序择时、盘中事件、预测模型训练、优化权重、多批资金叠加、借券及成交约束交给对应研究或回测项目。若组内持仓遇到不可交易证券，参考实验的结果仍基于假设成交，不能标为可执行回测。

## 二、用户如何调用

### 两个计算入口和一个汇总函数

`evaluate` 衡量某个期限上的预测力。`factor_portfolios` 验证独立做多各组的逐日收益。两者必须使用相同的成员分组函数。在相同日期、股票池、因子和组数下，未来价格不能改变分组。`summarize_portfolios` 只消费既有路径，防止为了更换年化参数重跑交易。

以下为 **Python 接口约定**，参数无隐式业务默认值。第一个参数可按位置传入，其余必须用关键字。`Frame`、`Series`、`Dates` 分别表示 pandas 的 `DataFrame`、`Series`、`DatetimeIndex`。

```python
from __future__ import annotations
from typing import Literal
from pandas import DataFrame as Frame, DatetimeIndex as Dates, Series

def evaluate(
    factor: Frame, *, forward_returns: Frame, eligible: Frame,
    entry_shift: int, horizon: int, method: Literal["rank", "pearson"],
    min_observations: int, min_dates: int, groups: int, nw_lags: int,
) -> EvaluationResult: ...

def factor_portfolios(
    factor: Frame, *, asset_returns: Frame, eligible: Frame,
    decision_dates: Dates, entry_shift: int, groups: int, min_members: int,
    direction: Literal["high", "low"], benchmark_returns: Series,
    buy_cost_bps: float, sell_cost_bps: float,
) -> PortfolioResult: ...

def summarize_portfolios(
    path: PortfolioResult, *, periods_per_year: int,
    risk_free_annual: float, min_periods: int,
) -> Frame: ...
```

根包导出以上函数和 `EvaluationResult, EvaluationParameters, EvaluationSummary, PortfolioResult, PortfolioParameters`。这些记录为 `@dataclass(frozen=True, slots=True)`，字段按各章定义。参数记录仅含标量及日期元组，`method_version="1.0"`。结果表归调用者独享，冻结外层对象不会冻结 pandas 表。调用前后不修改原输入，不持有输入切片供后续使用。

### 同一个信号跑两种实验

下例假设 `prices` 是无缺失、同一复权口径的正价格宽表，`factor`、`pool` 已在完整交易日历对齐，`index_prices` 是同轴基准价格序列。实际稀疏行情按第 1 章构造，不能对停牌和退市一律补零。

```python
from quant_core.evaluation import forward_returns
from factor_evaluation import evaluate, factor_portfolios, summarize_portfolios

s, h = 1, 5
target = forward_returns(prices, h, entry_shift=s)
r1 = prices.pct_change(fill_method=None)
benchmark = index_prices.pct_change(fill_method=None)

stats = evaluate(
    factor, forward_returns=target, eligible=pool,
    entry_shift=s, horizon=h, method="rank", min_observations=30,
    min_dates=60, groups=5, nw_lags=5,
)
path = factor_portfolios(
    factor, asset_returns=r1, eligible=pool,
    decision_dates=prices.index[:-(s+1):5], entry_shift=s,
    groups=5, min_members=5, direction="high", benchmark_returns=benchmark,
    buy_cost_bps=5.0, sell_cost_bps=10.0,
)
metrics = summarize_portfolios(
    path, periods_per_year=252, risk_free_annual=0.0, min_periods=60,
)
print(stats.summary.ic_mean, metrics.loc[5, "total_return"])
```

上例的 IC 逐日计算，组合每五个交易日换仓。两者观测频率不同。对账时只取相同决策日、相同成员和完整持有区间，具体等式见第 2 章。参数为示例，无统一合格阈值。

## 三、工程约束与目录

采用 Python ≥3.11，初始依赖范围与本地 `quant-core` 对齐，NumPy `>=1.26,<2.5`，pandas `>=2.2,<3`。首次差分固定 `quant-core` 提交 `78f9f45d77fc5c6ca1b8d5abbfccb1ef87f48e15`。将最终验证过的依赖写入锁文件。SciPy、statsmodels、pytest、Hypothesis 仅用于开发和交叉验证。不能靠开发机其他仓库已安装或 `sys.path` 补丁使测试通过。

```text
src/factor_evaluation/
    __init__.py          公开导出
    results.py           冻结参数、结果和表字段约定
    _math.py             零 SciPy 正态/Student-t/不完全 Beta 精确计算
    _validate.py         输入校验与错误定位（含 ns 时间戳越界与 eligible NaN 拦截）
    _groups.py           唯一的分组与 Spearman/常量判别实现
    statistics.py        evaluate、long_short_attribution、样本统计及 IC
    _inference.py        样本门槛、缺口、显著性
    hygiene.py           数据体检：覆盖/自相关/前瞻泄漏/PIT 截断/零膨胀/市值暴露
    portfolios.py        factor_portfolios（含可选真实约束）、基准归因、相位与成本压力测试
    _settlement.py       市值漂移、费用求解与资产守恒
    performance.py       summarize_portfolios 与 summarize_portfolios_extended（反鬼影/Lo SE）
    research.py          半衰期、中性化及审计、purged_oos_split、消融对比与容量压力
    slices.py            条件切片评估、配对/Welch(Student-t) 差值检验与因果门控
    overfit.py           安慰剂（含双零 RNG 移位）、块自助法、DSR、CSCV PBO 与 FDR
    governance.py        兼容门面（shrunk_ir_weights 已标 deprecated，迁至 alpha-governor）
    orthogonality.py     截面/IC 序列去重、对称/序贯正交、尾部相关（cluster_capped_weights 已标 deprecated）
    attribution.py       Fama-MacBeth WLS 纯 Alpha 归因与因果拥挤度监控
    screening.py         发现集锁定反过拟合因子初筛与聚类去重
    admission.py         六项硬准入漏斗、批量去重与因果结算生命周期状态机
    py.typed
tests/
    unit/                公式、边界和字段
    property/            输入不变、因果性、会计恒等式
    integration/         标签与路径对账、完整研究实验
    differential/        独立参考值和旧工程冻结样例
docs/                    研究约定、开发和验收文档
```

- `results` 与校验函数不依赖业务入口。统计和组合仅共享校验、分组与结果定义。绩效只依赖已生成的路径。私有模块不可倒向导入根包。
- 无运行时文件或网络读写、环境变量、系统时钟、注册中心、数据库、进程池、全局缓存或隐藏随机数。持仓和现金只存在于单次调用中，处理完整条路径后释放。
- 先保证可读的逐日参考实现。宽表输入规模 T×N，分组排序上界 O(T·N log N)，逐日持仓工作区 O(N)，调仓明细按非零持仓规模生成。禁用逐因子堆积三维全量面板。批处理在调用方按因子流式取摘要。
- 版本冻结范围包括轴、方向、时点、缺失、费用、样本分母和字段语义。修改这些内容需增加方法版本并附差分。修复会改变数值的缺陷同样记录变化，不提供复刻历史错误的运行开关。

## 四、交付定义

1. 三个公共函数能在只安装运行时依赖的环境中工作，所有表有固定键、列和单位，空结果仍保留同一结构。
2. 两个入口通过无成本跨期对账、首日建仓费、漂移、负方向、缺失持仓、不可达调仓和基准断点测试。
3. 第 3 章实验能由调用方仅用公开结果完成。基线、候选、成本、分段和全部尝试都能追溯，未提供的数据明确标注不可评估。
4. 第 4 章同源差分已解释，旧系统不因安装新库改变行为，正式证书流程单独验收。
5. 第 5 章的数值、性质、打包和回退检查全部完成。没有依赖旧仓库运行的常规测试，没有无法解释的数值差异。

### 因子清单交接

发布清单时同时提供计算与评估代码的真实 Git 提交，生产任务使用完整 40 位。
读取历史清单时兼容 7 至 40 位非全零的十六进制提交号。生成时间必须含时区。
缺失来源的旧清单应保留在研究档案中，重新取得原始凭证后再导出。
命令行使用 `--factor-compute-commit` 和 `--factor-evaluation-commit`。
源码检出可以解析自身的评估提交，安装包调用方须显式提供。摘要只校验内容一致性。
本版依赖已发布的 `quant-core==2.0.0`。
