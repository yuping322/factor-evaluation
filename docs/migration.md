# 4 · 从 analysis_v2 拆分与切换

[开发总纲](../README.md) · [验收清单](acceptance.md)

## 4.1 迁移地图

本次核对了本地 `analysis_v2`（HEAD `0b2003c5`，含工作区变更）、`quant-core`（`78f9f45`）和 `factor-compute`（`7c8ac3e`）。下文旧源码路径相对 `analysis_v2/analysis_v2/`，测试路径相对仓库根目录。旧评估目录共有 169 个 Python 文件，其中 90 个在 `statistics/`。按行为选取逻辑，不能把整个目录当作一个可移植包。

| 旧实现 | 拆分决定 |
|---|---|
| `evaluation/statistics/facade.py` 的 `FactorEval.ic`、`ic_summary`、`group_returns` | 从这里提取调用样例和回归用例。保留逐日证据，删除隐式移位、历史别名和绩效字段 |
| `core/ic_core.py`、`evaluation/statistics/quality_gate.py` 的 `_analyze_ic`、`_analyze_group_returns` | 对照 IC、分组、价差的计算语义。已有通用算法直接复用 `quant-core`，阈值和打分留在旧工程 |
| `core/panel.py`、`evaluation/pool_filters.py`、`evaluation/unified_types.py` 的 `FactorSpec.resolve` | 构造标签、股票池、解析表达式都由上游完成。新库不认识股票代码规则、行情字段、因子名称或表达式 |
| `api/__init__.py` 的 `quick_eval`、`evaluate_factors` 和 `evaluation/statistics/enhanced_metrics.py` | 作为迁移消费者，保留取数、旧表头、排序及展示。先比对未舍入的中间值 |
| `evaluation/` 下的 `reporting/unified.py`、`gates/`、`protocol/v1.yaml`、`statistics/ledger.py` | 证书、协议、评分、试验账本、策略回测、文件报告继续由旧应用管理 |
| `evaluation/` 下的 `pipeline/engine.py`、`reporting/`、`_compat.py` | 批处理、缓存、并发、历史导入兼容都留在调用方。旧 README 所称离线 CLI 的实现位于 `pipeline/` |

以下两个行为会直接影响拆分。

- `UnifiedEvaluator.evaluate()` 即使传了 `record=False`，仍会进入报告生成步骤，还可能加载行情和辅助数据。调用它不能保证无副作用。
- `evaluate_batch()` 先并发执行单因子评估，再补批次 FDR。启用记账时，单因子记录可能早于最终批次裁决。新库只返回单次统计，正式流程应在批次检验完成后另存最终裁决，并单独保留全部尝试记录。

下列旧工程路径相对 `analysis_v2/analysis_v2/`。

| 原实现 | 借鉴与修正 |
|---|---|
| `evaluation/statistics/facade.py::FactorEval.long_short` 与 `evaluation/statistics/ic/factor_returns.py` | 旧路径分别按排序截取人数和百分位阈值选两端。对 10 只无并列股票分 5 组，百分位 ≥ 0.8 会选出 3 只，按人数截取为 2 只。统一复用同一分组函数 |
| `backtesting/factor_gauntlet.py` | 保留逐年、样本外、单因子收益、与基线比较的实验清单。去掉硬编码阈值和通过、淘汰结论 |
| `backtesting/factor_strategy.py`、`backtesting/strategy_runner.py` | 借鉴信号到权重的路径与测试。核对执行延迟和持有收益起点。旧代码会对价格收益缺失填零，不能作为新版持仓缺失的验收标准 |
| `evaluation/reporting/evaluation_backtest_bridge.py` | 保留预测力与收益并列展示的目标。删除用 IC 均值乘年化系数推算收益的做法。对未来收益乘以 2，Rank IC 不变，分组收益却翻倍 |
| `quant_core.backtest.backtest_weights` | 现有接口按相邻权重差的一半计换手，第一行换手为零。不能直接满足首次建仓计费、按漂移后市值调仓和非对称成本。本次在因子库私有模块实现约定的结算，未来公共计算层提供等价接口且差分通过后再替换 |

## 4.2 逐项对照旧口径

| 容易混淆的地方 | 旧实现 | 新库及迁移处理 |
|---|---|---|
| 时间对齐 | `core/panel.build_returns_panel` 用当日到第 h 日收益并截尾，`FactorEval.ic` 还允许 `signal_delay`。核心库构建收益默认次日入场 | 回放旧结果时先明确偏移。只有标签构造方移位。差分按同一决策日比较 |
| ICIR | `FactorEval.ic_summary` 的 `ir/ic_ir` 带 `√N`，`true_ir` 和 `core.ic_core.ic_ir` 才是均值除以标准差 | 与 `true_ir` 或未舍入的核心值对照。旧阈值不可直接沿用。旧表头转换留在旧应用 |
| “5 日 IC” | `enhanced_metrics.ic_lag5` 取第 5 天的单日收益，`build_returns_panel(..., [5])` 取累计 5 日收益 | 前者对应 `(s=4,h=1)`，后者对应 `(s=0,h=5)`。分别调用，不共用“衰减”字段 |
| 并列值 | `FactorEval.group_returns` 按列先后打破并列，其他分组路径另有处理 | 新版同值同组。无并列且分界相同的样例做等价回放，有并列样例按新公式验收 |
| 缺失标签 | 旧分组均值可跳过部分缺失收益 | 新版显示成员数和标签数，不完整组留空。比较报告单列有效价差天数变化 |
| Newey–West | `core.ic_core.ic_newey_west_tstat` 滞后协方差按 `n-lag` 除，新版 `quant-core` 按 `n` 除 | 旧值仅用 `legacy_newey_west_tstat` 做离线对照。新结果使用 `newey_west_tstat`，不在公共接口增加兼容开关 |
| 多重检验 | `protocol/v1.yaml` 指定 BHY，`unified_types.py` 映射到 Benjamini–Yekutieli。当前核心库另有 BH | 单次结果只输出原始 `nw_p`。旧批次保留原检验族和 BHY，禁止用 BH 静默替换。跨窗口挑选最优结果同样属于调用方的多重检验问题 |

## 4.3 分批实施清单

| 阶段 | 开发任务 | 每一步的退出条件 |
|---|---|---|
| M0 基线 | 冻结 3 组输入，包括纯合成、历史回归缺陷、调用方授权的固定行情快照。分别保留连续值、并列值、缺失、反向及稀疏信号 | 记录源码提交、未提交差异摘要、输入版本、轴指纹、时点、依赖和输出。数值不依赖报告舍入 |
| M1 样本 | 实现类型、校验、计数、分组、结果 schema | 组号与标签缺失独立。跨入口共用一套分组测试，重排列的成员集合一致 |
| M2 统计 | 衔接 IC、方向、描述统计、NW、价差与单调性 | 手算样例和旧同口径日期差分通过。缺口和退化不被当成有效零 |
| M3 组合 | 先零成本漂移，再日历、非对称费用、缺失与现金、基准、绩效 | 毛收益跨期对账、买卖与费用守恒、无未来信息，运行第 5 章包模式 |
| M4 研究 | 以调用方样例串起多期限、分段、基线配对、费用和流动性实验 | 研究表能由公开结果生成，切片和独立冷启动有区分，候选顺序不影响单次输出 |
| M5 集成 | 旧调用方旁路双算，先探索入口，再正式路径，最后让其他项目独立消费 | 安装 wheel 后旧仓库不在导入路径，未解释差异为零。满足回退条件后才移除具体旧计算 |

### 差分的最小粒度

- 先把 `FactorEval.ic` 的已对齐输入与 `core.ic_core.cross_sectional_ic` 对齐。对 `signal_delay>0` 的旧输出先恢复决策日键。旧算法在截断日期后移位时，要单列丢掉的边界行。
- 每日差分表至少含 `case_id, date, n_pairs_old, n_pairs_new, ic_old, ic_new, spread_old, spread_new, reason`。成员差异另表含 `case_id,date,symbol,old_group,new_group`。收益按 `date,group` 逐行比较组员、调仓前市值、费率、成交额、净值，不能只比较年化。
- 用 `MATCH, TIME_ALIGNMENT, TIE_RULE, GROUP_BOUNDARY, MISSING_LABEL, ICIR_SCALE, HAC_DENOMINATOR, WEIGHT_DRIFT, FEE_BASE, UNKNOWN` 标出首个差异，保留后续连带影响。每个有意改变的原因必须有独立手算或参考实现证明。`UNKNOWN` 数量必须为零。
- 历史数据仅保存在调用方授权环境。公共仓库保存合成输入、预期输出及可复现规则，不复制本机数据目录或账本。

### 依赖实现决策

| 目标 | 首选 | 必须额外检查 |
|---|---|---|
| 同日相关 | `quant_core.evaluation.cross_sectional_ic` | 调用前轴完全一致。先按有效配对在原值上做近常量判断，防止先排名掩盖退化 |
| IC 摘要与 NW | `ic_summary, newey_west_tstat` | 先处理门槛、零标准差、日历缺口，核对双侧 p 和方差。核心库某些函数对空值返回零 |
| 分组 | 新库私有 `_groups` | 核心库 `quantile_bucket` 以列顺序拆并列值，`long_short_quantiles` 使用阈值，均不满足本文分组合同 |
| 绩效 | `annualized_return, drawdown_series, sharpe_ratio` 等同口径函数 | 显式几何年化，回撤前补单位净值，核对 ddof、无风险利率、首日费用和不可用分母 |
| 回测与成本 | 私有 `_settlement` | 不同时使用另一层 lag 或重复扣费。若公共库以后支持等价结算，先差分再替换 |
| 行业与市值 | 调用方按第 3 章做同截面 OLS | 旧 `ic/neutralized_ic.py` 依次处理行业和市值。当前核心库 `neutralize` 使用静态行业与百分位秩，不能直接宣称三者等价 |

### 旧消费者字段对照

| 旧字段或消费者 | 读取位置 | 适配要求 |
|---|---|---|
| `FactorEval.ic_summary.true_ir` | `summary.ic_ir` | 原精度核对。旧别名 `ir/ic_ir` 仅在旧应用按旧样本和阈值语义兼容 |
| `ic_nw_p_value` | `summary.nw_p` | 缺失不当作显著或自动通过。重跑批次校正并保留原试验 ID |
| `q1_return, q5_return` | `by_group.mean_return` | 仅 G=5 时对应 1 和 5。分组各自均值之差与共同有效日价差均值可能不同 |
| `spread_return` | `summary.spread_mean` | 持有期差值，不年化。旧 `annualized_spread` 不直接映射到做多组 CAGR |
| `coverage` | `daily.n_factor` 与 `daily.n_eligible` | 写明逐日均值或总计数比。不得用标签覆盖率代替 |
| `grade, score, status, ledger_hash` | 旧应用 | 新库无这些字段。不得把样本原因直接翻译成 PASS 或 FAIL |

### 切换与回退

`quick_eval → compute_enhanced_metrics` 先旁路比对，`evaluate_factors` 再验证分组与同名指标，之后接 `QualityAnalyzer` 与 `pipeline/engine.py`。正式 `UnifiedEvaluator` 放在最后。双跑只让旧正式路径写账本和证书，新侧只取内存结果，防止一个尝试被算两次。历史阈值、FDR、评级或最终证书若受口径变化影响，保留原正式路径，另行验证新协议并标明生效版本。不要覆盖历史文件。

回退由调用方切回旧函数及对应依赖锁。发布新 wheel 不应改变老工程的导入。新库没有状态迁移、账本补写或自动数据修复步骤。正式路径未切换前，即使新库的单元测试全部通过，也不能声明旧工程迁移完毕。
