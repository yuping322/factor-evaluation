# 1 · 面板、截面统计与结果契约

[开发总纲](../README.md) · [下一章，收益路径](../factor-return-design.md)

**一次统计调用只处理一个因子、一个收益窗口、一个样本范围。** 多因子、多期限、不同股票池和样本外窗口都由调用方重复调用。同一因子的单独结果不随同批候选、线程数或输入顺序变化。

以下为 `evaluate` 的调用示例，完整签名见开发总纲。

```python
from factor_evaluation import evaluate

result = evaluate(
    factor,                    # DataFrame[date × symbol]
    forward_returns=target,    # 同轴，已按决策日标记
    eligible=pool,             # 同轴，bool，无缺失
    entry_shift=1,
    horizon=5,
    method="rank",
    min_observations=30,
    min_dates=60,
    groups=5,
    nw_lags=5,
)

result.summary.ic_mean
result.daily["ic"]
result.by_group
```

示例中的参数全部显式传入，数值只用于演示。样本门槛决定统计量是否可计算，不代表因子合格标准。包内不读取默认协议。

## 1.1 输入约定

| 输入 | 约定 |
|---|---|
| 三张宽表 | 行为同一交易日历上的决策日，唯一、严格递增、无时区的日级 `DatetimeIndex`。列为唯一、非空的标的字符串。三表行列标签及顺序完全一致，两轴均非空 |
| `factor` | 在决策时点已知的实数值。允许缺失。原始字段、标准化因子和已中性化因子均可使用 |
| `forward_returns` | 简单收益率，小数单位，1% 写作 0.01。缺失表示标签不可得。价格、百分数和对数收益应在上游转换 |
| `eligible` | 决策时点已知的入池资格。全市场也显式传全真矩阵。不可根据未来有无收益倒推资格 |
| `entry_shift`、`horizon` | 相对决策日的入场偏移和持有期，单位为交易日。前者为非负整数，后者为正整数。描述标签，库内不执行移位 |
| `method`、`groups` | `rank` 为 Spearman，`pearson` 为原值相关。组数为至少 2 的整数 |
| `min_observations`、`min_dates` | 每日至少有多少有效配对、至少有多少有效日期才能汇总。均为至少 2 的整数。固定门槛，样本少时不自动降低 |
| `nw_lags` | 非负整数，按交易日计。第一版要求覆盖重叠窗口，即至少为 `horizon - 1`。实际有效日期不足时不自动缩短 |

拒绝无穷值、非数值因子或收益、缺失的布尔掩码、重复轴、错位轴及非法参数。类型错误抛 `TypeError`，取值或轴错误抛 `ValueError`，指出具体参数。不得静默取交集、改代码大小写、补值、排序后掩盖错位或修改输入。稀疏因子由调用方先重建到完整日历，缺失保留为空。

`factor_compute.get_factors()` 返回长表。调用方可用 `frame[name].unstack("symbol")` 转宽，核对代码映射后再对齐到样本日历。新库无需依赖 `factor-compute`。

## 1.2 标签只构造一次

同一价格口径下，决策日为 `t`，入场偏移为 `s`，持有期为 `h`。

```text
target[t] = price[t + s + h] / price[t + s] - 1
```

例如连续三天的价格为 100、110、99。第一天的信号配当天入场、持有一天的收益为 +10%，配次日入场、持有一天的收益为 −10%。两者都放在第一天这一行。因子和标签不得再移动一次。

- 上游先在完整交易日历构造标签，再截取研究区间。尾部没有退出价时保留缺失。样本外分段时由调用方剔除跨越允许边界的标签。
- 完整正价格面板可用 `quant_core.evaluation.forward_returns`，显式指定 `entry_shift`。当前实现拒绝非有限价格，稀疏行情应由上游按各市场规则构造标签，不能为调用它而填充停牌价格。
- 库可以检验轴和参数，无法仅凭收益数字还原发布时间、真实成交条件或复权口径。调用方保存快照、样本定义、标签构造依据和版本，负责时点审计。

<a id="metrics"></a>

## 1.3 每天如何计算

先定样本，再看收益。对每个决策日保留三层计数。

```text
U = eligible
X = U 且因子有值
P = X 且未来收益有值
```

1. **覆盖率**。因子覆盖率为 `|X| / |U|`，标签覆盖率为 `|P| / |X|`。分母为零记缺失。最后几天标签未成熟不会拉低因子覆盖率。
2. **截面 IC**。在 `P` 上计算，秩相关在有效配对内取平均秩。配对少于门槛、因子或收益截面退化时，当日 IC 缺失。日历行保留。调用 `quant_core.evaluation.cross_sectional_ic`，用固定样例约束常量、近常量和并列值的行为。
3. **分组**。只根据 `X` 的因子值升序分组，绝不让未来标签决定组别。设平均秩从 1 开始，组号为 `1 + floor(groups × (rank - 0.5) / |X|)`。相同值同组，允许空组。因子为常量或 `|X| < groups` 时不分组。此规则与当前 `quant_core.factors.quantile_bucket` 按列顺序拆并列值的规则不同，不能直接替换。
4. **组收益**。记录每组入组数和有收益数。第一版采用严格口径，非空组全部成员都有收益且当日 `|P|` 达标才给出等权均值。缺标签不补零、不删成员后重排。任一端组不可计算时，价差缺失。IC 仍可在配对足够时成立。
5. **价差**。固定为最高组减最低组。保留原始符号，不根据历史 IC 翻方向。仅用于描述分组差异，不对重叠持有期做复利、年化或模拟成交。

**统计汇总**按有效日等权。IC 标准差用样本标准差，`ICIR = mean(IC) / std(IC, ddof=1)`。正向占比只统计严格大于零的日子。Newey–West 检验使用明确的滞后数，返回双侧 p 值。去掉首尾无效日后若中间还有无效日，保留描述统计，停算该检验，避免把跨缺口的观测当相邻交易日。

**缺失标签的代价**。严格分组规则会减少可用天数，尤其是大股票池和长持有期。调用方应同时展示 `n_spread / n_dates` 和各组标签缺失数，检查缺失是否集中在某一端。迁移时若价差有效日大幅下降，应先核查退市收益和停牌规则，并保留旧报告路径，不能把剩余日期的均值直接当作全样本结果。

## 1.4 返回值

`EvaluationResult` 是一次调用的独立结果。结构用冻结的数据类，返回表由本次调用新建，调用方修改表不能影响输入或下次结果。

| 字段 | 粒度与内容 |
|---|---|
| `parameters` | 七个显式计算参数的不可变副本，另带 `method_version`。不保存输入面板和业务路径 |
| `daily` | 每个决策日一行，含 `n_eligible, n_factor, n_pairs, factor_coverage, label_coverage, ic, spread, ic_reason, spread_reason` |
| `by_group` | 每个 `(date, group)` 一行，组号 1 到 G，含 `n_members, n_returns, mean_return`。空组也保留 |
| `summary` | `n_dates, n_ic, n_spread, ic_mean, ic_std, ic_ir, ic_positive_ratio, nw_t, nw_p, spread_mean`，以及 `ic_reason, ir_reason, nw_reason, spread_reason` |

`n_dates` 是输入日期数。IC 和价差各以自己的有效日数检查 `min_dates`，不足时只将对应汇总置空。IC 标准差低于 `1e-15` 时均值仍有效，ICIR 和检验置空。检验还要求 `n_ic > nw_lags + 1`。所有计数、逐日可用值和原因保留。数值缺失统一用 `NaN`，原因正常时为空，不返回无穷值，不用零、p=1 或通过标记替代无法计算。

原因按条件区分，例如 `NO_ELIGIBLE`、`TOO_FEW_PAIRS`、`CONSTANT_INPUT`、`EMPTY_GROUP`、`MISSING_LABEL`、`TOO_FEW_DATES`、`ZERO_IC_STD`、`IC_GAP`、`LAGS_TOO_LONG`。这些仅描述统计可用性。程序错误直接暴露，禁止捕获所有异常后返回一张空报告。

## 1.5 可直接实现的样本与分组算法

**校验顺序**。先验证参数类型、范围和枚举，再检查轴，最后检查数据。整数接受 Python 和 NumPy 整数，排除布尔值。数字型宽表拒绝布尔、复数、字符串和 object。可空数值类型转为 float64，缺失转 NaN。掩码可用无缺失的 nullable boolean。日期必须是零时分秒、无 NaT，列不得为空白。库不知道交易所日历，由调用方保证没有漏掉交易日。短面板允许门槛超过可用数，不因此拒绝整批输入。

`forward_returns` 约定为多头标的简单总收益，下界 −1。若要评估截面超额，可给同日所有证券减同一基准后在调用方分析分组差，保留本接口的标的总收益定义。`factor` 可以是任意有限实数或缺失。禁止根据收益的量级判断是否把百分数除以 100。

**分组伪代码**。在原日期行按标的标签取值，下列步骤不能使用未来收益。为避免接近组边界时的浮点误差，可使用两倍秩整数计算组号。

```text
members = eligible & factor.notna()
n = count(members)
labels = all_missing
if n >= G and population_std(factor[members]) > 1e-15 * max(1.0, abs(mean(factor[members]))) and min(factor[members]) < max(factor[members]):
    r2 = 2 * average_rank(factor[members])     # 最小值秩为 1
    labels[members] = 1 + ((r2 - 1) * G) // (2 * n)
```

例如，`[1,2,2,3]` 分两组产生 `[1,2,2,2]`，因为中间并列值的平均秩为 2.5，恰好在边界时归入上组。`[1,1,1,1]` 不分组。`[1,…,10]` 分五组时每组两只。同步重排列不改变成员。对于二元或高度离散信号，空组本身就是有效诊断，不自动修补。

对配对样本的退化检查使用原始数值的总体标准差及极差：若 `population_std(x) <= 1e-15 * max(1.0, |mean(x)|)` 或 `min(x) == max(x)`（与 `_groups.is_constant_1d` 一致），则两种相关方法均无效并记 `CONSTANT_INPUT`。即使因子全样本可分组，配对子集仍可能退化。反过来，当日标的收益完全相等时，IC 缺失而有效组的收益相等，价差应为 0。

### 完整表定义

第 1.4 节列出必备字段，下列是实现时应使用的**完整列序**。除非单独指定，表索引升序且唯一。所有结果表的日期层名为 `date`，组号层名为 `group`，编号 1 至 G。计数为 int64，比率和收益为 float64，缺失为 NaN，原因列用 pandas string，正常为 `pd.NA`。冻结记录中的原因字段用 `str | None`。

| 表或记录 | 索引 | 完整字段，按声明顺序 |
|---|---|---|
| `EvaluationParameters` | 无 | `entry_shift, horizon, method, min_observations, min_dates, groups, nw_lags, method_version` |
| `daily` | `date` | `n_eligible, n_factor, n_pairs, n_unique, factor_coverage, label_coverage, factor_mean, factor_std, p01, p50, p99, ic, spread, monotonicity, ic_reason, spread_reason, monotonicity_reason` |
| `by_group` | `date, group` | `n_members, n_returns, mean_return, reason` |
| `EvaluationSummary` | 无 | `n_dates, n_ic, n_spread, ic_mean, ic_std, ic_ir, ic_positive_ratio, nw_t, nw_p, spread_mean, ic_reason, ir_reason, nw_reason, spread_reason` |
| `EvaluationResult` | 无 | `parameters, daily, by_group, summary` |

- `n_unique`、均值、标准差和分位数在 X 内计算。标准差取总体口径，分位数为 1%、50%、99% 线性插值。空样本计数为零、分布量缺失。报表如需总体覆盖率，用总计数之比，不能用未加权的逐日均值替代。
- `monotonicity` 是当日组号与各组均值之间的 Spearman 相关。所有组均有值且不全相同才计算，G=2 时只反映方向。保留负号。区间摘要由调用方按有效日等权计算，并附有效天数。
- 输入按原始精度计算，禁止在统计、筛选、成本或汇总前舍入。中间计算产生非有限值时抛 `FloatingPointError`，标出指标和日期，不将它解释为正常样本缺失。

### 原因优先级

同一指标有多个问题时，从左向右取第一项。各指标独立判断。`NO_ELIGIBLE` 表示 U 为空，`NO_FACTOR` 表示 U 非空但 X 为空。

| 输出 | 优先级 |
|---|---|
| 当日 IC | `NO_ELIGIBLE → NO_FACTOR → TOO_FEW_PAIRS → CONSTANT_INPUT` |
| 每组收益 | `NO_ELIGIBLE → NO_FACTOR → TOO_FEW_MEMBERS → CONSTANT_INPUT → EMPTY_GROUP → TOO_FEW_PAIRS → MISSING_LABEL` |
| 价差 | 只检查两个端组，按上一行顺序取最先出现的原因 |
| 单调性 | 先看所有组的原因，再看 `CONSTANT_GROUP_RETURNS` |
| IC 汇总、价差汇总 | 各自未达到有效日期门槛时 `TOO_FEW_DATES` |
| ICIR | `TOO_FEW_DATES → ZERO_IC_STD` |
| NW 检验 | `TOO_FEW_DATES → ZERO_IC_STD → IC_GAP → LAGS_TOO_LONG → INVALID_VARIANCE` |

其中 `TOO_FEW_MEMBERS` 为 X 数量小于 G，`EMPTY_GROUP` 为允许分组但该组无人。无法分组时所有组计数均为 0。`MISSING_LABEL` 指组内任一成员标签缺失。即使全组无标签也保留原成员数。`ic_reason` 在汇总层只控制均值、标准差和正向比例，后续比率或检验无效不会抹掉可用的描述统计。

## 1.6 显著性及误差口径

以有效日 IC 值 x₁…xₙ 为样本，`m` 为均值，`uᵢ=xᵢ−m`，L 为显式指定的滞后数。按顺序去首尾无效行，内有断点时不压缩时间轴做检验。

```text
γ(k) = Σ[i=k+1..n] uᵢ uᵢ₋ₖ / n
V    = γ(0) + 2 Σ[k=1..L] (1 − k/(L+1)) γ(k)
nw_t = m / sqrt(V/n)
nw_p = 2 · survival_probability_student_t(abs(nw_t), df=n−1)
```

这是本库为与核心库对账选定的有限样本参考口径。L=0 仍采用分母 n，不能用普通单样本 t 值替代。V 非正或无效时返回 `INVALID_VARIANCE`。优先使用 `quant_core.evaluation.newey_west_tstat`，前置检查样本和方差。核心函数的缺省返回对 `(0,1)` 同时可能代表合法零均值，禁止仅靠这两个数字判断出错。极端尾部以独立参考生存函数复核，详见验收章。

## 1.7 上游集成和防前视

```python
# frame 来自 get_factors(...)，日历与代码映射在调用方确定
assert frame.index.names == ["date", "symbol"]
assert frame.index.is_unique
wide = frame[name].unstack("symbol")
# 此处先审计意外丢掉的日期和标的，再显式 reindex
factor = wide.reindex(index=pool.index, columns=pool.columns)
```

由单期收益构建 h 日标签时，取从 t+s+1 到 t+s+h 的 h 个持有收益，连乘 `1+r` 再减 1。任一必要观测缺失则标签缺失，已由权威退市结算定义的终止回报可在上游单独构建。不得用 `dropna` 后的行号代替交易日偏移。使用分红复权时，收益口径与组合路径一致，不重复加现金分红。

对一个晚间公布的字段，选择“发布当日晚间形成信号、下一交易日收盘进入”时，信号仍标该日，s=1。若上游已把信号延至下一可交易决策日，则按新的决策时刻重新声明 s，不能沿用原延迟叠加。对每个研究样本，调用方至少保留一条可回放的 `available_at → decision_at → entry_at → exit_at` 记录。
