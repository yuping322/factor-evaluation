# 2 · 标准因子组合与收益验证

[开发总纲](README.md) · [截面统计](docs/statistics.md) · [下一章，研究实验](docs/research.md)

## 2.1 三种收益分别回答什么

| 证据 | 所需数据 | 产出与用途 |
|---|---|---|
| 每个决策日的未来收益 | 因子、当时股票池、已对齐的 h 日收益 | 各组均值、最高组减最低组、各组对同期基准的差。衡量排序能力 |
| 标准因子组合的逐日损益 | 因子、当时股票池、逐日标的收益、调仓日、基准、成本假设 | 各组毛净值和成本后净值、换手、回撤、多头超额。衡量固定构造下的经济价值 |
| 具体策略的回测表现 | 完整交易规则、资金与成交约束、真实或模拟成交 | 外部回测生成账户路径，由策略评估分析。因子库不解释具体策略规则 |

例如同一窗口最高组涨 2%，最低组跌 3%，基准涨 3%。高减低有 **5 个百分点**，但最高组跑输基准 **1 个百分点**。正向选股的证据很弱，价差主要来自低组落后。因而多头超额、低组相对基准和两端价差要同屏呈现。对于预先指定的反向因子，另列低组作为选股端的结果，不修改原始方向。

连续五日的未来收益每天都能计算，窗口却彼此重叠。不能把这些数字当日收益连乘。净值必须来自逐日实际持有权重与单期收益，或由调用方提供明确的非重叠投资路径。

## 2.2 两个主要计算入口

以下是拟定调用。两个入口共享同一份截面分组实现。均接收内存数据并返回独立结果，不共享运行状态。

```python
# 预测力。target_5d 已按决策日对齐，只在上游移位一次
stats = evaluate(
    signal, forward_returns=target_5d, eligible=pool,
    entry_shift=1, horizon=5, method="rank",
    min_observations=30, min_dates=60, groups=5, nw_lags=5,
)

# 经济价值。r1 按收益结束日标记，不接受上面的 target_5d
path = factor_portfolios(
    signal, asset_returns=r1, eligible=pool,
    decision_dates=dates, entry_shift=1,
    groups=5, min_members=10, direction="high",
    benchmark_returns=benchmark_r1,
    buy_cost_bps=5, sell_cost_bps=10,
)
```

所有数字都是示例。预测期限和调仓间隔相互独立。以交易日序列指定决策日，既可每隔五个交易日调仓，也可月末调仓。样本外分析须先冻结方向、股票池、成本、基准、调仓日和持有规则。

### 收益路径的固定规则

1. **标记时间**。以收盘到收盘为参考口径，`r1[d]` 表示从 d−1 收盘到 d 收盘的总收益。决策日 t 分组，d=t+s 收盘调仓，新持仓首次赚取 `r1[d+1]`。入场滞后只施加一次。s=0 仅用于收盘前已经可用的信号或明确标注的理论对照。
2. **确定成员**。沿用[截面统计](docs/statistics.md)的平均秩分组，只用当时可见的资格和信号。未来收益缺失不能更改成员。每一组独立从单位现金开始，调仓时组内等权。组人数低于门槛则该组转现金，有旧持仓时计卖出成本，并保留原因，禁止临时缩减组数。现金利率在该参考实验中固定为零。
3. **持有与换手**。先用旧持仓结算当天损益，再按漂移后的持仓计算交易额。两次调仓间股数不动，允许权重随价格漂移。首次建仓计费，期末按市值计价，不假设卖出。首个执行日记录建仓费用，初始净值 1 也参与回撤计算。执行日无后续持有区间的决策单独列示，不凭空补收益。
4. **交易费用**。各组仅做多。设调仓前资产为 V，股票市值为 aᵢ，目标权重为 wᵢ，扣费后资产为 Z。买卖费率 b、c 均为基点除以 10000，范围为 [0,1)。解下式，成交后的股票市值为 Z·wᵢ。全仓或全现金时均适用。

```text
B(Z) = Σ max(Z·wᵢ − aᵢ, 0)
S(Z) = Σ max(aᵢ − Z·wᵢ, 0)
Z + b·B(Z) + c·S(Z) = V
```

在 [0,V] 上用单调求根，校验资产守恒。分别输出买入额/V、卖出额/V、双边交易额/V 与费用/V。不能把半换手、双边交易额和单边费率混用。毛收益按扣费前当日持仓损益计算，净收益包含当天交易费。此处只模拟线性成本和可分割持仓。

5. **不可用数据**。持仓收益缺失时明确报出日期和证券，停止受影响组的路径并标记不完整，不能填零、跳日或删除该证券重算。退市结算、停牌估值和复权由上游负责。组净值归零时终止该组，不以单位资金重新开始。基准缺失时保留绝对收益，暂停对应的相对统计。
6. **比较基准**。基准由调用方提供，与收益同频、同日期、同币种。每日主动收益为组净收益减基准收益，累计相对收益为组净值除以同期归一化基准净值再减一。区分相对净值和累计收益百分点差。各组与基准使用同一起止点，首个执行日基准归一为 1。
7. **多空含义**。输出两个独立做多组的每日毛收益差 `high_minus_low`。它描述高组多头和低组空头各 100% 名义敞口的毛价差，不能直接当作无杠杆净收益。真实做空还要考虑融券可用性、借券成本和保证金。本库不把低组做多的净收益取负来模拟做空。

如果需要每天建立一批、各持有五天，应预先明确五批资金如何分配、是否净额交易和如何计费。可先按五种调仓起点分别跑完整路径，检查起点敏感性。五条路径的指标平均值不能替代合并账户回测。

### 输出结构

| 结果 | 最少包含 |
|---|---|
| `path.groups` | 逐日逐组的起始资产、毛收益、买卖额、费用、净收益、毛净值、成本后净值、持仓数、现金比例和缺失原因 |
| `path.rebalances` | 决策日、执行日、证券、分组、调仓前市值、目标权重、成交额，足以独立复核换手 |
| `path.relative` | 高组与低组各自相对基准的主动收益和相对净值、选股端、每日高减低毛价差 |
| `path.parameters` | 口径版本、调仓日、方向、成本和实际样本区间。对截断、未执行、现金日期做显式记录 |

绩效汇总复用 `quant-core`。由调用方显式给出年化频率、无风险利率口径及最低样本长度。统一展示累计收益、几何年化、波动、最大回撤、夏普、信息比率、交易额和费用。只有完整且长度足够的单期路径才能年化。研究调用方可另存以上表格，本库不渲染或写文件。

## 2.3 调仓日历与异常处理

在第 1 章轴、类型、有限性约定之上，还要检查以下条件。

| 参数 | 合同 |
|---|---|
| `asset_returns` | 与因子同轴的标的单期总收益，按结束日标记，下界 −1。第一行可以为空。持仓期间的缺失按下表处理 |
| `benchmark_returns` | 日期索引完全相同的实数 Series，允许缺失，非缺失值必须大于 −1。没有基准可以显式传同轴全 NaN，不能默认为零基准 |
| `decision_dates` | 非空、升序、唯一、无时区且为输入日历子集。执行偏移按完整交易日历的位置计算，不按决策日列表偏移 |
| `entry_shift, groups, min_members` | 分别为 ≥0、≥2、≥1 的整数。`min_members` 对每个组单独应用，与截面统计的配对门槛独立 |
| `direction` | `high` 选择 G 组，`low` 选择第 1 组。方向只决定展示的选股端，不改变组号、价差定义或交易过程 |
| `buy_cost_bps, sell_cost_bps` | 有限实数，0 ≤ bps < 10000。显式传零意味着零成本。禁止用 bool |

设输入末日为 D。执行日 e 落在 D 或其后时，缺少可持有的一期，**不执行**，避免为到期后的持仓扣费。在 `schedule` 记录最后一日为 `NO_HOLDING_PERIOD`，越界为 `OUT_OF_RANGE`。所有决策都保留在计划表，只有 e<D 的日期可以执行。首个有效执行日记为 e₀。结果保留从 e₀ 到 D 的每个交易日，包括全现金日。没有任何有效执行日时，返回完整计划及带固定字段的空明细，汇总仍有 G 行，原因 `NO_EXECUTION`。

| 情形 | 行为 |
|---|---|
| 决策日信号不足、全常数、空组、成员数低于门槛 | 在对应执行日清仓转现金，按实际卖出扣费。无人入组记 `NO_SELECTION`，有人但不足门槛记 `BELOW_MIN_MEMBERS`，不中断后续调仓 |
| 停牌或退市 | 估值和结算由上游明确。持有标的当日收益为 NaN 时，即使当日计划卖出也不得跳过 |
| 标的收益 −100% | 该证券收盘价值归零。上游应确保已退市标的不再入选。若调仓前总资产 V=0，则组当日净收益 −1，净值 0，不再交易 |
| 缺少持仓收益 | 对应组当日从损益开始置空，记录 `MISSING_HELD_RETURN` 和所有相关证券。其他组照常。该组之后为 `TERMINATED`，不得从后期重新接续 |
| 基准中间缺失 | 当日主动收益缺失，后续有基准时可以恢复逐日主动收益。累计基准和累计相对净值从断点开始保持缺失，整段信息比率和相对收益为空 |
| 市场冲击、涨跌停、整手、无法成交 | 参考模型不模拟这些限制，不得用未来可成交结果过滤信号日样本。需要此类结论时，把拟定权重交给外部回测 |

## 2.4 逐日结算

每组独立启动，初始股票市值向量 a 为零，现金为 1，毛净值为 1。仅保留局部变量。对 e₀ 到 D 的每一天依次执行下列步骤。

```text
A = cash + sum(a)                                     # 前一日收盘资产
检查 a > 0 的证券当日收益是否齐全
a_pre[held] = a[held] * (1 + r1[d, held])              # 其余为零
V = cash + sum(a_pre)
gross_return = V/A - 1
若 V 为零则按破产终止规则处理
若今天调仓：
    只读取该决策日的标签和组号
    w = 组内等权或零向量
    求 Z，B，S，fee
    a = Z*w
    cash = Z*(1-sum(w))
否则：
    Z = V，B = S = fee = 0，a = a_pre，cash 保持不变
net_return = Z/A - 1
gross_nav = gross_nav * (1+gross_return)
net_nav = Z
```

e₀ 日先以现金结算，毛收益为 0，净收益包含首笔费用。e₀ 的行情和基准不能给新持仓贡献收益。总收益路径使用再投资口径，调整市值后无需再乘价格。按成交后的权重等比例扣费，毛净值等于相同目标组别、相同调仓日下的零成本参考净值。

**求解与对账**。设 `f(Z)=Z+bB(Z)+cS(Z)−V`。在 w 非负且总和为 0 或 1 的约束下，斜率至少为 1−c，`f(0)≤0≤f(V)`。先检查端点，零费率或无成交直接取 V。其余情况可对 `Z/V` 在 [0,1] 二分，最多 80 步，要求绝对残差 ≤ `1e-12 × V`，超限抛 `ArithmeticError`。买卖额只计算证券交易，现金不再算一条交易。必须满足以下等式。

```text
fee = b*B + c*S
cash_after = cash_before + S − B − fee
sum(a_after) + cash_after = V − fee
gross_return − net_return = fee/A
fee_rate = fee/V                        # 交易前资产口径，与 fee/A 分开
```

正常不交易日的成交和费用为 0。V=0 时交易额为 0，以 V 作分母的比率缺失。禁止用 `abs(target_today−target_previous)` 替代真实交易额。

## 2.5 结果表的精确结构

`PortfolioParameters` 字段按顺序为 `decision_dates, entry_shift, groups, min_members, direction, buy_cost_bps, sell_cost_bps, first_execution, end_date, method_version`。日期列表存为 `tuple[pd.Timestamp, ...]`。`first_execution` 可为 None。`end_date` 为 D。`PortfolioResult` 包含 `parameters, schedule, groups, rebalances, relative, issues`。

| 表 | 唯一索引 | 列，按声明顺序 |
|---|---|---|
| `schedule` | `decision_date` | `execution_date, reason`。越界日为 NaT，可执行日原因空。只反映日历，个别组失败另列 |
| `groups` | `date, group` | `start_value, pre_trade_value, gross_return, buy_value, sell_value, buy_ratio, sell_ratio, traded_ratio, fee, fee_rate, net_return, gross_nav, net_nav, n_selected, n_held, cash_weight, reason` |
| `rebalances` | `date, group, symbol` | `decision_date, pre_value, target_weight, post_value, trade_value, fee` |
| `relative` | `date` | `benchmark_return, benchmark_nav, high_active, low_active, selected_active, selected_relative_nav, high_minus_low, reason` |
| `issues` | `date, group, symbol` | `reason`。记录缺失持仓收益的原始证券。无问题时为空表 |

`date` 为实际收盘日，调仓明细中的 `date` 是执行日。索引按日期、组号、标的字符串升序。日期列用 datetime64[ns]，组号用 int64，数量用可空 Int64，数值用 float64，原因列用 pandas string。被终止后的行除索引与原因外均缺失。空表也保持索引名和列类型。

- `start_value=A`，`pre_trade_value=V`。`buy_ratio=B/V`，`sell_ratio=S/V`，`traded_ratio=(B+S)/V`。`n_selected` 只在执行日记录门槛检查前人数，`n_held` 是收盘正市值证券数。`cash_weight=cash/Z`。
- `rebalances` 仅记录实际发生调仓计算的日子，保留交易前市值或目标权重非零的并集，包含继续持有和完全退出。`trade_value=post_value−pre_value`，买正卖负。每行按对应方向计费，分证券求和等于当日组费用。全现金且无旧持仓时可以没有明细。
- `groups.reason` 正常为空，其他取 `NO_SELECTION, BELOW_MIN_MEMBERS, MISSING_HELD_RETURN, INSOLVENT, TERMINATED`。V=0 当日仍保留可计算的损益与零净值，持仓数为零，现金比例缺失。缺失持仓收益当天保留 `start_value` 和故障定位。
- `relative` 首日基准收益记 0，基准净值为 1。`high_active, low_active` 采用各组净收益，`selected_active` 选其中一个。`selected_relative_nav` 为选股端净值与基准净值之比。`high_minus_low` 只用两端毛收益。按各自依赖置空，`reason` 优先记录 `PATH_INCOMPLETE`，其次 `BENCHMARK_GAP`。空组现金是有效路径。

## 2.6 绩效汇总的日数和分母

`summarize_portfolios` 返回以 `group` 为索引的一行一组表。`periods_per_year=P` 为正整数，`min_periods≥2`，`risk_free_annual` 为有限的算术年利率，单期无风险收益取年利率/P。结果列如下。

```text
n_periods, cash_periods, gross_total_return, total_return, cagr,
volatility, max_drawdown, sharpe, benchmark_total_return,
active_total_difference, relative_total_return, tracking_error,
information_ratio, traded_ratio_sum, fee_sum, cost_drag,
path_reason, annual_reason, sharpe_reason, relative_reason, ir_reason
```

**首日费用不增加一天持有期**。e₀ 到 D 有 n 个收盘间隔，完整路径共 n+1 行。累计收益、回撤、总费用和交易额包含建仓行。对波动、夏普、跟踪误差和信息比率，首个持有区间的净收益取 `net_nav[e₀+1]/1−1`，将首笔费用并入首期，之后用每日净收益。基准从 e₀+1 开始。以下 u 指该 n 期净收益，v 为基准，N 和 M 为末日组净值和基准净值。

| 字段 | 公式 |
|---|---|
| `n_periods, cash_periods` | 完整观测的持有区间数，其中期初全现金的区间数。现金期不剔除 |
| `gross_total_return, total_return, cagr` | 末日毛净值−1、N−1、N^(P/n)−1 |
| `volatility, sharpe` | std(u, ddof=1)×√P，mean(u−rf/P)÷std(u, ddof=1)×√P |
| `max_drawdown` | 在净值前补初始 1，取 min(NAV/历史最高值−1)，非正 |
| `benchmark_total_return, active_total_difference, relative_total_return` | M−1、N−M、N/M−1 |
| `tracking_error, information_ratio` | std(u−v, ddof=1)×√P，mean(u−v)÷std(u−v, ddof=1)×√P |
| `traded_ratio_sum, fee_sum, cost_drag` | 逐日双边交易比例之和、单位初始资产的累计费用金额、末日毛净值−N。费用金额与净值拖累会因复利不同 |

无执行或持仓路径断裂时保留计数，整段绩效为空，`path_reason` 取 `NO_EXECUTION` 或 `MISSING_HELD_RETURN`。破产组保留累计毛净收益和 −100% 回撤，`path_reason=INSOLVENT`，不补齐后续收益。以上路径问题优先传递到其他原因列。正常但 n 小于门槛时，仍给累计量，`annual_reason=TOO_FEW_PERIODS`，年化指标与两个比率为空。基准断点只使相对指标为空，`relative_reason=BENCHMARK_GAP`。夏普与信息比率的原因列分别先继承相应缺失原因，再检查样本长度，最后检查单期标准差低于 `1e-15`，标 `ZERO_VOLATILITY` 或 `ZERO_TRACKING_ERROR`。正常原因为空。不得用无穷大或 0 代替未定义的比率。

### 路径与收益标签的对账公式

零成本、完整收益、同成员、满足两套门槛且中间不调仓时，在 e=t+s 日收盘建仓，于 e+h 日结算。任意组 g 应满足

```text
gross_nav[g,e+h] / gross_nav[g,e] − 1 = by_group[t,g].mean_return
```

末日若再次调仓，仍使用扣费前的毛收益链。每日高减低不能直接连乘后与多日分组价差比较，应先分别计算两组区间收益再相减。此等式是两个入口共享语义的核心验收条件。
