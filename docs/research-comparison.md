# 因子研究中的版本比较、诊断与准入复核

| 研究问题 | 入口 | 怎样读结果 |
|---|---|---|
| 新因子放入原有评分后，有没有额外预测力？ | `comparison.compare_factor_versions` | 在预留窗口分别与父版本和基线配对比较 |
| 信号在哪些期限、市场状态下有效？ | `diagnostics.diagnose_candidate` | 在开发样本检查衰减、缺失、安慰剂和指定切片 |
| 多次挑选是否夸大结果？ | `diagnostics.diagnose_overfit` | 用完整的同期日收益矩阵检查选优偏差 |
| 候选通过了哪些原生准入检查？ | `research_admission.review_candidates` | 按原生批次准入规则复核，保留用途限制和拒绝原因 |

三个子模块沿用 FE 2.0.0 的冻结核心及根包 API。**务必安装含这些模块的 Git 提交**，仅按版本号安装可能得到缺少子模块的旧构建。使用 Python 3.11 及以上版本，先安装对应的 `quant-core==2.0.0`，再用已核对的完整提交号安装 FE。下面假设环境变量 `FE_REVISION` 已设为该提交号。

```bash
python -m pip install --force-reinstall --no-deps "factor-evaluation @ git+https://github.com/yuping322/factor-evaluation.git@${FE_REVISION:?set FE_REVISION}"
python -m pip check
python -c 'from factor_evaluation import comparison, diagnostics, research_admission'
```

上述安装方式假定环境中已有项目依赖。保存实际 FE、quant-core 和因子实现的提交号、数据快照、母池、评价窗口与试验总数。版本字符串无法替代这些记录。

## 输入边界

- 宽表的行是同一交易日历上递增、唯一、无时区的日级 `DatetimeIndex`，列是唯一非空证券代码。日期、证券及顺序须一致。停牌行保留，缺少成交价用 `NaN`，禁止回填未来价格。
- `eligible` 表示信号当日可选范围，`tradable` 表示各交易日实际可交易状态。掩码及切片都是无缺失的布尔宽表。行业、流动性、因子值需满足当时可见性。因子方向事先确定，分数越高越好。
- 由调用者完成预热、数据截止、价格复权和窗口隔离。先冻结假设、打分、对照和参数，再打开预留窗口。使用过的验证结果进入下一轮反馈后，同一段行情不再具备独立盲测资格。

## 示例一　在预留窗口比较三个分数

以下代码块可依次运行。虚构数据仅用于核对接口。前 180 日用于开发，末 62 日预留。调用者提供原始基线、加入父因子的分数以及替换为候选后的分数，示例权重不属于 FE 规则。

```python
import numpy as np
import pandas as pd
from factor_evaluation import comparison as cmp
from factor_evaluation.diagnostics import diagnose_candidate, diagnose_overfit
from factor_evaluation.research_admission import review_candidates

rng = np.random.default_rng(42)
days = pd.bdate_range("2023-01-02", periods=242)
names = [f"S{i:02d}" for i in range(50)]

def noise():
    return pd.DataFrame(rng.normal(size=(242, 50)), index=days, columns=names)

def compute(raw):
    return raw.rolling(5, min_periods=5).mean().rank(axis=1, pct=True)

raw = noise()
parent = noise().rank(axis=1, pct=True)
child = compute(raw)
anchor = noise().rank(axis=1, pct=True)
price = 100 * (1 + 0.01 * noise()).cumprod()
pool = pd.DataFrame(True, index=days, columns=names)
dev, test = days[:180], days[180:]

report = cmp.compare_factor_versions(
    parent_factor=parent.loc[test], candidate_factor=child.loc[test],
    baseline_score=anchor.loc[test],
    parent_score=(0.75 * anchor + 0.25 * parent).loc[test],
    candidate_score=(0.75 * anchor + 0.25 * child).loc[test],
    execution_price=price.loc[test], eligible=pool.loc[test],
    policy=cmp.ComparisonPolicy(horizon=10, entry_shift=1),
)
print(cmp.feedback(report))
```

`matured_labels` 按 `P[t+entry_shift+horizon] / P[t+entry_shift] - 1` 构造标签。上例若使用 VWAP，就是 T+1 至 T+11 收益，62 日最多保留 51 个决策日。缺任一端点时该证券的标签缺失。相邻收益区间重叠，51 个日期不能视为 51 个独立持有期。传给 `single`、`compare`、`assess` 的标签须已对齐并裁掉未成熟尾部，避免重复移位。

默认策略要求父、子各自覆盖至少 90% 的合格证券日，至少 80% 的日期有横截面差异，每日母池至少 10 名。单因子 IC、五个分组、高减低差及各配对都需要至少 40 个有效日。配对在双方共同有效的样本上测算。默认 Newey–West 滞后 9 日，分块自助法块长 10 日，重采样 500 次，种子 42。

- `PASS` 要求候选独立 Rank IC 为正，两个配对 ΔRank IC 均值与各自 95% 区间下界也都为正。
- `FAIL` 表示证据齐备时出现非正的候选 IC 或非正的配对增量。
- `INSUFFICIENT` 包括覆盖不足、统计量不可用、正增量的区间仍触及零等。结合 `failed`、`diagnostics` 和 `*_reason` 定位原因。

`signal_summary` 与 `screen_rankings` 可在开发阶段检查覆盖和重复排序。后者接收调用者提供的同轴排名库 `library` 和可选反事实排名 `counterfactual`。分组收益是毛标签收益。净收益、成交约束、容量和账户风险仍需单独验证。

## 示例二　诊断已知样本

```python
slice_a = pool.loc[dev].copy()
slice_a.iloc[:, 25:] = False
diagnosis = diagnose_candidate(
    child.loc[dev], price.loc[dev], pool.loc[dev],
    slices={"A": slice_a, "B": ~slice_a},
)
print(diagnosis["half_life"], diagnosis["slices"]["A"])

# 独立生成同期日收益，仅展示矩阵契约。实际研究中应提供各候选的逐日净收益。
daily = noise().loc[dev, names[:3]] * 0.01
risk = diagnose_overfit(daily, selected=names[0], total_trials=12)
print(risk["dsr"], risk["pbo"], risk["plateau"])
```

`diagnose_candidate` 默认使用 `entry_shift=1, horizon=10, min_dates=40, min_observations=10, groups=5`。5、10、20 日和指定持期分别裁尾。半衰期采用共同决策日上的 1 至 20 档延迟**单日**收益 IC。领先滞后分析中的位移按收益结束日计，T+1 入场后第一笔单日收益对应位移 2。零值和并列值比例取决于传入的信号，检查原始零值请传排名之前的数据。切片与母池取交集，切片内的多重检验按 BY 校正。标签质量、横截面移位安慰剂和异常提示都只供诊断。

`diagnose_overfit` 要求每列候选使用同一日历、母池及成本口径。禁止拼接不同轮次窗口或将缺口补零。DSR 对 `selected` 使用累计 `total_trials`，至少需要 10 日。PBO 只比较矩阵中的候选，至少两列、50 日，10 等分后的尾部余数见 `unused_tail_dates`。仅当各列确属同一规则的参数扰动时才设置 `parameter_variants=True`。不可用的统计项查 `reason`。

## 示例三　独立复核原生准入

```python
cutoff = dev[119]
industry = pd.DataFrame(
    np.tile(np.arange(len(names)) % 5, (len(dev), 1)), index=dev, columns=names
)
review = review_candidates(
    {"child": child.loc[dev]}, price.loc[dev],
    eligible=pool.loc[dev], execution_price=price.loc[dev], tradable=pool.loc[dev],
    industry=industry, liquidity=noise().loc[dev].abs(),
    existing_library={"parent": parent.loc[dev]},
    truncated_factors={"child": compute(raw.loc[:cutoff])},
    cutoff=cutoff, total_trials=12, profile="standard", primary_horizon=10, entry_shift=1,
)
print(review["results"]["child"]["route"], review["manifest"])
```

必须从截至 `cutoff` 的原始输入重新计算，截断日早于复核末日。仅截取成品前缀无法检验未来信息泄漏。候选与已有库名称不得重叠。总试验数包含失败和前期尝试，不能只填幸存者数量。

入口固定正方向和 `standard`，调用原生批量准入，执行 PIT、已有库相关性检查、行业中性化、流动性及两倍交易成本压力检查，再执行 BY 5% 校正和批内去重。查看每项的 `gates`、`failed`、`fdr_q`、`admitted` 和 `route`。仅过滤或仅入场的用途不得升级为主排序。原生准入有自己的成交与缺失处理规则，买卖共用一个交易掩码，不能替代逐笔策略回放。

**这些入口均不签发清单。** `manifest.issued` 固定为假。即使通过准入，仍需独立核实计算来源、评估版本和实际用途，再按正式清单流程处理。累计试验分母不能消除反复查看留出样本造成的偏差。

### 独立复算后的正式评估

独立审核方核实 frozen-panels/v1 输入目录、计算版本、截断重算、时点可见性与存量库后，单独固定 request.json 和 verified-inputs/v1 证明的文件摘要。运行 `python -m factor_evaluation.frozen DIR --pin REQUEST_SHA --proof PROOF --proof-pin PROOF_SHA --output NEW_DIR`。证明包含 schema、request_sha256 和三个为真的字段 known_at_verified、point_in_time_universe、library_verified。摘要通过受信渠道传递，不能由投稿人代为背书。需要 Parquet 引擎。

命令独立读取数值面板，不执行外部源码。采用 standard、BY 5%、累计尝试数、T+1 和 10 日主周期。保留半衰期估计，清单的 best_horizon 表示本次实际验证的持有期。所有判决写入 audit.json，只有原生准入通过才产生 admitted_factors_manifest.json。研究 review_candidates 仍不签发。
