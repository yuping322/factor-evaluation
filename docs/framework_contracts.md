# 框架级契约与防回归红线（v1.0）

本文档固化 `factor-evaluation` 全仓 16 个源码模块的统一工程契约，供后续新增模块与评审复用，防止同类缺陷反复出现。

## 一、统一校验底座（`src/factor_evaluation/_validate.py`）

所有公开入口必须复用 `_validate.py` 提供的共享校验器，禁止在业务模块中手写散落的 `not in (1, -1)`、`float(x)` 或裸 `np.asarray(..., dtype=np.float64)`：

| 校验器 | 适用对象 | 强制不变量 |
| :--- | :--- | :--- |
| `validate_wide_frame_axes` + `validate_numeric_frame` | `date × symbol` 宽表 | 非空、tz-naive、无 `NaT`、严格递增日频索引；唯一非空字符串列名；拒绝 `bool`/`complex`/非数值与 `±inf` |
| `validate_and_sort_time_series` | 任意时间序列 `Series` / `DataFrame` | 拒绝重复索引/重复列、tz-aware、`NaT`；自动校验实数 `dtype` 并按时间升序对齐 |
| `validate_sign` | 方向参数 `direction`（`+1` / `-1`） | 严格整数 `1` 或 `-1`，显式拒绝 Python `bool`（消除 `True in (1, -1)` 绕过） |
| `validate_real_numeric_dtype` | `Series` / `DataFrame` / 1D 数组 | 统一拒绝 `bool`、`complex` 与非数值 `dtype`，禁止静默将 `True/False` 转成 `1.0/0.0` |
| `validate_int` / `validate_float` | 标量数值参数 | 拒绝 `bool`/`np.bool_`、`NaN`、`±inf` 与越界值；1D 序列入参需显式校验 `ndim == 1` |

## 二、不可变容器契约

- 根包导出的所有 `@dataclass` 结果对象与配置对象必须同时声明 `@dataclass(frozen=True, slots=True)`。
- 配置类（如 `ScreeningConfig`）在 `__post_init__` 中完成构造期边界校验，避免非法配置延迟到运行期暴露。
- 所有公开函数严格保证输入不可变（不原地修改调用方传入的 `DataFrame`、`Series` 或 `dict`）。

## 三、核心统计、退化边界与因果红线

1. **CSCV PBO 平局无偏性（`governance.probability_of_backtest_overfitting`）**：采用精确 Bailey 中位秩 `(strictly_less + 0.5 * (tied + 1.0)) / (m + 1)` 与块充分统计量；完全相同的候选策略集必返回 `pbo = 1.0`、`median_logit = 0.0`、`passes_red_line = False`。
2. **安慰剂检验零伪造收益（`governance.placebo_test`）**：禁止对缺失收益 `fillna(0.0)` 伪造零收益基准；全 `NaN` 或无有效切片时抛出 `ValueError`；p 值采用 Phipson–Smyth 校准 `(1 + count) / (1 + n_trials)`。
3. **零方差恒定正信号保护（`admission.evaluate_factor_lifecycle`）**：当滚动窗口内 `std <= 1e-12` 且均值严格为正时，`_safe_roll_ir` 返回 `+inf` 而非 `0.0`，防止完美恒定正 IC 因子被误标为 `WATCHLIST` 或 `RETIRED`。
4. **严格因果滚动标准化（`attribution.factor_crowding_metrics`）**：拥挤度滚动 z-score 严格基于 `s.shift(1).rolling(...)` 计算历史均值与标准差，杜绝当日极值自稀释与未来泄露。
5. **非负权重与浮点占位符一致处理**：`attribution.pure_factor_returns` 显式拒绝负权重；`research.adjust_pvalues` 将所有 `np.floating` 类型的 `NaN`（含 `np.float32(nan)`）与 `None` 统一视为占位符，同时拒绝布尔值。

## 四、合入前 CI 与零重依赖门禁

每次改动合入 `main` 前必须全部通过以下门禁：

```bash
ruff check src tests docs/examples/acceptance.py
pytest -q -W error::FutureWarning -W error::RuntimeWarning
python docs/examples/acceptance.py --reference
python docs/examples/acceptance.py --package
```

运行依赖严格限定为 `numpy`、`pandas`、`quant-core>=1.0.1,<1.1`，禁止在 `src/factor_evaluation/` 中引入 `scipy`、`matplotlib`、`plotly` 或 `statsmodels`（精确 Student-t 与正态分布分位数由内部 `_math.py` 提供）。

## 五、五层架构与废弃迁移（v1.1 加固）

| 层级 | 模块 | 职责 |
| :--- | :--- | :--- |
| L0 底座 | `_math`, `_validate`, `_groups`, `_inference`, `_settlement`, `results` | 零 SciPy 数学、统一校验（含 `datetime64[ns]` 边界与 `eligible` 禁 `NaN`）、唯一分组/相关函数 |
| L1 数据体检 | `hygiene` | `signal_quality`, `diagnose_lead_lag`, `audit_pit_truncation`, `audit_return_panel`, `detect_zero_inflation`, `diagnose_scale_exposure` |
| L2 统计与组合 | `statistics`, `slices`, `portfolios`, `performance` | `evaluate`, `long_short_attribution`, 切片比较（Student-t Welch）, 可选真实约束组合、基准归因与反鬼影绩效 `summarize_portfolios_extended` |
| L3 研究诊断 | `research`, `orthogonality`, `attribution` | 多期限半衰期（支持 `NON_FINITE_IC` 与 `allow_delayed_onset`）、中性化审计、`purged_oos_split`、正交去重、尾部崩盘相关、纯因子归因与拥挤度 |
| L4/L5 反过拟合与准入 | `overfit`, `governance` (compat facade), `screening`, `admission` | DSR/PBO/Bootstrap/Placebo/零 RNG 移位安慰剂/FDR、发现集锁定初筛、6 门硬准入与因果结算生命周期 |

- **已彻底迁出至 `alpha-governor`**：治理配权函数 `shrunk_ir_weights` 与 `cluster_capped_weights` 已从 `factor-evaluation` 物理移除，唯一正式实现位于 `alpha_governor.governance.weights`；`factor-evaluation` 专注离线评估、反过拟合审计与 `factor_manifest` 签发。

