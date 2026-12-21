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

运行时依赖严格限定为 `numpy`、`pandas`、`quant-core`，禁止在 `src/factor_evaluation/` 中引入 `scipy`、`matplotlib`、`plotly` 或 `statsmodels`。
