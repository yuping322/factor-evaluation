import pandas as pd
import pytest

from factor_evaluation.comparison import matured_labels


def test_blocked_side_and_shift():
    prices = pd.DataFrame({"A": range(10, 17)}, index=pd.date_range("2024-01-01", periods=7))
    buy, sell = prices.gt(0), prices.gt(0)
    buy.iloc[1] = False
    sell.iloc[4] = False
    labels = matured_labels(prices, horizon=2, entry_shift=1, can_buy=buy, can_sell=sell)
    assert labels.A.isna().tolist() == [True, True, False, False]
    assert labels.A.iloc[3] == pytest.approx(16 / 14 - 1)
    with pytest.raises(ValueError):
        matured_labels(prices, horizon=2, entry_shift=1, can_sell=sell.iloc[1:])
