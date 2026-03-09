import pandas as pd
import numpy as np

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from .portfolio import make_decile_weights, calc_turnover
from .utils import hit_ratio
from .config import *


def run_backtest(model, data, feature_cols):

    quarters = sorted(data["qdate"].unique())
    test_quarters = quarters[::TEST_EVERY_N_QUARTERS]

    results = []
    w_prev = None

    for q in test_quarters:

        train = data[data["qdate"] < q]
        test = data[data["qdate"] == q]

        if len(train) < MIN_TRAIN_ROWS or len(test) < MIN_TEST_ROWS:
            continue

        X_train = train[feature_cols]
        y_train = train[TARGET_COL]

        X_test = test[feature_cols]
        y_test = test[TARGET_COL]

        model.fit(X_train, y_train)

        yhat = model.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, yhat))
        mae = mean_absolute_error(y_test, yhat)
        r2 = r2_score(y_test, yhat)

        hit = hit_ratio(y_test, yhat)

        preds = pd.Series(yhat, index=test["permno"])

        w = make_decile_weights(preds)

        realized = pd.Series(y_test.values, index=test["permno"])

        gross_return = (w * realized).sum()

        turnover = calc_turnover(w, w_prev)
        w_prev = w

        cost = (COST_BPS / 10000.0) * (turnover if turnover == turnover else 0)

        net_return = gross_return - cost

        results.append({
            "qdate": q,
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
            "hit_ratio": hit,
            "net_return": net_return,
            "turnover": turnover
        })

    return pd.DataFrame(results)
