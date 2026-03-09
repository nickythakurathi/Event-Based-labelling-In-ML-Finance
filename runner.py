import pandas as pd

from .config import *
from .models import get_models
from .backtest import run_backtest


def main():

    data = pd.read_csv(DATA_PATH)

    data["qdate"] = pd.to_datetime(data["qdate"])

    feature_cols = [c for c in data.columns if c not in ID_COLS + [TARGET_COL]]

    models = get_models()

    summary_rows = []

    for name, model in models.items():

        print("Running:", name)

        results = run_backtest(model, data, feature_cols)

        mean_return = results["net_return"].mean()
        vol = results["net_return"].std()

        sharpe = mean_return / vol if vol > 0 else None

        summary_rows.append({
            "model": name,
            "avg_rmse": results["rmse"].mean(),
            "avg_mae": results["mae"].mean(),
            "avg_r2": results["r2"].mean(),
            "avg_hit_ratio": results["hit_ratio"].mean(),
            "sharpe": sharpe
        })

    summary = pd.DataFrame(summary_rows)

    print(summary)


if __name__ == "__main__":
    main()
