import numpy as np


def annualize_sharpe(sharpe_per_period, periods_per_year=4):

    if sharpe_per_period is None or np.isnan(sharpe_per_period):
        return np.nan

    return sharpe_per_period * np.sqrt(periods_per_year)


def max_drawdown(equity_curve):

    running_max = equity_curve.cummax()
    dd = equity_curve / running_max - 1.0

    return dd.min()
