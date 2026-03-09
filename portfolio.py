import pandas as pd
import numpy as np


def make_decile_weights(preds, top_q=0.90, bot_q=0.10):

    hi = preds.quantile(top_q)
    lo = preds.quantile(bot_q)

    long_idx = preds[preds >= hi].index
    short_idx = preds[preds <= lo].index

    w = pd.Series(0.0, index=preds.index)

    if len(long_idx) > 0:
        w.loc[long_idx] = 1.0 / len(long_idx)

    if len(short_idx) > 0:
        w.loc[short_idx] = -1.0 / len(short_idx)

    return w


def calc_turnover(w_now, w_prev):

    if w_prev is None or w_prev.empty:
        return np.nan

    idx = w_now.index.union(w_prev.index)

    w_now2 = w_now.reindex(idx).fillna(0.0)
    w_prev2 = w_prev.reindex(idx).fillna(0.0)

    return 0.5 * np.abs(w_now2 - w_prev2).sum()
