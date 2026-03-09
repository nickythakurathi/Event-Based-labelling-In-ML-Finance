import numpy as np


def hit_ratio(y_true, y_pred):

    actual_sign = np.where(y_true >= 0, 1, -1)
    pred_sign = np.where(y_pred >= 0, 1, -1)

    return (actual_sign == pred_sign).mean()
