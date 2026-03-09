from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import HistGradientBoostingRegressor

from .config import RANDOM_STATE


def get_models():

    models = {

        "ridge": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=10.0, random_state=RANDOM_STATE))
        ]),

        "lasso": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Lasso(alpha=0.001, random_state=RANDOM_STATE, max_iter=10000))
        ]),

        "hist_gbm": HistGradientBoostingRegressor(
            max_iter=80,
            learning_rate=0.05,
            max_depth=4,
            min_samples_leaf=100,
            random_state=RANDOM_STATE
        )
    }

    return models
