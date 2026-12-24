"""Select a hedge basket inside each expanding time split."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score, TimeSeriesSplit
from sklearn.metrics import r2_score


def createModel():
    return LinearRegression()


def select_by_inner_cv(X_df, y_series, candidate_groups, inner_splits):
    """Select using inner folds, then refit on the full outer training subset."""
    best_name, best_score = None, -np.inf
    for name, feats in candidate_groups.items():
        score = cross_val_score(createModel(), X_df[feats].to_numpy(),
                                y_series.to_numpy(), cv=inner_splits, scoring="r2").mean()
        if score > best_score:
            best_score, best_name = score, name
    fitted = createModel().fit(X_df[candidate_groups[best_name]].to_numpy(), y_series.to_numpy())
    return best_name, fitted


rng = np.random.default_rng(18)
X = pd.DataFrame(rng.normal(size=(500, 3)), columns=list("ABC"))
y = .7 * X.A - .3 * X.B + rng.normal(scale=.4, size=len(X))
groups = {"single": ["A"], "pair": ["A", "B"], "full": ["A", "B", "C"]}
for train, test in TimeSeriesSplit(n_splits=4).split(X):
    inner = list(TimeSeriesSplit(n_splits=4).split(X.iloc[train]))
    chosen, model = select_by_inner_cv(X.iloc[train], y.iloc[train], groups, inner)
    residual = y.iloc[test].to_numpy() - model.predict(X[groups[chosen]].iloc[test].to_numpy())
    print(chosen, "hedged standard deviation", round(residual.std(), 4))
