"""Compare alert counts on synthetic financial features."""
from sklearn.datasets import make_classification
from sklearn.metrics import confusion_matrix
import pandas as pd
from bankruptcy_modeling import build_final_pipeline

X, y = make_classification(n_samples=1200, n_features=12, weights=[.92, .08], random_state=7)
X = pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])])
X.iloc[::20, 2] = float("nan")
for family in ("logistic", "random_forest", "hist_gradient_boosting"):
    for threshold in (.5, 1 / 6):
        model = build_final_pipeline({"family": family}, threshold)
        model.fit(X.iloc[:900], y[:900])
        prediction = model.predict(X.iloc[900:])
        tn, fp, fn, tp = confusion_matrix(y[900:], prediction).ravel()
        print(f"{family:24} threshold={threshold:.3f}  FP={fp}  FN={fn}  cost={fp+5*fn}")
