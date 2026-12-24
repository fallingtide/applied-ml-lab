"""Reusable, fold-safe preprocessing and candidate model construction."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted


class FinancialFeatures(TransformerMixin, BaseEstimator):
    """Drop identifiers, independently remove overlaps/add ratios, compress tails.

    Formulas and the compact-column list are fixed in advance. No medians,
    quantiles, correlations, or labels are learned by this transformer.
    """

    def __init__(self, mode="raw", signed_log=False):
        self.mode = mode
        self.signed_log = signed_log

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FinancialFeatures expects a raw pandas DataFrame.")
        if self.mode not in ("raw", "drop_only", "add_only", "engineered"):
            raise ValueError("mode must be 'raw', 'drop_only', 'add_only', or 'engineered'.")
        self.input_features_ = [c for c in X.columns if c not in ("Id", "Bankrupt")]
        if not self.input_features_:
            raise ValueError("No financial features were supplied.")
        nonnumeric = [c for c in self.input_features_ if not pd.api.types.is_numeric_dtype(X[c])]
        if nonnumeric:
            raise TypeError(f"Financial columns must be numeric: {nonnumeric}")
        self.output_features_ = self.transform(X).columns.to_numpy(dtype=object)
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = X.columns.to_numpy(dtype=object)
        return self

    def transform(self, X):
        check_is_fitted(self, "input_features_")
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FinancialFeatures expects a raw pandas DataFrame.")
        missing = sorted(set(self.input_features_) - set(X.columns))
        if missing:
            raise ValueError(f"Required financial columns are missing: {missing}")
        result = X.loc[:, self.input_features_].astype(float).copy()
        result = result.replace([np.inf, -np.inf], np.nan)
        if self.mode in ("drop_only", "engineered"):
            # These near-duplicate columns were identified during training EDA.
            # In engineered mode, ratio_16 is replaced by its reconstruction;
            # drop_only removes it without adding a replacement.
            result = result.drop(columns=[
                "num_23", "num_29", "num_30", "num_25", "num_33", "ratio_16",
            ])

        if self.mode in ("add_only", "engineered"):
            def divide(numerator, denominator):
                return X[numerator].div(X[denominator].replace(0, np.nan))

            ratios = {
                "recalc_sales_to_assets": divide("sales", "total_assets"),
                "net_profit_to_assets": divide("num_13", "total_assets"),
                "operating_profit_to_assets": divide("num_09", "total_assets"),
                "gross_profit_to_assets": divide("num_03", "total_assets"),
                "equity_to_assets": divide("num_14", "total_assets"),
                "working_capital_to_assets": divide("num_19", "total_assets"),
                "liabilities_to_assets": divide("total_liabilities", "total_assets"),
                "short_term_liabilities_to_assets": divide("short_term_liabilities", "total_assets"),
                "current_assets_to_short_term_liabilities": divide("num_06", "short_term_liabilities"),
                "quick_assets_to_short_term_liabilities": divide("num_32", "short_term_liabilities"),
                "recalc_short_term_liability_days": 365 * divide("short_term_liabilities", "sales"),
                "net_profit_margin": divide("num_13", "sales"),
            }
            for name, values in ratios.items():
                result[name] = values
            result = result.replace([np.inf, -np.inf], np.nan)
        if self.signed_log:
            result = np.sign(result) * np.log1p(result.abs())
        return result

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "output_features_")
        return self.output_features_.copy()


def build_candidate(spec):
    """Return a fresh unfitted pipeline from a plain, reproducible config."""
    family = spec["family"]
    steps = [("features", FinancialFeatures(
        mode=spec.get("features", "raw"),
        signed_log=spec.get("signed_log", False),
    ))]
    if family == "logistic":
        steps.extend([
            ("imputer", SimpleImputer(strategy="median", add_indicator=spec.get("indicators", True),
                                      keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(C=spec.get("C", 1.0), solver="liblinear",
                                               max_iter=2000, random_state=42)),
        ])
    elif family == "random_forest":
        steps.extend([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True,
                                      keep_empty_features=True)),
            ("classifier", RandomForestClassifier(
                n_estimators=250, min_samples_leaf=spec.get("min_samples_leaf", 2),
                max_features=0.7, max_depth=spec.get("max_depth", None),
                random_state=42, n_jobs=1,
            )),
        ])
    elif family == "hist_gradient_boosting":
        # Native missing-value handling: no imputer or scaler is required.
        steps.append(("classifier", HistGradientBoostingClassifier(
            learning_rate=spec.get("learning_rate", 0.05), max_iter=spec.get("max_iter", 200),
            max_leaf_nodes=spec.get("max_leaf_nodes", 15),
            min_samples_leaf=spec.get("min_samples_leaf", 20),
            l2_regularization=spec.get("l2_regularization", 1.0),
            early_stopping=False, random_state=42,
        )))
    else:
        raise ValueError(f"Unknown classifier family: {family}")
    return Pipeline(steps)


class CostSensitiveClassifier(ClassifierMixin, BaseEstimator):
    """Fit a fresh classifier and apply a fixed binary probability threshold."""

    def __init__(self, estimator, threshold=1 / 6):
        self.estimator = estimator
        self.threshold = threshold

    def fit(self, X, y):
        if not 0 <= self.threshold <= 1:
            raise ValueError("threshold must lie between zero and one.")
        if not np.array_equal(np.unique(y), [0, 1]):
            raise ValueError("Expected binary bankruptcy labels 0 and 1.")
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.classes_ = self.estimator_.classes_
        self.n_features_in_ = self.estimator_.n_features_in_
        if hasattr(self.estimator_, "feature_names_in_"):
            self.feature_names_in_ = self.estimator_.feature_names_in_
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        positive_column = int(np.flatnonzero(self.classes_ == 1)[0]) if hasattr(self, "classes_") else 1
        return (self.predict_proba(X)[:, positive_column] >= self.threshold).astype(int)


def build_final_pipeline(spec, threshold):
    """Build an unfitted raw-DataFrame pipeline with its decision rule included."""
    pipeline = build_candidate(spec)
    classifier = pipeline.named_steps["classifier"]
    pipeline.set_params(classifier=CostSensitiveClassifier(classifier, threshold=threshold))
    return pipeline
