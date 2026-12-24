"""Causal stock-return features, small sequence networks, and offline inference.

Feature rows describe observed days. A window ending on day d predicts the
simple total return on d+1. Features never read Adj Close or absolute dates.
"""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


WINDOW = 40
FEATURE_NAMES_CORE = [
    "return_pct", "overnight_pct", "intraday_pct", "range_pct",
    "close_location", "log_relative_dollar_volume", "vol20_pct",
    "momentum5_pct", "momentum20_pct", "observed",
]
FEATURE_NAMES_MARKET = [
    "spy_return_pct", "xlk_return_pct", "relative_to_spy_pct",
    "xlk_minus_spy_pct",
]
FEATURE_NAMES_AVAILABILITY = [
    "ohlc_available", "volume_available", "history20_available", "market_available",
]
FEATURE_DIVISORS = {
    "return_pct": 2., "overnight_pct": 2., "intraday_pct": 2., "range_pct": 4.,
    "vol20_pct": 2., "momentum5_pct": 5., "momentum20_pct": 10.,
    "spy_return_pct": 2., "xlk_return_pct": 2., "relative_to_spy_pct": 2.,
    "xlk_minus_spy_pct": 2.,
}


def _frame(df):
    """Return numeric course columns on a sorted, unique daily date index."""
    cols = ["Close", "Open", "High", "Low", "Volume", "Factor", "Div"]
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=cols, index=pd.DatetimeIndex([], name="Dt"), dtype=float)
    d = df.copy()
    if "Dt" in d:
        d.index = pd.DatetimeIndex(pd.to_datetime(d["Dt"]), name="Dt")
    else:
        d.index = pd.DatetimeIndex(pd.to_datetime(d.index), name="Dt")
    d = d.loc[~d.index.duplicated(keep="last")].sort_index()
    for c in cols:
        d[c] = pd.to_numeric(d[c], errors="coerce") if c in d else np.nan
    d["Factor"] = d["Factor"].fillna(1.0)
    d["Div"] = d["Div"].fillna(0.0)
    return d[cols]


def returns_series(df):
    """The assignment's exact simple total return, without clipping/filling."""
    d = _frame(df)
    prev = d["Close"].shift(1).where(lambda x: x > 0)
    return ((d["Close"] * d["Factor"] + d["Div"]) / prev - 1).rename("return")


def feature_frame(history, target="AAPL", market=True, scaled=False, availability=False):
    """Observed-day features; all rolling windows end at the feature row.

    No fitted scaler, interpolation, backward fill, raw date, or adjusted price
    is used. Missing numeric features become zero and observed marks whether
    the target has a valid raw close. Feature clipping is fixed before training;
    the prediction target returned by returns_series is never clipped.
    """
    d = _frame(history.get(target))
    r = returns_series(d)
    prev = d["Close"].shift(1).where(lambda x: x > 0)
    op = d["Open"].where(lambda x: x > 0)
    span = (d["High"] - d["Low"]).where(lambda x: x > 0)
    dv = (d["Close"] * d["Volume"]).where(lambda x: x > 0)
    relative_dv = dv / dv.rolling(20, min_periods=5).mean()
    log_r = np.log1p(r.where(r > -1))
    out = pd.DataFrame(index=d.index)
    out["return_pct"] = (100 * r).clip(-50, 50)
    out["overnight_pct"] = (100 * ((op * d["Factor"] + d["Div"]) / prev - 1)).clip(-50, 50)
    out["intraday_pct"] = (100 * (d["Close"] / op - 1)).clip(-50, 50)
    out["range_pct"] = (100 * (d["High"] - d["Low"]) / op).clip(0, 100)
    out["close_location"] = ((2 * d["Close"] - d["High"] - d["Low"]) / span).clip(-1, 1)
    out["log_relative_dollar_volume"] = np.log(relative_dv).clip(-5, 5)
    out["vol20_pct"] = (100 * r.rolling(20, min_periods=5).std(ddof=0)).clip(0, 50)
    out["momentum5_pct"] = (100 * np.expm1(log_r.rolling(5, min_periods=5).sum())).clip(-100, 100)
    out["momentum20_pct"] = (100 * np.expm1(log_r.rolling(20, min_periods=20).sum())).clip(-100, 100)
    out["observed"] = (d["Close"].notna() & (d["Close"] > 0)).astype(float)
    if market:
        spy = returns_series(history.get("SPY")).reindex(d.index)
        xlk = returns_series(history.get("XLK")).reindex(d.index)
        out["spy_return_pct"] = (100 * spy).clip(-50, 50)
        out["xlk_return_pct"] = (100 * xlk).clip(-50, 50)
        out["relative_to_spy_pct"] = (100 * (r - spy)).clip(-50, 50)
        out["xlk_minus_spy_pct"] = (100 * (xlk - spy)).clip(-50, 50)
    if availability:
        out["ohlc_available"] = (d[["Open", "High", "Low", "Close"]].notna().all(axis=1)
                                  & (d["Open"] > 0)).astype(float)
        out["volume_available"] = (d["Volume"].notna() & (d["Volume"] > 0)).astype(float)
        out["history20_available"] = (r.rolling(20, min_periods=1).count() == 20).astype(float)
        if market:
            out["market_available"] = (spy.notna() & xlk.notna()).astype(float)
        else:
            out["market_available"] = 0.0
    if scaled:
        for name, divisor in FEATURE_DIVISORS.items():
            if name in out:
                out[name] = out[name] / divisor
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)


def make_example(history, target="AAPL", market=True, window=WINDOW, scaled=False, availability=False):
    """One (time, feature) float32 example, ending on the last observed day."""
    values = feature_frame(history, target=target, market=market, scaled=scaled,
                           availability=availability).to_numpy(dtype=np.float32)
    result = np.zeros((int(window), values.shape[1]), dtype=np.float32)
    n = min(len(values), int(window))
    if n:
        result[-n:] = values[-n:]
    return result


class SequenceNet(nn.Module):
    """One-layer RNN/GRU or full-window strictly causal dilated convolution.

    Input: (batch, time, feature). Output: (batch, 1) return in percentage
    points, or (batch, 2) with auxiliary log second moment in percent-squared.
    """

    def __init__(self, n_features, kind="gru", hidden=16, multitask=False):
        super().__init__()
        self.kind = kind
        if kind == "rnn":
            self.encoder = nn.RNN(n_features, hidden, batch_first=True, nonlinearity="tanh")
        elif kind == "gru":
            self.encoder = nn.GRU(n_features, hidden, batch_first=True)
        elif kind == "cnn":
            self.dilations = (1, 2, 4, 8, 16)
            self.convs = nn.ModuleList([
                nn.Conv1d(n_features if i == 0 else hidden, hidden, kernel_size=3, dilation=d)
                for i, d in enumerate(self.dilations)
            ])
        else:
            raise ValueError("kind must be rnn, gru, or cnn")
        self.head = nn.Linear(hidden, 2 if multitask else 1)

    def forward(self, x):
        if self.kind == "cnn":
            z = x.transpose(1, 2)
            for conv, dilation in zip(self.convs, self.dilations):
                z = torch.relu(conv(F.pad(z, (2 * dilation, 0))))
            last = z[:, :, -1]
        else:
            z, _ = self.encoder(x)
            last = z[:, -1, :]
        return self.head(last)


_MODEL_BUNDLE = None
_MODEL_DIGEST = None


def _load_bundle():
    global _MODEL_BUNDLE, _MODEL_DIGEST
    path = Path(__file__).resolve().with_name("final_model.pt")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if _MODEL_BUNDLE is None or _MODEL_DIGEST != digest:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        torch.set_num_threads(1)
        models = []
        for state in ckpt["states"]:
            model = SequenceNet(**ckpt["config"])
            model.load_state_dict(state)
            model.eval()
            models.append(model)
        if not models:
            raise ValueError("final_model.pt contains no state dictionaries")
        _MODEL_BUNDLE = (ckpt, models)
        _MODEL_DIGEST = digest
    return _MODEL_BUNDLE


def predict_next(history):
    """Offline AAPL next-day simple return using only supplied past history."""
    ckpt, _ = _load_bundle()
    x = make_example(history, market=False, scaled=True, availability=True)
    tensor = torch.from_numpy(x).unsqueeze(0)
    return float(predict_windows(tensor)[0])


def predict_windows(tensor):
    """Evaluate the same frozen ensemble on preconstructed causal windows."""
    ckpt, models = _load_bundle()
    with torch.no_grad():
        residual = np.mean([model(tensor)[:, 0].numpy().astype(float) for model in models], axis=0)
    prediction = float(ckpt["training_mean"]) + float(ckpt["shrink"]) * residual / 100.0
    if not np.isfinite(prediction).all():
        raise ValueError("non-finite prediction")
    return prediction
