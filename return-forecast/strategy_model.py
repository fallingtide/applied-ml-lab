"""Next-open execution for positions derived from the return forecast."""
import json
from pathlib import Path

import numpy as np
import pandas as pd



from final_model import _frame


BASE = Path(__file__).resolve().parent
OPEN_COST = .0005
POLICIES = ("long_flat_0bp", "long_flat_1bp", "hysteresis_1bp", "tilt_1bp", "tilt_3bp")


def target_weights(excess_forecast, policy):
    """The signal is the return forecast minus its training-period mean."""
    bps = 10000 * np.asarray(excess_forecast, dtype=float)
    if policy == "hold":
        return np.ones_like(bps)
    if policy == "long_flat_0bp":
        return (bps > 0).astype(float)
    if policy == "long_flat_1bp":
        return (bps > 1).astype(float)
    if policy in ("tilt_1bp", "tilt_3bp"):
        scale = 1 if policy == "tilt_1bp" else 3
        return np.clip(.5 + .5 * bps / scale, 0., 1.)
    if policy != "hysteresis_1bp":
        raise ValueError("Unknown trading policy: " + str(policy))
    weights = np.empty_like(bps)
    weight = 0.
    for i, signal in enumerate(bps):
        if signal > 1:
            weight = 1.
        elif signal < -1:
            weight = 0.
        weights[i] = weight
    return weights


def opening_book(prices, targets):
    """Prices and ex-dividend cash flows indexed by target day."""
    frame = _frame(prices)
    return frame.assign(previous_close=frame.Close.shift(1)).reindex(targets)[
        ['previous_close','Open','Close','Factor','Div']].to_numpy(float)


def simulate_open(book, targets, cost=OPEN_COST):
    """Mark existing shares overnight, rebalance at open, then mark at close.

    Fractions are measured on post-fee equity. The fee is a fraction of actual
    opening turnover. Dividend cash belongs to the previous holder. A missing
    opening quote defers trades and leaves existing shares in the account.
    """
    target = np.asarray(targets, dtype=float)
    if book.shape != (len(target), 5) or not np.isfinite(target).all() or ((target < 0) | (target > 1)).any():
        raise ValueError("Expected a valid opening book and long-only target weights")
    rows = []
    previous_weight = 0.
    equity = 1.
    for values, desired in zip(book, target):
        prior, op, close, factor, div = values
        if not np.isfinite([prior,close,factor,div]).all() or min(prior,close,factor) <= 0:
            raise ValueError("Cannot mark the account without valid adjusted close data")
        cash = 1. - previous_weight + previous_weight * div / prior
        opening_valid = bool(np.isfinite(op) and op > 0)
        if not opening_valid:
            stock = previous_weight * close * factor / prior
            growth, turnover, fee = cash + stock, 0., 0.
            weight_open = previous_weight
            next_weight = stock / growth
        else:
            stock_open = previous_weight * op * factor / prior
            opening_equity = cash + stock_open
            weight_before = stock_open / opening_equity
            delta = desired - weight_before
            # Solve target stock value against post-fee equity on either side.
            traded = abs(delta) / (1. + np.sign(delta)*cost*desired)
            turnover = opening_equity * traded
            fee = cost * turnover
            after_fee = opening_equity - fee
            stock = after_fee * desired * close / op
            growth = after_fee * (1. - desired) + stock
            weight_open = desired
            next_weight = stock / growth
        if not np.isfinite(growth) or growth <= 0:
            raise ValueError("Opening simulation encountered non-positive account equity")
        equity *= growth
        rows.append((growth-1., weight_open, turnover, fee, equity, opening_valid))
        previous_weight = next_weight
    return pd.DataFrame(rows, columns=['net','open_weight','turnover','cost','equity','opening_valid'])


def block_ci(values, draws=3000, block=20, seed=11):
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("A bootstrap needs finite data")
    block = min(block,len(values))
    rng = np.random.default_rng(seed)
    offsets = rng.integers(0, len(values)-block+1, size=(draws, (len(values)+block-1)//block))
    indices = (offsets[:,:,None]+np.arange(block)).reshape(draws,-1)[:,:len(values)]
    return [float(v) for v in np.quantile(values[indices].mean(1), [.025,.975])]
