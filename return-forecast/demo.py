"""Check feature timing, model shapes and opening transaction costs offline."""
import numpy as np
import pandas as pd
import torch
from final_model import make_example, SequenceNet, feature_frame
from strategy_model import simulate_open, target_weights

rng = np.random.default_rng(10)
close = 100 * np.exp(rng.normal(0, 0.01, 90).cumsum())
bars = pd.DataFrame(dict(Dt=pd.bdate_range("2020-01-01", periods=len(close)),
                         Open=close, High=close*1.01, Low=close*.99, Close=close,
                         Volume=1e6, Factor=1., Div=0.))
history = {k: bars for k in ("AAPL", "SPY", "XLK")}
options = dict(market=False, scaled=True, availability=True)
np.testing.assert_allclose(feature_frame(history, **options).iloc[:-1],
                           feature_frame({k: v.iloc[:-1] for k, v in history.items()}, **options))
x = torch.from_numpy(make_example(history, **options)).unsqueeze(0)
assert x.shape == (1, 40, 14)
for kind in ("gru", "rnn", "cnn"):
    assert SequenceNet(14, kind=kind)(x).shape == (1, 1)
book = np.array([[100., 100., 100., 1., 0.]] * 4)
weights = target_weights(np.array([.001, -.001, .001, -.001]), "tilt_3bp")
np.testing.assert_allclose(simulate_open(book, weights, cost=0).equity, 1)
assert simulate_open(book, weights).equity.iloc[-1] < 1
print("Passed feature timing, sequence shapes and fee checks.")
