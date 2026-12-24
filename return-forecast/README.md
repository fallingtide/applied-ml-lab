# From a return forecast to a trade

The model observes 40 trading days and forecasts the following day's AAPL total return. An order based on today's close can first trade at the next open. This matters because a portfolio already holding shares earns the overnight move, while a new buyer misses it.

## Historical check · 2024

| Rule | Cumulative return | Maximum drawdown |
| --- | ---: | ---: |
| Locked policy at next open | -3.42% | -19.02% |
| Buy and hold from first open | 34.39% | -15.36% |
| Additional one-day delay | 15.73% | -12.60% |
| Constant exposure diagnostic | 20.92% | -9.69% |
| Locked policy at ten basis points | -6.60% | -20.00% |

The locked rule underperformed buy and hold. Average exposure was about 62%, and a constant allocation at that exposure also did better. Delaying the rule changed the result substantially. That sensitivity makes the historical outcome hard to generalize.

- [Training](train_pipeline.py) compares an RNN, a GRU and a causal CNN with 60-session gaps. The development sample covered 2005–2023. The selected GRU has 16 hidden units and shrinks deviations from the training mean by a multiplier of 0.75.
- [Execution](strategy_model.py) maps a deviation of ±3 basis points to a weight of 0% or 100%, interpolating between them. It charges 5 basis points per unit traded in the main run.
- [Recorded results](historical_results.json) include exposure, turnover and the higher-cost scenario. These are historical measurements from the original run.
- [Cross-asset audit](development_audit.py) checks the contribution of other instruments to the development results.

Run `python demo.py` in this directory to check past-only features, network outputs and fee accounting on synthetic prices. To repeat selection, supply the original 14 synchronized CSVs, including AAPL, SPY and XLK, under `Data/train/`. Columns are `Dt, Open, High, Low, Close, Volume, Factor, Div`. The original calendar and split dates are required.

```sh
python train_pipeline.py --train Data/train --output results/run01
```

Use a fresh output directory. The training run writes the checkpoint there. For local inference with `predict_next`, place the resulting `final_model.pt` beside `final_model.py`.
