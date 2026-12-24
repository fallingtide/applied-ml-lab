# ML_Fall_2026 · Applied machine learning

These experiments explore how feature selection, classification thresholds and execution assumptions affect model evaluation.

| Study | Research question | Included |
| --- | --- | --- |
| [AAPL return forecasting](return-forecast/) | What happens when a forecast trades at the next open? | RNN, GRU, causal CNN, time splits and historical results |
| [Ship detection](ship-detection/) | How well does a small CNN classify satellite images? | Linear and dense baselines, CNN experiments and architecture checks |
| [Bankruptcy prediction](bankruptcy/) | How should unequal error costs change the alert threshold? | Three classifiers, fold-specific preprocessing and threshold comparison |
| [Hedge selection](hedge-selection/demo.py) | Does adding a hedge improve results on later observations? | Nested regression with expanding time splits |

## Run the offline examples

Use Python 3.11 or 3.12. From the repository root, create a virtual environment and run any example independently.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python return-forecast/demo.py
python ship-detection/verify.py
python bankruptcy/demo.py
python hedge-selection/demo.py
```

The checks use generated inputs. Historical and image metrics come from the original experiments. Full training requires the original data. The public adaptations omit course prompts, datasets and model binaries. Prepared with AI assistance.

[ML_Fall_2026 · American put Q-learning](https://github.com/fallingtide/quant-finance-lab)
