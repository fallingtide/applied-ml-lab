"""Ship classification experiments with cached training runs."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
from torch import nn

class EarlyStopper:
    def __init__(self, patience, min_delta):
        self.patience, self.min_delta = patience, min_delta
        self.best, self.best_state = float("inf"), None
        self.epoch = self.best_epoch = 0

    def step(self, loss, state):
        self.epoch += 1
        if self.best - loss > self.min_delta:
            self.best, self.best_state = loss, state
            self.best_epoch = self.epoch
        return self.epoch - self.best_epoch >= self.patience



RECIPE = dict(batch_size=64, learning_rate=0.001, max_epochs=40,
              min_delta=0.001, patience=5)
ANCHOR = dict(blocks=[[3], [3]], filters=16)
SEEDS = [0, 1, 2]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device():
    requested = os.environ.get("CNN_DEVICE")
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def count_cnn_params(blocks, filters, in_channels=3, size=80, head="flatten"):
    total, channels = 0, in_channels
    for block in blocks:
        for k in block:
            total += (k * k * channels + 1) * filters
            channels = filters
        size //= 2
    return int(total + (size * size * channels if head == "flatten" else channels) + 1)


def parameter_parts(blocks, filters, in_channels=3, size=80, head="flatten"):
    total = count_cnn_params(blocks, filters, in_channels, size, head)
    output = (size // 2 ** len(blocks)) ** 2 * filters + 1 if head == "flatten" else filters + 1
    return dict(conv=total - output, output=output, total=total)


def receptive_field(layer_specs):
    rf, jump = 1, 1
    for k, stride in layer_specs:
        rf += (k - 1) * jump
        jump *= stride
    return rf


def block_specs(blocks):
    return [spec for block in blocks for spec in ([(k, 1) for k in block] + [(2, 2)])]


def build_cnn(blocks, filters, in_channels=3, size=80, head="flatten"):
    layers, channels = [], in_channels
    for block in blocks:
        for k in block:
            layers.extend([nn.Conv2d(channels, filters, k, padding="same"), nn.ReLU()])
            channels = filters
        layers.append(nn.MaxPool2d(2))
        size //= 2
    if head == "gap":
        layers.extend([nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(channels, 1)])
    else:
        layers.extend([nn.Flatten(), nn.Linear(size * size * channels, 1)])
    layers.append(nn.Sigmoid())
    return nn.Sequential(*layers)


def build_dense(in_channels=3, widths=(16, 16, 16)):
    layers, n_in = [nn.Flatten()], 80 * 80 * in_channels
    for width in widths:
        layers.extend([nn.Linear(n_in, width), nn.ReLU()])
        n_in = width
    layers.extend([nn.Linear(n_in, 1), nn.Sigmoid()])
    return nn.Sequential(*layers)


def translate_tensor(x, dy, dx):
    """Shift without wraparound; zero means the training mean after scaling."""
    out = torch.zeros_like(x)
    height, width = x.shape[-2:]
    sy0, sy1 = max(-dy, 0), height - max(dy, 0)
    sx0, sx1 = max(-dx, 0), width - max(dx, 0)
    out[:, :, max(dy, 0):height - max(-dy, 0),
        max(dx, 0):width - max(-dx, 0)] = x[:, :, sy0:sy1, sx0:sx1]
    return out


class ExperimentSuite:
    def __init__(self, X_train, y_train, X_val, y_val, root="."):
        self.root = Path(root)
        self.cache = self.root / "experiment_cache"
        self.cache.mkdir(exist_ok=True, parents=True)
        self.device = choose_device()
        # Deterministic implementations are requested, rather than silently
        # accepting nondeterministic kernels. No promise is made across devices.
        torch.use_deterministic_algorithms(True)
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = False
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        self.raw = (np.asarray(X_train), np.asarray(X_val))
        self.y_np = (np.asarray(y_train), np.asarray(y_val))
        self.y = tuple(torch.tensor(y, dtype=torch.float32, device=self.device).reshape(-1, 1)
                       for y in self.y_np)
        self.permutation = np.random.default_rng(2026).permutation(80 * 80)
        self.arrays, self.tensors, self.scalers = {}, {}, {}
        self.versions = dict(python=platform.python_version(), torch=torch.__version__,
                             numpy=np.__version__, pandas=pd.__version__,
                             sklearn=sklearn.__version__, device=str(self.device),
                             platform=platform.platform(), threads=torch.get_num_threads())
        digest = hashlib.sha256()
        digest.update(Path(__file__).read_bytes())
        for x in (*self.raw, *self.y_np):
            digest.update(np.ascontiguousarray(x).tobytes())
        digest.update(json.dumps(self.versions, sort_keys=True).encode())
        self.signature = digest.hexdigest()

    def inputs(self, kind="rgb"):
        if kind in self.tensors:
            return self.tensors[kind]
        if kind == "permuted":
            self.inputs("rgb")
            arrays = tuple(x.reshape(len(x), -1, 3)[:, self.permutation].reshape(x.shape)
                           for x in self.arrays["rgb"])
            self.scalers[kind] = self.scalers["rgb"]
        else:
            raw = self.raw
            if kind == "gray":
                # Same luminance coefficients as the previous assignment.
                raw = tuple(np.sum(x.astype(np.float32) * np.array([.299, .587, .114], dtype=np.float32),
                                   axis=3, keepdims=True) for x in raw)
            elif kind != "rgb":
                raise ValueError(kind)
            mean = raw[0].mean(axis=(0, 1, 2), keepdims=True, dtype=np.float64)
            std = raw[0].std(axis=(0, 1, 2), keepdims=True, dtype=np.float64)
            assert np.all(std > 0)
            arrays = tuple(((x - mean) / std).astype(np.float32) for x in raw)
            self.scalers[kind] = (mean, std)
        self.arrays[kind] = arrays
        tensors = tuple(torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2))).to(self.device)
                        for x in arrays)
        self.tensors[kind] = tensors
        return tensors

    def release_inputs(self, kind):
        # Keep RGB resident; optional alternatives are released between runs.
        if kind != "rgb":
            self.tensors.pop(kind, None)
            self.arrays.pop(kind, None)
            if self.device.type == "mps":
                torch.mps.empty_cache()

    def config(self, blocks, filters, seed=0, kind="rgb", head="flatten",
               family="cnn", augment=False, early_stop=True, max_epochs=40):
        return dict(blocks=[list(b) for b in blocks], filters=int(filters), seed=int(seed),
                    kind=kind, head=head, family=family, augment=bool(augment),
                    early_stop=bool(early_stop), max_epochs=int(max_epochs))

    def model(self, config):
        seed_everything(config["seed"])
        channels = 1 if config["kind"] == "gray" else 3
        if config["family"] == "dense":
            model = build_dense(channels)
            expected = (80 * 80 * channels + 1) * 16 + 2 * (16 + 1) * 16 + 17
        else:
            model = build_cnn(config["blocks"], config["filters"], channels, head=config["head"])
            expected = count_cnn_params(config["blocks"], config["filters"], channels, head=config["head"])
        assert sum(p.numel() for p in model.parameters()) == expected
        return model.to(self.device)

    def cache_key(self, config):
        return hashlib.sha256((self.signature + json.dumps(config, sort_keys=True)).encode()).hexdigest()[:24]

    def probabilities(self, model, x):
        model.eval()
        with torch.no_grad():
            return torch.cat([model(x[start:start + 64]).reshape(-1)
                              for start in range(0, len(x), 64)]).cpu().numpy()

    def validation_loss(self, model, x):
        model.eval()
        with torch.no_grad():
            losses = [nn.functional.binary_cross_entropy(model(x[i:i + 64]), self.y[1][i:i + 64],
                                                         reduction="sum")
                      for i in range(0, len(x), 64)]
            return float(torch.stack(losses).sum().item() / len(x))

    def run(self, blocks, filters, seed=0, kind="rgb", head="flatten", family="cnn",
            augment=False, early_stop=True, max_epochs=40, use_cache=True, verbose=True):
        config = self.config(blocks, filters, seed, kind, head, family, augment, early_stop, max_epochs)
        key = self.cache_key(config)
        path = self.cache / (key + ".pt")
        if use_cache and path.is_file():
            payload = torch.load(path, map_location="cpu", weights_only=True)
            assert payload["signature"] == self.signature and payload["config"] == config
            model = self.model(config)
            model.load_state_dict(payload["state"])
            info = payload["info"]
            info["model"], info["cache_hit"] = model, True
            return info
        model = self.model(config)
        x_train, x_val = self.inputs(kind)
        initial_state = {name: p.detach().cpu().clone() for name, p in model.state_dict().items()}
        optimizer = torch.optim.Adam(model.parameters(), lr=RECIPE["learning_rate"])
        stopper = EarlyStopper(RECIPE["patience"], RECIPE["min_delta"])
        batch_rng = torch.Generator().manual_seed(seed)
        augmentation_rng = np.random.default_rng(seed + 10_000)
        history = []
        synchronize(self.device)
        start = time.perf_counter()
        for epoch in range(max_epochs):
            model.train()
            order = torch.randperm(len(x_train), generator=batch_rng).to(self.device)
            loss_sum = torch.zeros((), device=self.device)
            for begin in range(0, len(order), RECIPE["batch_size"]):
                indices = order[begin:begin + RECIPE["batch_size"]]
                xb, yb = x_train[indices], self.y[0][indices]
                if augment:
                    dy, dx = augmentation_rng.choice([-4, 0, 4], size=2).tolist()
                    xb = translate_tensor(xb, dy, dx)
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.binary_cross_entropy(model(xb), yb)
                if not bool(torch.isfinite(loss).item()):
                    raise FloatingPointError(f"Nonfinite loss: {config}")
                loss.backward()
                optimizer.step()
                loss_sum += loss.detach() * len(indices)
            val_loss = self.validation_loss(model, x_val)
            history.append(dict(epoch=epoch + 1, train_loss=float(loss_sum.item() / len(x_train)),
                                val_loss=val_loss))
            state = copy.deepcopy(model.state_dict()) if val_loss < stopper.best - stopper.min_delta else None
            should_stop = stopper.step(val_loss, state)
            if early_stop and should_stop:
                break
        if early_stop:
            model.load_state_dict(stopper.best_state)
        synchronize(self.device)
        seconds = time.perf_counter() - start
        train_p, val_p = self.probabilities(model, x_train), self.probabilities(model, x_val)
        info = dict(num_params=int(sum(p.numel() for p in model.parameters())),
                    train_acc=float(np.mean((train_p > .5) == self.y_np[0])),
                    val_acc=float(np.mean((val_p > .5) == self.y_np[1])),
                    epochs_run=len(history), best_epoch=stopper.best_epoch, secs=seconds,
                    best_val_loss=float(stopper.best), history=history,
                    train_probabilities=train_p.tolist(), val_probabilities=val_p.tolist(),
                    config=config, cache_key=key, cache_hit=False)
        payload = dict(signature=self.signature, config=config, info=info,
                       state={name: p.detach().cpu().clone() for name, p in model.state_dict().items()},
                       initial_state=initial_state)
        temporary = path.with_suffix(".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)
        (self.cache / (key + ".json")).write_text(json.dumps(info, indent=2))
        if verbose:
            print(f"{config}: params={info['num_params']:,}; train={info['train_acc']:.4f}; "
                  f"val={info['val_acc']:.4f}; epochs={len(history)}; {seconds:.1f}s", flush=True)
        info["model"] = model
        return info

    def initial_weights(self, info):
        payload = torch.load(self.cache / (info["cache_key"] + ".pt"), map_location="cpu", weights_only=True)
        return payload["initial_state"]

    def save_grid(self, results, path="cnn_results.csv"):
        results.to_csv(self.root / path, index=False)
        (self.root / (path + ".meta.json")).write_text(json.dumps(dict(signature=self.signature,
                                                                       recipe=RECIPE, versions=self.versions), indent=2))

    def load_grid(self, path="cnn_results.csv"):
        csv, meta = self.root / path, self.root / (path + ".meta.json")
        if not csv.exists():
            return []
        if not meta.exists() or json.loads(meta.read_text())["signature"] != self.signature:
            raise ValueError(f"Stale results: move or remove {csv.name} and its metadata before rerunning.")
        return pd.read_csv(csv).to_dict("records")


def load_images():
    from sklearn.model_selection import train_test_split
    from sklearn.utils import shuffle
    source = json.loads(Path("shipsnet.json").read_text())
    data = np.asarray(source["data"], dtype=np.uint8).reshape(-1, 3, 80, 80).transpose(0, 2, 3, 1)
    labels = np.asarray(source["labels"], dtype=np.int64)
    data, labels = shuffle(data, labels, random_state=42)
    train_val, test = train_test_split(np.arange(len(data)), test_size=.1, random_state=42)
    train, val = train_test_split(train_val, test_size=1 / 9, random_state=42)
    assert tuple(len(i) for i in (train, val, test)) == (3200, 400, 400)
    assert tuple(int(labels[i].sum()) for i in (train, val, test)) == (812, 101, 87)
    return data, labels, train, val, test


def planned_experiments(suite):
    """Predeclared runs; never uses test images, labels, or test scores."""
    for seed in SEEDS:
        for L in (1, 2, 3):
            for filters in (8, 16):
                for k in (3, 5):
                    info = suite.run([[k]] * L, filters, seed)
                    if seed == 0:
                        rows = suite.load_grid()
                        done = {(r["L"], r["filters"], r["k"]) for r in rows}
                        if (L, filters, k) not in done:
                            rows.append({**dict(L=L, filters=filters, k=k),
                                         **{name: info[name] for name in ("num_params", "train_acc", "val_acc", "epochs_run", "secs")}})
                            suite.save_grid(pd.DataFrame(rows))
                    del info
    for seed in SEEDS:
        suite.run([[3, 3], [3, 3]], 16, seed)
        suite.run([[7], [7]], 16, seed)
        suite.run([[3, 3, 3], [3, 3, 3]], 16, seed)
        suite.run(**ANCHOR, seed=seed, head="gap")
        suite.run(**ANCHOR, seed=seed, augment=True)
        for kind in ("gray", "permuted"):
            suite.run(**ANCHOR, seed=seed, kind=kind)
            suite.release_inputs(kind)
        for kind in ("rgb", "permuted"):
            suite.run(**ANCHOR, seed=seed, kind=kind, family="dense")
            suite.release_inputs(kind)
    suite.run(**ANCHOR, early_stop=False)
    (suite.root / "training_complete.json").write_text(json.dumps(dict(signature=suite.signature,
                                                                       versions=suite.versions,
                                                                       test_evaluated=False), indent=2))


if __name__ == "__main__":
    data, labels, train, val, test = load_images()
    suite = ExperimentSuite(data[train], labels[train], data[val], labels[val])
    print("ENVIRONMENT", suite.versions, "SIGNATURE", suite.signature, flush=True)
    planned_experiments(suite)
    print("All planned training finished. The test set has not been evaluated.", flush=True)
