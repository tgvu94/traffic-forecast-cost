import hashlib
import json
import os
from pathlib import Path

import numpy as np

IN_STEPS = 12
OUT_STEPS = 12
SPLIT = (0.6, 0.2)
BUDGET_FIT_SHARE = 0.8


def data_root():
    return Path(os.environ["TFC_DATA"])


def out_root():
    return Path(os.environ["TFC_OUT"])


def sha1(path, block=1 << 20):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


class Dataset:
    """values.npy is [time, sensor]; adj.npy is [sensor, sensor]; meta.json holds step_minutes, null_value and start."""

    def __init__(self, name):
        self.name = name
        self.dir = data_root() / name
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.null_value = self.meta["null_value"]
        self.step_minutes = self.meta["step_minutes"]

    def values(self):
        return np.load(self.dir / "values.npy", mmap_mode="r")

    def adjacency(self):
        return np.load(self.dir / "adj.npy")

    def fingerprint(self):
        return {f: sha1(self.dir / f) for f in ("values.npy", "adj.npy")}


def window_starts(num_steps):
    """A window is named by the index of its first target step."""
    return np.arange(IN_STEPS, num_steps - OUT_STEPS + 1)


def split_windows(num_steps):
    starts = window_starts(num_steps)
    n_train = round(len(starts) * SPLIT[0])
    n_valid = round(len(starts) * SPLIT[1])
    return {
        "train": starts[:n_train],
        "valid": starts[n_train:n_train + n_valid],
        "test": starts[n_train + n_valid:],
    }


def train_rows(num_steps, days=None, step_minutes=None):
    """Rows that a scaler or a fit can read. With a budget of days, only the first rows of the training part."""
    last = split_windows(num_steps)["train"][-1] + OUT_STEPS
    if days is not None:
        last = min(last, round(days * 24 * 60 / step_minutes))
    return slice(0, last)


def budget_windows(num_steps, days, step_minutes):
    """Windows inside the first days of the training part. Every target of the stop part comes after the rows of the fit part."""
    rows = train_rows(num_steps, days, step_minutes).stop
    fit_rows = int(rows * BUDGET_FIT_SHARE)
    return {
        "train": np.arange(IN_STEPS, fit_rows - OUT_STEPS + 1),
        "valid": np.arange(fit_rows, rows - OUT_STEPS + 1),
    }


def targets(values, starts):
    idx = starts[:, None] + np.arange(OUT_STEPS)[None, :]
    return np.asarray(values)[idx]
