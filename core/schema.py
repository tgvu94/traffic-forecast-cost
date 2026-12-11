import json
from pathlib import Path

import numpy as np

from core import data


def run_dir(dataset, method, tag):
    path = data.out_root() / dataset / method / tag
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_forecast(path, pred, starts):
    """pred is [window, step, sensor] in the units of the dataset."""
    pred = np.asarray(pred, dtype=np.float32)
    if pred.ndim != 3 or pred.shape[1] != data.OUT_STEPS or pred.shape[0] != len(starts):
        raise ValueError(f"forecast shape {pred.shape} does not fit {len(starts)} windows")
    np.savez(Path(path) / "forecast.npz", pred=pred, starts=np.asarray(starts, dtype=np.int64))


def read_forecast(path):
    with np.load(Path(path) / "forecast.npz") as f:
        return f["pred"], f["starts"]


def write_run(path, **fields):
    required = {"method", "dataset", "seed", "steps", "peak_gpu_mb", "weights", "source", "data_sha1", "train_days"}
    missing = required - fields.keys()
    if missing:
        raise ValueError(f"run.json lacks {sorted(missing)}")
    (Path(path) / "run.json").write_text(json.dumps(fields, indent=1, sort_keys=True))


def read_run(path):
    return json.loads((Path(path) / "run.json").read_text())
