import argparse
import json
from pathlib import Path

import numpy as np

from core import data, schema

REPORT_STEPS = (3, 6, 12)


def masked_errors(pred, true, null_value):
    valid = ~np.isnan(true) if null_value is None else ~np.isclose(true, null_value)
    diff = (pred - true)[valid].astype(np.float64)
    if diff.size == 0:
        return {"mae": float("nan"), "rmse": float("nan"), "mape": float("nan"), "cells": 0}
    return {
        "mae": float(np.abs(diff).mean()),
        "rmse": float(np.sqrt((diff ** 2).mean())),
        "mape": float((np.abs(diff) / np.abs(true[valid].astype(np.float64))).mean()),
        "cells": int(diff.size),
    }


def score(run_path):
    run = schema.read_run(run_path)
    ds = data.Dataset(run["dataset"])
    values = ds.values()
    expected = data.split_windows(len(values))["test"]
    pred, starts = schema.read_forecast(run_path)
    if not np.array_equal(starts, expected):
        raise ValueError("the forecast is not on the test windows of the split")
    if pred.shape[2] != values.shape[1]:
        raise ValueError("the forecast does not have every sensor")
    true = data.targets(values, starts)
    result = {"all": masked_errors(pred, true, ds.null_value)}
    for step in REPORT_STEPS:
        result[f"step{step}"] = masked_errors(pred[:, step - 1], true[:, step - 1], ds.null_value)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_path", type=Path)
    args = parser.parse_args()
    result = score(args.run_path)
    (args.run_path / "score.json").write_text(json.dumps(result, indent=1, sort_keys=True))
    print(json.dumps(result["all"]))


if __name__ == "__main__":
    main()
