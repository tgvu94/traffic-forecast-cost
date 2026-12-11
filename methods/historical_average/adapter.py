import argparse

import numpy as np

from core import data, schema, timer


def profile(values, null_value, step_minutes):
    """Mean of the valid readings per slot of the week."""
    slots = 7 * 24 * 60 // step_minutes
    slot = np.arange(len(values)) % slots
    valid = ~np.isclose(values, null_value)
    total = np.zeros((slots, values.shape[1]))
    count = np.zeros((slots, values.shape[1]))
    np.add.at(total, slot, np.where(valid, values, 0.0))
    np.add.at(count, slot, valid)
    sensor_mean = np.where(valid, values, 0.0).sum(0) / np.maximum(valid.sum(0), 1)
    return np.where(count > 0, total / np.maximum(count, 1), sensor_mean[None, :]), slots


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--days", type=float, default=None)
    args = parser.parse_args()

    ds = data.Dataset(args.dataset)
    values = ds.values()
    rows = data.train_rows(len(values), args.days, ds.step_minutes)
    steps = timer.Steps()
    with steps.step("fit"):
        table, slots = profile(np.asarray(values[rows]), ds.null_value, ds.step_minutes)
    starts = data.split_windows(len(values))["test"]
    with steps.step("inference"):
        idx = (starts[:, None] + np.arange(data.OUT_STEPS)[None, :]) % slots
        pred = table[idx]

    tag = "full" if args.days is None else f"days{args.days:g}"
    path = schema.run_dir(args.dataset, "historical_average", tag)
    schema.write_forecast(path, pred, starts)
    schema.write_run(
        path, method="historical_average", dataset=args.dataset, seed=None, steps=steps.records,
        peak_gpu_mb=0.0, weights=0, source="this repository", data_sha1=ds.fingerprint(),
        train_days=(rows.stop * ds.step_minutes) / 1440,
    )


if __name__ == "__main__":
    main()
