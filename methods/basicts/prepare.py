import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np

from core import data

BASICTS = Path(__file__).resolve().parents[2] / "third_party" / "basicts"


def basicts_name(dataset):
    return "TFC_" + dataset.upper()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()

    ds = data.Dataset(args.dataset)
    values = np.asarray(ds.values())
    steps, sensors = values.shape
    per_day = 1440 // ds.step_minutes
    index = np.arange(steps)
    time_of_day = np.broadcast_to(((index % per_day) / per_day)[:, None], values.shape)
    day_of_week = np.broadcast_to((((index // per_day) % 7) / 7)[:, None], values.shape)
    array = np.stack([values, time_of_day, day_of_week], axis=-1).astype(np.float32)

    name = basicts_name(args.dataset)
    folder = Path(os.environ["TFC_WORK"]) / "basicts" / name
    folder.mkdir(parents=True, exist_ok=True)
    out = np.memmap(folder / "data.dat", dtype="float32", mode="w+", shape=array.shape)
    out[:] = array
    out.flush()
    with open(folder / "adj_mx.pkl", "wb") as f:
        pickle.dump(ds.adjacency(), f)
    desc = {
        "name": name, "shape": list(array.shape), "num_time_steps": steps, "num_nodes": sensors,
        "num_features": 3, "frequency (minutes)": ds.step_minutes, "has_graph": True,
        "regular_settings": {
            "INPUT_LEN": data.IN_STEPS, "OUTPUT_LEN": data.OUT_STEPS,
            "TRAIN_VAL_TEST_RATIO": [0.6, 0.2, 0.2], "NORM_EACH_CHANNEL": False, "RESCALE": True,
            "METRICS": ["MAE", "RMSE", "MAPE"], "NULL_VAL": ds.null_value,
        },
    }
    (folder / "desc.json").write_text(json.dumps(desc, indent=1))

    link = BASICTS / "datasets" / name
    if link.is_symlink():
        link.unlink()
    link.symlink_to(folder)

    back = np.memmap(folder / "data.dat", dtype="float32", mode="r", shape=array.shape)
    if not np.array_equal(back[..., 0], values):
        raise ValueError("the converted file differs from the shared file")
    print(name, array.shape)


if __name__ == "__main__":
    main()
