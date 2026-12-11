import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from core import data


def load_values(path, shape):
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path) as f:
            array = f[f.files[0]]
    elif path.suffix == ".npy":
        array = np.load(path)
    else:
        array = np.memmap(path, dtype=np.float32, mode="r", shape=tuple(shape))
    return np.ascontiguousarray(array[..., 0] if array.ndim == 3 else array, dtype=np.float32)


def load_adjacency(path):
    path = Path(path)
    if path.suffix == ".npy":
        adj = np.load(path)
    elif path.suffix == ".json":
        adj = np.array(json.loads(path.read_text())["adj_mx"])
    else:
        with open(path, "rb") as f:
            obj = pickle.load(f, encoding="latin1")
        adj = obj[-1] if isinstance(obj, (list, tuple)) else obj
    return np.asarray(adj, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--values", required=True)
    parser.add_argument("--shape", type=int, nargs="*")
    parser.add_argument("--adj", required=True)
    parser.add_argument("--step-minutes", type=int, required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--null-value", type=float, default=0.0)
    args = parser.parse_args()

    values = load_values(args.values, args.shape)
    adj = load_adjacency(args.adj)
    if adj.shape != (values.shape[1], values.shape[1]):
        raise ValueError(f"adjacency {adj.shape} does not fit {values.shape[1]} sensors")
    if np.isnan(values).any():
        raise ValueError("the values hold NaN; set them to the null value first")

    out = data.data_root() / args.name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "values.npy", values)
    np.save(out / "adj.npy", adj)
    meta = {"step_minutes": args.step_minutes, "null_value": args.null_value, "start": args.start,
            "steps": int(values.shape[0]), "sensors": int(values.shape[1]),
            "null_share": float(np.isclose(values, args.null_value).mean())}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    ds = data.Dataset(args.name)
    (out / "sha1.json").write_text(json.dumps(ds.fingerprint(), indent=1))
    print(args.name, meta, ds.fingerprint())


if __name__ == "__main__":
    main()
