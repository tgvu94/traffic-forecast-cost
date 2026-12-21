import argparse
import os
import pickle
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from core import data
from data.make_dataset import write_dataset

STEP_MINUTES = 15
GRAPH_CLASSES = {
    ("networkx.classes.digraph", "DiGraph"), ("networkx.classes.graph", "Graph"),
    ("networkx.classes.multidigraph", "MultiDiGraph"), ("networkx.classes.multigraph", "MultiGraph"),
    ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
}


class GraphUnpickler(pickle.Unpickler):
    # The graph file is a pickle from the host of the dataset; a pickle can run code, so only these classes load.
    def find_class(self, module, name):
        if (module, name) not in GRAPH_CLASSES:
            raise pickle.UnpicklingError(f"{module}.{name} is not in the list of graph classes")
        return super().find_class(module, name)


def year_grid(year):
    start = pd.Timestamp(year=year, month=1, day=1)
    return start, int((pd.Timestamp(year=year + 1, month=1, day=1) - start) / pd.Timedelta(minutes=STEP_MINUTES))


def read_intensity(csv_path, sensor_ids, start, steps, chunk_rows=4_000_000):
    """[time, sensor] in vehicles per step, NaN where the file has no value, and the mark of a filled value."""
    column = pd.Index(sensor_ids)
    values = np.full(steps * len(column), np.nan, dtype=np.float32)
    filled = np.zeros(len(values), dtype=bool)
    seen = np.zeros(len(values), dtype=bool)
    usecols = ["sensor_id", "entry_date", "traffic_intensity", "is_interpolated"]
    for chunk in pd.read_csv(csv_path, usecols=usecols, chunksize=chunk_rows):
        col = column.get_indexer(chunk["sensor_id"])
        when = pd.to_datetime(chunk["entry_date"], format="%Y-%m-%d %H:%M:%S")
        row, rest = np.divmod((when - start).dt.total_seconds().to_numpy(), STEP_MINUTES * 60)
        if (col < 0).any() or rest.any() or row.min() < 0 or row.max() >= steps:
            raise ValueError("a row of the file is outside the sensor table or the grid of the year")
        cell = row.astype(np.int64) * len(column) + col
        if seen[cell].any() or len(np.unique(cell)) != len(cell):
            raise ValueError("the file has two rows for one sensor and step")
        seen[cell] = True
        # The file gives vehicles per hour; the release of the dataset scores vehicles per step.
        values[cell] = chunk["traffic_intensity"].to_numpy(dtype=np.float32) * (STEP_MINUTES / 60)
        # is_interpolated has one digit per variable, and the first digit is the flow.
        filled[cell] = chunk["is_interpolated"].to_numpy() // 100 == 1
    shape = (steps, len(column))
    if not seen.reshape(shape).any(axis=1).all():
        raise ValueError("a step of the year has no row")
    return values.reshape(shape), filled.reshape(shape)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, help="folder with traffic_data_<year>.csv, traffic_sensors.csv and routes-graph.pkl")
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--set", action="append", default=[], metavar="NAME=QUERY",
                        help="a dataset of the sensors that the query on the sensor table keeps")
    args = parser.parse_args()

    raw = Path(args.raw)
    traffic = raw / f"traffic_data_{args.year}.csv"
    sensors = pd.read_csv(raw / "traffic_sensors.csv")
    cache = Path(os.environ["TFC_WORK"]) / "madrid" / f"intensity_{args.year}.npz"
    if cache.exists():
        with np.load(cache) as f:
            values, filled = f["values"], f["filled"]
    else:
        values, filled = read_intensity(traffic, sensors["id"].to_numpy(), *year_grid(args.year))
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, values=values, filled=filled)

    sensors["complete"] = ~np.isnan(values).any(axis=0)
    print("steps:", len(values), "sensors with a value at every step:", int(sensors["complete"].sum()), "of", len(sensors))
    print(sensors.groupby("element_type")["complete"].agg(["sum", "count"]))
    if not args.set:
        return

    with open(raw / "routes-graph.pkl", "rb") as f:
        graph = GraphUnpickler(f).load()
    test = data.split_windows(len(values))["test"]
    test_rows = slice(test[0], test[-1] + data.OUT_STEPS)
    source = {f.name: data.sha1(f) for f in (traffic, raw / "traffic_sensors.csv", raw / "routes-graph.pkl")}
    for item in args.set:
        name, query = item.split("=", 1)
        kept = sensors[sensors["complete"]].query(query).sort_values("id")
        ids = kept["id"].tolist()
        adj = nx.to_numpy_array(graph, nodelist=ids, weight="weight") + np.eye(len(ids))
        write_dataset(name, values[:, kept.index], adj.astype(np.float32), STEP_MINUTES, f"{args.year}-01-01 00:00",
                      unit="vehicles per step", query=query, source_sha1=source,
                      filled_share=float(filled[:, kept.index].mean()),
                      filled_share_test=float(filled[test_rows][:, kept.index].mean()), sensor_ids=ids)


if __name__ == "__main__":
    main()
