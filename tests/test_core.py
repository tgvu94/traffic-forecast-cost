import json
import os
import tempfile
from pathlib import Path

import numpy as np


def make_dataset(root, steps=35040, sensors=5):
    d = Path(root) / "toy"
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    values = rng.uniform(1, 100, size=(steps, sensors)).astype(np.float32)
    values[rng.uniform(size=values.shape) < 0.05] = 0.0
    np.save(d / "values.npy", values)
    np.save(d / "adj.npy", np.eye(sensors, dtype=np.float32))
    (d / "meta.json").write_text(json.dumps({"step_minutes": 15, "null_value": 0.0, "start": "2019-01-01 00:00"}))
    return values


def test_split_counts():
    from core import data
    parts = data.split_windows(35040)
    assert [len(parts[k]) for k in ("train", "valid", "test")] == [21010, 7003, 7004]
    assert parts["train"][0] == data.IN_STEPS
    assert parts["test"][-1] + data.OUT_STEPS == 35040


def test_budget_windows_stay_in_the_budget():
    from core import data
    parts = data.budget_windows(35040, 1, 15)
    assert parts["train"][0] == data.IN_STEPS
    assert parts["train"][-1] + data.OUT_STEPS == parts["valid"][0] == 76
    assert parts["valid"][-1] + data.OUT_STEPS == 96
    full = data.split_windows(35040)["train"]
    assert data.budget_windows(35040, 10000, 15)["valid"][-1] == full[-1]


def test_score_of_shifted_truth():
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["TFC_DATA"] = tmp + "/data"
        os.environ["TFC_OUT"] = tmp + "/out"
        from core import data, schema, score
        values = make_dataset(tmp + "/data")
        starts = data.split_windows(len(values))["test"]
        true = data.targets(values, starts)
        path = schema.run_dir("toy", "shift", "s0")
        schema.write_forecast(path, true + 2.0, starts)
        schema.write_run(path, method="shift", dataset="toy", seed=0, steps=[], peak_gpu_mb=0, weights=0,
                         source="test", data_sha1={}, train_days=0)
        result = score.score(path)
        assert abs(result["all"]["mae"] - 2.0) < 1e-5
        assert abs(result["all"]["rmse"] - 2.0) < 1e-5
        assert result["all"]["cells"] == int((true != 0).sum())
        assert abs(result["step12"]["mae"] - 2.0) < 1e-5


def test_historical_average_runs():
    import subprocess, sys
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, TFC_DATA=tmp + "/data", TFC_OUT=tmp + "/out")
        make_dataset(tmp + "/data", steps=4000)
        subprocess.run([sys.executable, "-m", "methods.historical_average.adapter", "--dataset", "toy"], check=True, env=env)
        subprocess.run([sys.executable, "-m", "core.score", tmp + "/out/toy/historical_average/full"], check=True, env=env)
        result = json.loads(Path(tmp, "out/toy/historical_average/full/score.json").read_text())
        assert 20 < result["all"]["mae"] < 30
