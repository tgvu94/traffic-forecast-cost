import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from core import data, schema
from methods.basicts.prepare import BASICTS, basicts_name

ROOT = Path(__file__).resolve().parents[2]
MODELS = {"stid": "STID", "gwnet": "GWNet", "staeformer": "STAEformer"}
STEPS_PER_DAY_KEYS = ('"time_of_day_size"', '"steps_per_day"')
BUDGET_PATIENCE = 20


def base_config(model, dataset):
    released = BASICTS / "baselines" / MODELS[model] / f"{dataset.upper()}.py"
    return released if released.exists() else BASICTS / "baselines" / MODELS[model] / "PEMS08.py"


def replace_once(text, pattern, new):
    text, count = re.subn(pattern, new, text)
    if count != 1:
        raise ValueError(f"{pattern!r} matched {count} times")
    return text


def write_config(model, dataset, seed, epochs, work, days, tag, checks):
    ds = data.Dataset(dataset)
    text = base_config(model, dataset).read_text()
    text = replace_once(text, r"DATA_NAME = '[^']+'", f"DATA_NAME = '{basicts_name(dataset)}'")
    text = replace_once(text, r'"num_nodes"\s*:\s*\d+', f'"num_nodes": {ds.meta["sensors"]}')
    for key in STEPS_PER_DAY_KEYS:
        if key in text:
            text = replace_once(text, key + r"\s*:\s*\d+", f"{key}: {1440 // ds.step_minutes}")
    if epochs is not None:
        text = replace_once(text, r"NUM_EPOCHS = \d+", f"NUM_EPOCHS = {epochs}")
    text += f"""
from methods.basicts.dataset import WindowSplitDataset
from methods.basicts.runner import CostRunner
CFG.DATASET.TYPE = WindowSplitDataset
CFG.RUNNER = CostRunner
CFG.ENV = EasyDict()
CFG.ENV.SEED = {seed}
CFG.TRAIN.CKPT_SAVE_DIR = {str(work / "ckpt")!r}
CFG.TEST.INTERVAL = NUM_EPOCHS + 1
CFG.EVAL.SAVE_RESULTS = True
CFG.TFC_COST_COPY = {str(work / "cost.json")!r}
"""
    if checks > 1:
        text = replace_once(text, r"NUM_EPOCHS = (\d+)", lambda m: f"NUM_EPOCHS = {int(m.group(1)) * checks}")
        scaled = lambda m: str([int(v) * checks for v in m.group(1).split(",")])
        text = replace_once(text, r"(?<=\"milestones\": )\[([^\]]+)\]", scaled)
    if days is not None:
        steps = len(ds.values())
        fit_rows = int(data.budget_windows(steps, days, ds.step_minutes)["train"][-1]) + data.OUT_STEPS
        text += f"""
CFG.DATASET.PARAM.budget_days = {days}
CFG.DATASET.PARAM.budget_checks = {checks}
CFG.SCALER.PARAM.train_ratio = {(fit_rows + 0.5) / steps!r}
CFG.TRAIN.EARLY_STOPPING_PATIENCE = {BUDGET_PATIENCE * checks}
"""
    if os.environ.get("TFC_CPU"):
        text += "CFG.GPU_NUM = 0\n"
    name = f"tfc_{dataset}_{tag}"
    (BASICTS / "baselines" / MODELS[model] / f"{name}.py").write_text(text)
    return f"baselines/{MODELS[model]}/{name}.py"


def stop_checks(dataset, days, most):
    if days is None or most <= 1:
        return 1
    ds = data.Dataset(dataset)
    steps = len(ds.values())
    passes = len(data.split_windows(steps)["train"]) // len(data.budget_windows(steps, days, ds.step_minutes)["train"])
    return max(1, min(most, passes))


def export(model, dataset, seed, work, run_path, days, checks):
    cost = json.loads((work / "cost.json").read_text())
    ds = data.Dataset(dataset)
    values = ds.values()
    parts = data.split_windows(len(values))
    starts = parts["test"]
    schema.write_forecast(run_path, np.load(cost["forecast"]), starts)
    steps = [
        {"name": "training", "seconds": sum(e["train"] for e in cost["epochs"])},
        {"name": "validation", "seconds": sum(e["validation"] for e in cost["epochs"])},
        {"name": "test", "seconds": cost["test"]},
    ]
    commit = subprocess.run(["git", "-C", str(BASICTS), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()
    rows = data.train_rows(len(values), days, ds.step_minutes)
    budget = {} if days is None else {"budget_days": days, "stop_patience": BUDGET_PATIENCE * checks, "stop_checks": checks}
    schema.write_run(
        run_path, method=model, dataset=dataset, seed=seed, steps=steps, epochs=len(cost["epochs"]),
        peak_gpu_mb=cost["peak_gpu_mb"], weights=cost["weights"], source=f"basicts {commit}",
        base_config=base_config(model, dataset).name, data_sha1=ds.fingerprint(),
        train_days=rows.stop * ds.step_minutes / 1440, **budget,
    )
    os.remove(cost["forecast"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--days", type=int, default=None)
    parser.add_argument("--checks", type=int, default=1, help="most checks of the stop part in the gradient steps of one full epoch")
    args = parser.parse_args()

    tag = "" if args.days is None else f"days{args.days}_"
    tag += f"s{args.seed}" + ("_finestop" if args.checks > 1 else "") + ("" if args.epochs is None else f"_e{args.epochs}")
    run_path = schema.run_dir(args.dataset, args.model, tag)
    if (run_path / "run.json").exists():
        print("done before:", run_path)
        return
    work = Path(os.environ["TFC_WORK"]) / "basicts" / "runs" / args.dataset / args.model / tag
    work.mkdir(parents=True, exist_ok=True)
    checks = stop_checks(args.dataset, args.days, args.checks)
    config = write_config(args.model, args.dataset, args.seed, args.epochs, work, args.days, tag, checks)
    env = dict(os.environ, PYTHONPATH=f"{ROOT}:{BASICTS}")
    launch = "import basicts, sys; basicts.launch_training(sys.argv[1], sys.argv[2])"
    gpus = "" if os.environ.get("TFC_CPU") else "0"
    subprocess.run([sys.executable, "-c", launch, config, gpus], cwd=BASICTS, env=env, check=True)
    export(args.model, args.dataset, args.seed, work, run_path, args.days, checks)
    print("exported:", run_path)


if __name__ == "__main__":
    main()
