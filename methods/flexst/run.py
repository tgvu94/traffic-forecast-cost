"""Runs the released FlexST code with the data, the split and the output files of the shared protocol.

run.py of the release is executed with no change. Three functions of the release are replaced: the loader of a dataset,
the loaders of the fit and of the test part, and the test routine.
"""
import argparse
import copy
import datetime
import json
import os
import random
import runpy
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
FLEXST = ROOT / "third_party" / "flexst"
# The release keys its task type and its cached matrices by these names.
RELEASE_NAME = {"pems08": ("PEMS08", 0), "sd": ("sd", 0), "chengdu": ("CD_DIDI", 5)}

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", choices=RELEASE_NAME, required=True)
parser.add_argument("--mode", choices=["finetune", "eval"], required=True)
parser.add_argument("--days", type=int, default=7)
parser.add_argument("--seed", type=int, default=0)
cli = parser.parse_args()

sys.path.insert(0, str(ROOT))
from core import data, schema  # noqa: E402

name, task = RELEASE_NAME[cli.dataset]
tag = "nofit" if cli.mode == "eval" else f"days{cli.days}_s{cli.seed}"
run_path = schema.run_dir(cli.dataset, "flexst", tag)
if (run_path / "run.json").exists():
    print("done before:", run_path)
    sys.exit(0)

weights = Path(os.environ["TFC_FLEXST_WEIGHTS"])
target = FLEXST / "log" / "model_weights" / "FlexST" / f"pretrain_{data.IN_STEPS}" / "FlexST_best.pth"
target.parent.mkdir(parents=True, exist_ok=True)
if not target.exists():
    shutil.copyfile(weights, target)

os.chdir(FLEXST)
sys.path.insert(0, str(FLEXST))
import utils.dataloader as dl  # noqa: E402
from torch.utils.data import ConcatDataset, DataLoader  # noqa: E402

ds = data.Dataset(cli.dataset)
state = {"test_seconds": 0.0}


def load_dataset(dataset_name, args):
    values = np.asarray(ds.values())
    adjacency = torch.FloatTensor(np.where(ds.adjacency() + np.eye(values.shape[1]) != 0, 1, 0))
    start = datetime.datetime.strptime(ds.meta["start"], "%Y-%m-%d %H:%M")
    args.interval, args.week_day = ds.step_minutes, 7
    day, week, _ = dl.time_add(values, start.isoweekday(), interval=ds.step_minutes, weekday_only=False, holiday_list=None)
    array = np.concatenate([values[..., None], day[..., None].astype(int), week[..., None].astype(int)], axis=-1)
    return array, adjacency, ds.step_minutes, task


def scaled(array, scaler):
    if scaler is None:
        return array
    array = array.copy()
    array[..., :1] = scaler.transform(array[:, :, :1])
    return array


def fit_loaders(args):
    random.seed(cli.seed)
    array, adjacency, scale, task_id = load_dataset(name, args)
    budget = data.train_rows(len(array), cli.days, ds.step_minutes).stop
    fit = int(budget * data.BUDGET_FIT_SHARE)
    scaler = None if args.real_value else dl.normalize_dataset(array[:fit], 1)[0]
    state["scaler"] = scaler
    state["train_days"] = budget * ds.step_minutes / 1440
    # The release drops a part batch, so a fit part below one batch gets one batch of all its windows.
    state["fit_batch"] = min(args.batch_size, fit - data.IN_STEPS - data.OUT_STEPS + 1)
    train = dl.TrafficDataset(name, scaled(array[:fit], scaler), state["fit_batch"], scale, task_id, input_window=data.IN_STEPS,
                              output_window=data.OUT_STEPS, eval_only=False, training=True)
    stop = dl.TrafficDataset(name, scaled(array[fit - data.IN_STEPS:budget], scaler), args.batch_size, scale, task_id,
                             input_window=data.IN_STEPS, output_window=data.OUT_STEPS, eval_only=True)
    return (DataLoader(ConcatDataset([train]), batch_size=1, shuffle=True), DataLoader(ConcatDataset([stop]), batch_size=1, shuffle=False),
            {name: scaler}, {name: torch.FloatTensor(copy.deepcopy(adjacency))})


def test_loader(dataset_name, input_window, output_window, args):
    array, adjacency, scale, task_id = load_dataset(name, args)
    starts = data.split_windows(len(array))["test"]
    scaler = state.get("scaler")
    part = scaled(array[starts[0] - data.IN_STEPS:], scaler)
    dataset = dl.TrafficDataset(name, part, args.batch_size, scale, task_id, input_window=input_window, output_window=output_window, eval_only=True)
    return DataLoader(dataset, batch_size=1, shuffle=False), scaler, torch.FloatTensor(copy.deepcopy(adjacency))


dl.load_dataset = load_dataset
dl.define_oneday_dataloader = fit_loaders
dl.load_oneday_test = test_loader

import trainer as tr  # noqa: E402


def test(model, args, scaler_dict, logger):
    begin = time.perf_counter()
    model.eval()
    loader, scaler, _ = test_loader(name, data.IN_STEPS, data.OUT_STEPS, args)
    parts = []
    with torch.no_grad():
        for _, scale, task_id, inputs, targets in loader:
            inputs, targets = inputs.squeeze(0).to(args.device), targets.squeeze(0).to(args.device)
            out = model(inputs, targets, name, scale, task_id)[:, :data.OUT_STEPS, :, :]
            if scaler is not None:
                out = scaler.inverse_transform(out)
            parts.append(out[..., 0].float().cpu().numpy())
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    state["test_seconds"] = time.perf_counter() - begin
    state["pred"] = np.concatenate(parts)
    state["weights"] = sum(p.numel() for p in model.parameters())
    state["trained_weights"] = sum(p.numel() for p in model.parameters() if p.requires_grad)


tr.Trainer.test = staticmethod(test)
tr.load_oneday_test = test_loader

sys.argv = ["run.py", "--model", "FlexST", "--dataset_use", name, "--test_dataset_use", name, "--input_window", str(data.IN_STEPS),
            "--mode", cli.mode, "--submode", "none", "--batch_size", "64", "--num_days", str(cli.days), "--seed", str(cli.seed)]
begin = time.perf_counter()
runpy.run_module("run", run_name="__main__")
total = time.perf_counter() - begin

starts = data.split_windows(len(ds.values()))["test"]
schema.write_forecast(run_path, state["pred"], starts)
steps = [{"name": "inference", "seconds": state["test_seconds"]}]
if cli.mode == "finetune":
    steps.insert(0, {"name": "fit", "seconds": total - state["test_seconds"]})
pretrain = json.loads(weights.with_suffix(".json").read_text()) if weights.with_suffix(".json").exists() else None
commit = subprocess.run(["git", "-C", str(FLEXST), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
schema.write_run(
    run_path, method="flexst", dataset=cli.dataset, seed=None if cli.mode == "eval" else cli.seed, steps=steps,
    peak_gpu_mb=torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else 0.0,
    weights=state["weights"], trained_weights=state["trained_weights"], source=f"flexst {commit}",
    data_sha1=ds.fingerprint(), train_days=0.0 if cli.mode == "eval" else state["train_days"], pretraining=pretrain, mode=cli.mode,
    fit_batch=state.get("fit_batch"),
)
print("exported:", run_path)
