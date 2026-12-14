"""Runs search.py or train.py of the released AutoSTF code with the data, the split and the output files of the shared protocol."""
import argparse
import json
import os
import runpy
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "third_party" / "autostf"

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", required=True)
parser.add_argument("--phase", choices=["search", "train"], required=True)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--epochs", type=int)
parser.add_argument("--device", default="cuda:0")
parser.add_argument("--batch-size", type=int, help="default: the batch size of the released settings file")
parser.add_argument("--new-schedule", action="store_true", help="the training starts with a new optimizer and a new learning-rate schedule")
cli = parser.parse_args()

sys.path.insert(0, str(ROOT))
from core import data, schema  # noqa: E402

budget = "full" if cli.epochs is None else f"e{cli.epochs}"
tag = f"s{cli.seed}" if cli.epochs is None else f"s{cli.seed}_e{cli.epochs}"
if cli.new_schedule:
    tag += "_newlr"
run_path = schema.run_dir(cli.dataset, "autostf", tag)
work = Path(os.environ["TFC_WORK"]) / "autostf" / cli.dataset / budget
search_record = work / "search.json"
if cli.phase == "search" and search_record.exists() or cli.phase == "train" and (run_path / "run.json").exists():
    print("done before:", cli.phase, cli.dataset, tag)
    sys.exit(0)

ds = data.Dataset(cli.dataset)
values = np.asarray(ds.values())
sensors = values.shape[1]

cwd = work / "run"
(cwd / "model_settings").mkdir(parents=True, exist_ok=True)
settings = yaml.safe_load((RELEASE / "model_settings" / "PEMS08.yaml").read_text())
settings["data"].update(dataset=cli.dataset, num_sensors=sensors, in_length=data.IN_STEPS, out_length=data.OUT_STEPS)
if cli.batch_size is not None:
    settings["data"]["batch_size"] = cli.batch_size
settings["model"]["name"] = f"{cli.dataset}_AutoSTF"
(cwd / "model_settings" / f"{cli.dataset}.yaml").write_text(yaml.safe_dump(settings))
(work / "server_config.yaml").write_text(yaml.safe_dump({"config": {"server_name": "none", "GPU_type": "none"}}))
os.chdir(cwd)
sys.path.insert(0, str(RELEASE))

wandb = types.ModuleType("wandb")
wandb.init = lambda config=None, **_: setattr(wandb, "config", types.SimpleNamespace(**config))
wandb.log = lambda *a, **k: None
wandb.finish = lambda: None
sys.modules["wandb"] = wandb
# The release calls a loader that current versions of ruamel.yaml do not have.
ruamel = types.ModuleType("ruamel")
ruamel.yaml = types.ModuleType("ruamel.yaml")
ruamel.yaml.RoundTripLoader = None
ruamel.yaml.load = lambda stream, Loader=None: yaml.safe_load(stream)
sys.modules["ruamel"], sys.modules["ruamel.yaml"] = ruamel, ruamel.yaml

import src.DataProcessing as dp  # noqa: E402
from src import train_util  # noqa: E402
from src.trainer import Trainer  # noqa: E402
from src.utils.helper import Scaler  # noqa: E402

state = {"metric_calls": 0}


class SharedData:
    def __init__(self, dataset, train_prop, valid_prop, num_sensors, in_length, out_length, in_channels, batch_size_per_gpu):
        parts = data.split_windows(len(values))
        self.scaler = Scaler(values[data.train_rows(len(values))], missing_value=0)
        frame = pd.DataFrame(values)
        frame[frame < 1e-5] = float("nan")
        filled = frame.ffill().bfill().values
        stamps = pd.Timestamp(ds.meta["start"]) + pd.to_timedelta(np.arange(len(values)) * ds.step_minutes, unit="min")
        day_share = (stamps.hour * 60 + stamps.minute).values / 1440
        features = [self.scaler.transform(filled), np.tile(day_share[:, None], (1, sensors)), np.tile(stamps.dayofweek.values[:, None], (1, sensors))]
        inputs = np.stack(features[:in_channels], axis=-1).astype(np.float32)
        labels = values[..., None].astype(np.float32)
        self.dataloader = {}
        for name, starts in parts.items():
            x = inputs[starts[:, None] + np.arange(-in_length, 0)]
            y = labels[starts[:, None] + np.arange(out_length)]
            for loader in ([name, f"search_{name}"] if name != "test" else [name]):
                self.dataloader[f"{loader}_loader"] = dp.DataLoaderM(x, y, batch_size_per_gpu)
        state["test_windows"] = len(parts["test"])
        adjacency = ds.adjacency().astype(np.float64)
        self.adj_mx_01 = np.where(adjacency + np.eye(sensors) != 0, 1.0, 0.0)
        self.adj_mx_dcrnn = adjacency
        self.adj_mx_gwn = [train_util.asym_adj(adjacency), train_util.asym_adj(adjacency.T)]


dp.TFdataProcessing = SharedData

released_metric = train_util.metric


def metric(pred, real):
    state["metric_calls"] += 1
    if state["metric_calls"] == 1:
        state["after_valid"] = time.perf_counter()
    if state["metric_calls"] == 2:
        state["test_seconds"] = time.perf_counter() - state["after_valid"]
        state["pred"] = pred[:state["test_windows"]].permute(0, 2, 1).float().cpu().numpy()
    return released_metric(pred, real)


train_util.metric = metric

released_init = Trainer.__init__


def init(self, model, *args, **kwargs):
    released_init(self, model, *args, **kwargs)
    state["weights"] = sum(p.numel() for p in model.parameters())


Trainer.__init__ = init

released_load = Trainer.load


# The release continues the decayed learning-rate schedule of the search, which leaves a rate near zero for the training.
def load(self, model_path):
    epoch = released_load(self, model_path)
    if cli.new_schedule and "best_search_model" in str(model_path):
        rates = self.settings.trainer
        self.weight_optimizer = torch.optim.Adam(self.model.weight_parameters(), lr=rates.weight_lr, weight_decay=rates.weight_decay)
        self.weight_scheduler = torch.optim.lr_scheduler.MultiStepLR(
            self.weight_optimizer, milestones=rates.weight_lr_decay_milestones, gamma=rates.weight_lr_decay_ratio)
    return epoch


Trainer.load = load

attempt = work / f"{cli.phase}_{tag}_{os.environ.get('SLURM_JOB_ID', os.getpid())}.seconds"
begin = time.perf_counter()


def heartbeat():
    while True:
        attempt.write_text(str(time.perf_counter() - begin))
        time.sleep(30)


# A search that the time limit stops continues from its best epoch, so its cost is the sum of the attempts.
threading.Thread(target=heartbeat, daemon=True).start()

script = "search.py" if cli.phase == "search" else "train.py"
sys.argv = [script, "--dataset", cli.dataset, "--settings", cli.dataset, "--device", cli.device, "--model_des", budget]
if cli.epochs is not None:
    sys.argv += ["--epochs", str(cli.epochs)]
if cli.phase == "train":
    sys.argv += ["--first_run", str(cli.seed), "--run_times", "1"]
runpy.run_path(str(RELEASE / script), run_name="__main__")
seconds = time.perf_counter() - begin
attempt.write_text(str(seconds))
peak = torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else 0.0

if cli.phase == "search":
    total = sum(float(p.read_text()) for p in work.glob(f"search_{tag}_*.seconds"))
    search_record.write_text(json.dumps({"seconds": total, "peak_gpu_mb": peak, "weights": state["weights"]}))
    print("search done:", search_record)
    sys.exit(0)

search = json.loads(search_record.read_text())
starts = data.split_windows(len(values))["test"]
schema.write_forecast(run_path, state["pred"], starts)
commit = subprocess.run(["git", "-C", str(RELEASE), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
schema.write_run(
    run_path, method="autostf", dataset=cli.dataset, seed=cli.seed,
    steps=[{"name": "search", "seconds": search["seconds"]}, {"name": "training", "seconds": seconds - state["test_seconds"]},
           {"name": "inference", "seconds": state["test_seconds"]}],
    peak_gpu_mb=max(peak, search["peak_gpu_mb"]), weights=state["weights"], source=f"autostf {commit}",
    batch_size=settings["data"]["batch_size"], training_schedule="new" if cli.new_schedule else "search", data_sha1=ds.fingerprint(), train_days=data.train_rows(len(values)).stop * ds.step_minutes / 1440,
)
print("exported:", run_path)
