"""Runs the released AutoCTS++ code with the data, the split and the output files of the shared protocol.

search: the task feature and the ranking of sampled architectures by the released comparator.
train: the training function of the release for one architecture, from the search or from a uniform sample.
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "third_party" / "autoctspp"
CANDIDATES = 5
METHOD = {"searched": "autoctspp", "random": "random_search"}

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", required=True)
parser.add_argument("--phase", choices=["search", "train"], required=True)
parser.add_argument("--source", choices=METHOD, default="searched")
parser.add_argument("--rank", default="0", help="0 to 4, or best: the candidate with the lowest validation error at seed 0")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--epochs", type=int, default=100)
parser.add_argument("--sample-scale", type=int, default=300000)
cli = parser.parse_args()

sys.path.insert(0, str(ROOT))
from core import data, schema  # noqa: E402

ds = data.Dataset(cli.dataset)
values = np.asarray(ds.values())
sensors = values.shape[1]
rows = data.train_rows(len(values))
work = Path(os.environ["TFC_WORK"]) / "autoctspp" / cli.dataset
cwd = work / "run"
cwd.mkdir(parents=True, exist_ok=True)
searched = work / "searched.json"
suffix = "" if cli.epochs == 100 else f"_e{cli.epochs}"


def release_script(name, *args):
    begin = time.perf_counter()
    subprocess.run([sys.executable, str(RELEASE / "exps" / name), *map(str, args)], cwd=cwd, check=True,
                   env={**os.environ, "PYTHONPATH": str(RELEASE)})
    return time.perf_counter() - begin


if cli.phase == "search":
    if searched.exists():
        print("done before:", searched)
        sys.exit(0)
    (work / "data").mkdir(exist_ok=True)
    # The task feature reads the training rows only; the release encodes the full series.
    np.save(work / "data" / f"{cli.dataset}.npy", values[rows][..., None])
    weights = work / "NAS_Net" / "AHC" / "AHC_param" / "AHC_0.pth"
    weights.parent.mkdir(parents=True, exist_ok=True)
    if not weights.exists():
        weights.symlink_to(RELEASE / "NAS_Net" / "AHC" / "AHC_param" / "AHC_0.pth")
    feature = release_script("generate_task_feature.py", "--dataset", cli.dataset, "run", "--loader", "npy", "--repr_dims", 256,
                             "--seq_len", data.IN_STEPS, "--sample_num", 100, "--epochs", 20, "--ratio", 1, 0, 0)
    ranking = release_script("random_search.py", "--dataset", cli.dataset, "--mode", "search", "--exp_id", 0,
                             "--sample_scale", cli.sample_scale, "--seq_len", data.IN_STEPS)
    archs = np.load(work / "results" / "searched_archs" / cli.dataset / f"{data.IN_STEPS}_param_0.npy")
    searched.write_text(json.dumps({"archs": archs.tolist(), "task_feature_seconds": feature, "ranking_seconds": ranking,
                                    "sample_scale": cli.sample_scale}))
    print("search done:", searched)
    sys.exit(0)


def run_path_of(rank, seed):
    return schema.run_dir(cli.dataset, METHOD[cli.source], f"a{rank}_s{seed}{suffix}")


if cli.rank == "best":
    errors = [json.loads((run_path_of(r, 0) / "run.json").read_text())["valid_mae"] for r in range(CANDIDATES)]
    rank = int(np.argmin(errors))
else:
    rank = int(cli.rank)
run_path = run_path_of(rank, cli.seed)
if (run_path / "run.json").exists():
    print("done before:", run_path)
    sys.exit(0)

os.chdir(cwd)
sys.path.insert(0, str(RELEASE))
sys.argv = ["generate_seeds.py", "--dataset", cli.dataset, "--datatype", "npy", "--in_dim", "1", "--num_nodes", str(sensors),
            "--seq_len", str(data.IN_STEPS), "--output_len", str(data.OUT_STEPS), "--mode", "train", "--epochs", str(cli.epochs)]
spec = importlib.util.spec_from_file_location("release_train", RELEASE / "exps" / "generate_seeds.py")
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)
import utils  # noqa: E402

if cli.source == "searched":
    search = json.loads(searched.read_text())
    arch = search["archs"][rank]
    search_steps = [{"name": "task_feature", "seconds": search["task_feature_seconds"]}, {"name": "ranking", "seconds": search["ranking_seconds"]}]
else:
    np.random.seed(0)
    arch = [[[int(v) for v in edge] for edge in release.Random_NAS.sample_arch()] for _ in range(CANDIDATES)][rank]
    search_steps = []

scaler = utils.StandardScaler(float(values[rows].mean()), float(values[rows].std()))
state = {"phase": None, "outputs": [], "seconds": {"train": 0.0, "val": 0.0, "test": 0.0}, "best": float("inf"), "epoch": -1}
loaders = {}


def switch(phase):
    now = time.perf_counter()
    if state["phase"] is not None:
        state["seconds"][state["phase"]] += now - state["since"]
    if state["phase"] == "val":
        state["val_outputs"] = state["outputs"]
    if state["phase"] == "test":
        close_epoch(state["outputs"])
    state.update(phase=phase, since=now, outputs=[])


def close_epoch(test_outputs):
    state["epoch"] += 1
    errors = []
    for output, (_, y) in zip(state["val_outputs"], loaders["val_loader"].batches()):
        real = torch.Tensor(y).to(output.device).transpose(1, 3)[:, :1]
        errors.append(utils.masked_mae(scaler.inverse_transform(output.transpose(1, 3)), real, 0.0).item())
    valid_mae = float(np.mean(errors))
    if valid_mae < state["best"]:
        pred = scaler.inverse_transform(torch.cat(test_outputs)[:state["test_windows"], :, :, 0])
        state.update(best=valid_mae, best_epoch=state["epoch"], pred=pred.float().cpu().numpy())


class PhaseLoader(utils.DataLoader):
    def __init__(self, phase, starts):
        x = scaler.transform(values[starts[:, None] + np.arange(-data.IN_STEPS, 0)])[..., None].astype(np.float32)
        y = values[starts[:, None] + np.arange(data.OUT_STEPS)][..., None].astype(np.float32)
        super().__init__(x, y, 64)
        self.phase = phase

    def batches(self):
        return super().get_iterator()

    def get_iterator(self):
        switch(self.phase)
        return super().get_iterator()


class Recorded(release.Network):
    def __init__(self, *args):
        super().__init__(*args)
        state["model"] = self

    def forward(self, x):
        out = super().forward(x)
        if not self.training:
            state["outputs"].append(out.detach())
        return out


release.Network = Recorded
parts = data.split_windows(len(values))
state["test_windows"] = len(parts["test"])
for key, phase, name in [("train_loader", "train", "train"), ("val_loader", "val", "valid"), ("test_loader", "test", "test")]:
    loaders[key] = PhaseLoader(phase, parts[name])
loaders["y_test"] = loaders["test_loader"].ys[:state["test_windows"]]
loaders["scaler"] = scaler

release.args.cuda = torch.cuda.is_available()
utils.set_seed(cli.seed)
release.train_arch_from_scratch(loaders, ds.adjacency().astype(np.float32), scaler, arch)
switch(None)

schema.write_forecast(run_path, state["pred"], parts["test"])
commit = subprocess.run(["git", "-C", str(RELEASE), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
schema.write_run(
    run_path, method=METHOD[cli.source], dataset=cli.dataset, seed=cli.seed,
    steps=search_steps + [{"name": "training", "seconds": state["seconds"]["train"]}, {"name": "validation", "seconds": state["seconds"]["val"]},
                          {"name": "test", "seconds": state["seconds"]["test"]}],
    peak_gpu_mb=torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else 0.0,
    weights=sum(p.numel() for p in state["model"].parameters()), source=f"autoctspp {commit}", data_sha1=ds.fingerprint(),
    train_days=rows.stop * ds.step_minutes / 1440, arch=arch, rank=rank, valid_mae=state["best"], best_epoch=state["best_epoch"], epochs=cli.epochs,
)
print("exported:", run_path)
