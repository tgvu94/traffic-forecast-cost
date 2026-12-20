"""Collects the score and the cost of every run into results/runs.csv and results/summary.csv."""
import csv
import json
import os
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import data  # noqa: E402

OUT = Path(os.environ["TFC_OUT"])
SELECTION_STEPS = {"training", "validation", "fit"}
SEARCH_STEPS = {"search", "task_feature", "ranking"}


def test_windows(dataset, cache={}):
    if dataset not in cache:
        cache[dataset] = len(data.split_windows(len(data.Dataset(dataset).values()))["test"])
    return cache[dataset]


def read_runs():
    runs = []
    for score_file in sorted(OUT.glob("*/*/*/score.json")):
        folder = score_file.parent
        dataset, method, tag = folder.parts[-3:]
        if re.search(r"_e\d+$", tag):
            continue
        score = json.loads(score_file.read_text())
        run = json.loads((folder / "run.json").read_text())
        seconds = {}
        for step in run["steps"]:
            seconds[step["name"]] = seconds.get(step["name"], 0.0) + step["seconds"]
        arch = re.match(r"a(\d)_", tag)
        budget = re.match(r"days(\d+)_", tag)
        test = sum(v for k, v in seconds.items() if k in {"test", "inference"})
        # The AutoCTS++ release tests after every epoch, so its test seconds hold one pass per epoch.
        test_pass = test / run["epochs"] if arch else test
        runs.append({
            "dataset": dataset, "method": method + "".join(f"_{mark}" for mark in ("newlr", "nofit", "finestop") if tag.endswith(mark)), "tag": tag,
            "budget_days": budget.group(1) if budget else "", "arch": arch.group(1) if arch else "", "seed": run["seed"],
            "mae": score["all"]["mae"], "rmse": score["all"]["rmse"], "mape": score["all"]["mape"],
            "mae_step3": score["step3"]["mae"], "mae_step6": score["step6"]["mae"], "mae_step12": score["step12"]["mae"],
            "valid_mae": run.get("valid_mae", ""),
            "search_seconds": sum(v for k, v in seconds.items() if k in SEARCH_STEPS),
            "train_seconds": sum(v for k, v in seconds.items() if k in SELECTION_STEPS),
            "test_seconds": test, "test_pass_seconds": test_pass, "ms_per_forecast": 1000 * test_pass / test_windows(dataset),
            "peak_gpu_mb": run["peak_gpu_mb"], "weights": run["weights"], "train_days": run["train_days"],
            "batch_size": run.get("batch_size", ""), "source": run["source"],
        })
    return runs


def summarize(runs):
    rows = []
    for key in sorted({(r["dataset"], r["method"], r["budget_days"]) for r in runs}, key=lambda k: (k[0], k[1], int(k[2] or 0))):
        group = [r for r in runs if (r["dataset"], r["method"], r["budget_days"]) == key]
        first_seed = [r for r in group if r["seed"] == 0]
        reported, searched = group, 0.0
        if group[0]["arch"]:
            best = min(first_seed, key=lambda r: r["valid_mae"])["arch"]
            reported = [r for r in group if r["arch"] == best]
            searched = sum(r["train_seconds"] for r in first_seed) - reported[0]["train_seconds"]
        maes = [r["mae"] for r in reported]
        one_training = statistics.mean(r["train_seconds"] for r in reported)
        rows.append({
            "dataset": key[0], "method": key[1], "budget_days": key[2], "runs": len(reported), "candidates": len(first_seed) if group[0]["arch"] else "",
            "mae_mean": statistics.mean(maes), "mae_std": statistics.stdev(maes) if len(maes) > 1 else "",
            "rmse_mean": statistics.mean(r["rmse"] for r in reported), "mape_mean": statistics.mean(r["mape"] for r in reported),
            "mae_step12_mean": statistics.mean(r["mae_step12"] for r in reported),
            "candidate_mae_min": min(r["mae"] for r in first_seed) if group[0]["arch"] else "",
            "candidate_mae_max": max(r["mae"] for r in first_seed) if group[0]["arch"] else "",
            "search_seconds": reported[0]["search_seconds"], "other_candidates_seconds": searched, "one_training_seconds": one_training,
            "one_model_seconds": reported[0]["search_seconds"] + searched + one_training,
            "test_seconds": statistics.mean(r["test_seconds"] for r in reported),
            "test_pass_seconds": statistics.mean(r["test_pass_seconds"] for r in reported),
            "ms_per_forecast": statistics.mean(r["ms_per_forecast"] for r in reported),
            "peak_gpu_mb": max(r["peak_gpu_mb"] for r in group), "weights": reported[0]["weights"], "train_days": reported[0]["train_days"],
        })
    return rows


def write(name, rows):
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / name, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    runs = read_runs()
    write("runs.csv", runs)
    write("summary.csv", summarize(runs))
    print(len(runs), "runs")
