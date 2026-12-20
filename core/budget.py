"""The error against the days of data, and a check of a learning curve that reads only the budgets of 7 days and less."""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import data  # noqa: E402

PROBE_DAYS = 7
TRAINED = ("stid", "gwnet", "stid_finestop")
FINE = "_finestop"
FROZEN = "chronos2"
LINE = 0.05


def read(name):
    with open(ROOT / "results" / name, newline="") as handle:
        return list(csv.DictReader(handle))


def write(name, rows):
    if not rows:
        return
    with open(ROOT / "results" / name, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def full_days(dataset):
    ds = data.Dataset(dataset)
    last = data.split_windows(len(ds.values()))["valid"][-1] + data.OUT_STEPS
    return last * ds.step_minutes / 1440


def fit_power(days, maes):
    """Least squares of a + b * days ** -c over a grid of c, with a and b not below zero."""
    best = None
    for c in np.arange(0.05, 3.0001, 0.05):
        design = np.stack([np.ones_like(days), days ** -c], axis=1)
        (a, b), *_ = np.linalg.lstsq(design, maes, rcond=None)
        error = float(((design @ np.array([a, b]) - maes) ** 2).sum())
        if a >= 0 and b >= 0 and (best is None or error < best[0]):
            best = (error, a, b, c)
    return best


def fit_log(days, maes):
    design = np.stack([np.ones_like(days), np.log(days)], axis=1)
    (a, b), *_ = np.linalg.lstsq(design, maes, rcond=None)
    return a, b


def side(mae, frozen):
    return "" if frozen is None else ("below" if mae < frozen else "above")


def probe(dataset, method, runs, points, frozen):
    seen = [(float(r["budget_days"]), float(r["mae"])) for r in runs
            if (r["dataset"], r["method"]) == (dataset, method) and r["budget_days"] and float(r["budget_days"]) <= PROBE_DAYS]
    if len({d for d, _ in seen}) < 3:
        return []
    days, maes = (np.array(v) for v in zip(*seen))
    forms = {}
    power = fit_power(days, maes)
    if power is not None:
        forms["power"] = lambda d: power[1] + power[2] * d ** -power[3]
    a, b = fit_log(days, maes)
    forms["log"] = lambda d: a + b * np.log(d)
    rows = []
    for form, predict in forms.items():
        for d, r in points:
            if d <= PROBE_DAYS:
                continue
            measured, predicted = float(r["mae_mean"]), float(predict(d))
            relative = abs(predicted - measured) / measured
            rows.append({
                "dataset": dataset, "method": method, "form": form, "budget": r["budget_days"] or "full", "days": d,
                "measured": measured, "predicted": predicted, "relative_error": relative, "inside_line": int(relative <= LINE),
                "side_measured": side(measured, frozen), "side_predicted": side(predicted, frozen),
                "same_side": "" if frozen is None else int(side(measured, frozen) == side(predicted, frozen)),
            })
    return rows


def main():
    summary, runs = read("summary.csv"), read("runs.csv")
    curve_rows, probe_rows = [], []
    for dataset in sorted({r["dataset"] for r in summary}):
        frozen = next((float(r["mae_mean"]) for r in summary if (r["dataset"], r["method"]) == (dataset, FROZEN)), None)
        of_dataset = [r for r in summary if r["dataset"] == dataset]
        for method in sorted({r["method"] for r in of_dataset if r["budget_days"]}):
            budgets = sorted(((float(r["budget_days"]), r) for r in of_dataset if r["method"] == method and r["budget_days"]), key=lambda p: p[0])
            full = next((r for r in of_dataset if r["method"] == method.removesuffix(FINE) and not r["budget_days"]), None)
            points = budgets + ([(full_days(dataset), full)] if full else [])
            for days, r in points:
                mae = float(r["mae_mean"])
                curve_rows.append({
                    "dataset": dataset, "method": method, "budget": r["budget_days"] or "full", "days": days, "runs": r["runs"],
                    "mae_mean": mae, "mae_std": r["mae_std"], "ratio_to_full": mae / float(full["mae_mean"]) if full else "",
                    "frozen_mae": "" if frozen is None else frozen, "side_of_frozen": side(mae, frozen),
                    "training_seconds": r["one_training_seconds"],
                })
            if method in TRAINED and full:
                # The runs with the mark stop at the probe days; the larger budgets are those of the base method.
                base = [(float(r["budget_days"]), r) for r in of_dataset
                        if method.endswith(FINE) and r["method"] == method.removesuffix(FINE) and r["budget_days"] and float(r["budget_days"]) > PROBE_DAYS]
                probe_rows += probe(dataset, method, runs, sorted(points + base, key=lambda point: point[0]), frozen)
    write("budget.csv", curve_rows)
    write("budget_probe.csv", probe_rows)
    print(len(curve_rows), "curve rows,", len(probe_rows), "probe rows")


if __name__ == "__main__":
    main()
