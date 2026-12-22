import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter, NullLocator

DATASETS = {
    "pems08": ("PEMS08", "170 sensors, 5 min", 5),
    "chengdu": ("CD-DIDI", "524 segments, 10 min", 10),
    "sd": ("LargeST-SD", "716 sensors, 15 min", 15),
}
HAND, SEARCH, SHARED, NAIVE = "#257de0", "#f47230", "#00a37f", "#6b7280"
METHODS = {
    "stid": ("STID", HAND, "o"),
    "gwnet": ("Graph WaveNet", HAND, "s"),
    "staeformer": ("STAEformer", HAND, "D"),
    "autostf": ("AutoSTF", SEARCH, "^"),
    "autoctspp": ("AutoCTS++", SEARCH, "P"),
    "random_search": ("Random search", SEARCH, "X"),
    "chronos2": ("Chronos-2", SHARED, "*"),
    "flexst": ("FlexST", SHARED, "h"),
    "historical_average": ("Historical average", NAIVE, "d"),
}
FEW_SHOT_DAYS = 7
OFF_SCALE = ("flexst", "historical_average")
# Hours before the city: (central, low, high); a measured value has no range.
PRETRAINING = {
    "flexst": (13806 / 3600, None, None),
    "autoctspp": (300, 100, 1000),
    "chronos2": (144, 62, 504),
}
ZERO_BELOW, ZERO_AT, X_LIMITS = 1e-3, 1.3e-3, (7e-4, 3e3)
WIDTH = 7.16


def style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "grid.linewidth": 0.4,
        "grid.color": "#d9dce1",
        "axes.axisbelow": True,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    })


def rows_of(summary, dataset):
    part = summary[summary["dataset"] == dataset]
    rows = {}
    for method in METHODS:
        of_method = part[part["method"] == method]
        if method == "flexst":
            of_method = of_method[of_method["budget_days"] == FEW_SHOT_DAYS]
        else:
            of_method = of_method[of_method["budget_days"].isna()]
        if len(of_method) == 1:
            rows[method] = of_method.iloc[0]
    return rows


def hours_at_city(row):
    return row["one_model_seconds"] / 3600


def hours_of_year(row, step_minutes):
    forecasts = 365 * 24 * 60 / step_minutes
    return row["ms_per_forecast"] * forecasts / 3.6e6


def place(hours):
    return ZERO_AT if hours < ZERO_BELOW else hours


def error_limits(rows):
    inside = [row for method, row in rows.items() if method not in OFF_SCALE]
    low = min(row["mae_mean"] - (row["mae_std"] if pd.notna(row["mae_std"]) else 0) for row in inside)
    high = max(row["mae_mean"] + (row["mae_std"] if pd.notna(row["mae_std"]) else 0) for row in inside)
    span = high - low
    cut = high + 0.08 * span
    return low - 0.08 * span, cut, cut + 0.20 * span


def cost_panel(ax, rows, step_minutes, with_year):
    bottom, cut, top = error_limits(rows)
    pinned_at = (cut + top) / 2
    ax.axvspan(X_LIMITS[0], 2.2e-3, color="#eef0f3", lw=0)
    ax.axhspan(cut, top, color="#eef0f3", lw=0)
    for method, row in rows.items():
        label, colour, marker = METHODS[method]
        hours = hours_at_city(row) + (hours_of_year(row, step_minutes) if with_year else 0)
        x = place(hours)
        size = 7.5 if marker == "*" else 5
        pinned = row["mae_mean"] > cut
        y = pinned_at if pinned else row["mae_mean"]
        if with_year and method in PRETRAINING:
            central, low, high = PRETRAINING[method]
            measured = low is None
            ax.plot([x, hours + central], [y, y], color=colour, lw=0.8,
                    ls="-" if measured else (0, (2, 1.5)), zorder=2)
            if not measured:
                ax.plot([hours + low, hours + high], [y, y], color=colour, lw=0.8, marker="|",
                        ms=5, mew=0.8, zorder=2)
            ax.plot(hours + central, y, marker=marker, ms=size * (0.7 if measured else 1),
                    mfc=colour if measured else "white", mec=colour, mew=0.8, ls="none", zorder=3)
        if pinned:
            ax.plot(x, y, marker=marker, ms=size, mfc=colour, mec="white", mew=0.5, ls="none", zorder=4)
            beside = x > ZERO_AT and not (with_year and method in PRETRAINING)
            ax.annotate(format(row["mae_mean"], ".4g"), (x, y), xytext=(5, 0) if beside else (-3, -6.5),
                        textcoords="offset points", fontsize=6, color="#374151", ha="left", va="center")
            continue
        spread = row["mae_std"] if pd.notna(row["mae_std"]) else None
        ax.errorbar(x, y, yerr=spread, color=colour, marker=marker, ms=size, mfc=colour, mec="white",
                    mew=0.5, elinewidth=0.7, capsize=1.5, capthick=0.7, ls="none", zorder=4)
    ax.set_xscale("log")
    ax.set_xlim(*X_LIMITS)
    ax.set_ylim(bottom, top)
    ax.xaxis.set_major_locator(FixedLocator([ZERO_AT, 1e-2, 1e-1, 1, 10, 100, 1000]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: "0" if value < ZERO_BELOW * 2 else format(value, "g")))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([tick for tick in ax.get_yticks() if bottom <= tick <= cut])
    ax.grid(True, axis="both")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def cost_figure(summary, out, kind):
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.7), sharex=True)
    for column, (dataset, (name, detail, step_minutes)) in enumerate(DATASETS.items()):
        rows = rows_of(summary, dataset)
        for line, with_year in enumerate((False, True)):
            cost_panel(axes[line, column], rows, step_minutes, with_year)
        axes[0, column].set_title(name + " (" + detail + ")")
        axes[0, column].tick_params(labelbottom=True)
    axes[0, 0].set_ylabel("Test MAE")
    axes[1, 0].set_ylabel("Test MAE")
    axes[0, 1].set_xlabel("(a) GPU-hours at the city: search and training")
    axes[1, 1].set_xlabel("(b) GPU-hours: search, training, pre-training and one year of inference")
    handles = [Line2D([], [], color=colour, marker=marker, ms=7 if marker == "*" else 5, mec="white", mew=0.5,
                      ls="none", label=label) for label, colour, marker in METHODS.values()]
    handles.append(Line2D([], [], color="#374151", marker="o", ms=3.5, lw=0.8, label="With the pre-training, measured"))
    handles.append(Line2D([], [], color="#374151", marker="o", ms=5, mfc="white", mew=0.8, lw=0.8,
                          ls=(0, (2, 1.5)), label="With the pre-training, estimated"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, columnspacing=1.4, handletextpad=0.5)
    fig.tight_layout(rect=(0, 0.105, 1, 1), h_pad=1.0, w_pad=1.0)
    fig.savefig(out / ("cost-against-error." + kind))
    plt.close(fig)


def days_figure(summary, budget, out, kind):
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.75))
    for ax, (dataset, (name, detail, _)) in zip(axes, DATASETS.items()):
        part = budget[budget["dataset"] == dataset]
        trained = part[part["method"] == "stid"].sort_values("days")
        fine = part[(part["method"] == "stid_finestop") & (part["budget"] != "full")].sort_values("days")
        few_shot = part[part["method"] == "flexst"].sort_values("days")
        rows = rows_of(summary, dataset)
        full_days = trained["days"].max()
        ax.axhline(rows["historical_average"]["mae_mean"], color=NAIVE, lw=0.9, ls=(0, (1, 1.5)), zorder=1)
        ax.axhline(rows["chronos2"]["mae_mean"], color=SHARED, lw=0.9, ls=(0, (5, 1.5, 1, 1.5)), zorder=1)
        ax.plot(fine["days"], fine["mae_mean"], color=HAND, lw=0.7, ls=(0, (1, 1.2)), marker="x", ms=3.5,
                mew=0.7, alpha=0.8, zorder=2)
        ax.errorbar(few_shot["days"], few_shot["mae_mean"], yerr=few_shot["mae_std"], color=SHARED, lw=1.0,
                    ls=(0, (4, 1.5)), marker="h", ms=4.5, mfc="white", mew=0.8, elinewidth=0.7, capsize=1.5, zorder=3)
        ax.errorbar(trained["days"], trained["mae_mean"], yerr=trained["mae_std"], color=HAND, lw=1.1,
                    marker="o", ms=4, mec="white", mew=0.5, elinewidth=0.7, capsize=1.5, zorder=4)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.8, full_days * 1.25)
        ticks = [1, 2, 4, 7, 14, 30, full_days]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: format(value, ".0f")))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 1.5, 2, 2.5, 3, 4, 5, 7)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: format(value, "g")))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(True, axis="both")
        ax.set_title(name + " (" + detail + ")")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Test MAE")
    axes[1].set_xlabel("Days of data at the city (the last point is the full training part)")
    handles = [
        Line2D([], [], color=HAND, lw=1.1, marker="o", ms=4, mec="white", mew=0.5, label="STID, trained on the budget"),
        Line2D([], [], color=HAND, lw=0.7, ls=(0, (1, 1.2)), marker="x", ms=3.5, mew=0.7,
               label="STID, finer grid of the stop rule"),
        Line2D([], [], color=SHARED, lw=1.0, ls=(0, (4, 1.5)), marker="h", ms=4.5, mfc="white", mew=0.8,
               label="FlexST, fit on the budget"),
        Line2D([], [], color=SHARED, lw=0.9, ls=(0, (5, 1.5, 1, 1.5)), label="Chronos-2"),
        Line2D([], [], color=NAIVE, lw=0.9, ls=(0, (1, 1.5)), label="Historical average"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, columnspacing=1.2, handletextpad=0.5,
               handlelength=2.6)
    fig.tight_layout(rect=(0, 0.075, 1, 1), w_pad=1.0)
    fig.savefig(out / ("error-against-days." + kind))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("figures"))
    parser.add_argument("--format", default="png", choices=("png", "pdf"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    style()
    summary = pd.read_csv(args.results / "summary.csv")
    budget = pd.read_csv(args.results / "budget.csv", dtype={"budget": str})
    cost_figure(summary, args.out, args.format)
    days_figure(summary, budget, args.out, args.format)


if __name__ == "__main__":
    main()
