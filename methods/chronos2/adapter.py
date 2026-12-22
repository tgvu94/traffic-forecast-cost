import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch

from core import data, schema, timer

MODEL = "amazon/chronos-2"
CONTEXT_DAYS = 7


def run_tag(context_days, limit_windows):
    tag = "zeroshot" if context_days == CONTEXT_DAYS else f"zeroshot_context{context_days}d"
    return tag if not limit_windows else f"{tag}_first{limit_windows}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--context-days", type=int, default=CONTEXT_DAYS)
    parser.add_argument("--windows-per-forward", type=int, default=2)
    parser.add_argument("--limit-windows", type=int, default=None)
    args = parser.parse_args()

    from chronos import Chronos2Pipeline

    ds = data.Dataset(args.dataset)
    series = np.array(ds.values(), dtype=np.float32)
    series[np.isclose(series, ds.null_value)] = np.nan
    sensors = series.shape[1]
    context = args.context_days * 1440 // ds.step_minutes
    starts = data.split_windows(len(series))["test"]
    if args.limit_windows:
        starts = starts[:args.limit_windows]

    tag = run_tag(args.context_days, args.limit_windows)
    run_path = schema.run_dir(args.dataset, "chronos2", tag)
    if (run_path / "run.json").exists():
        print("done before:", run_path)
        return
    work = Path(os.environ["TFC_WORK"]) / "chronos2" / args.dataset / tag
    work.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map=device)
    median = pipe.quantiles.index(0.5)
    chunk = max(args.windows_per_forward, 2048 // sensors)

    parts = []
    for first in range(0, len(starts), chunk):
        part = work / f"part_{first:06d}.npy"
        clock = work / f"part_{first:06d}.seconds"
        parts.append((part, clock))
        if part.exists() and clock.exists():
            continue
        rows = starts[first:first + chunk]
        history = rows[:, None] + np.arange(-context, 0)[None]
        # One item per window holds every sensor, so the model reads the sensors of a window together.
        items = series[history].transpose(0, 2, 1)
        begin = time.perf_counter()
        pred = pipe.predict(items, prediction_length=data.OUT_STEPS, batch_size=args.windows_per_forward * sensors)
        if device == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - begin
        forecast = np.stack([p.float().cpu().numpy() for p in pred])[:, :, median, :].transpose(0, 2, 1)
        np.save(part, forecast.astype(np.float32))
        clock.write_text(str(seconds))

    pred = np.concatenate([np.load(p) for p, _ in parts])
    seconds = sum(float(c.read_text()) for _, c in parts)
    schema.write_forecast(run_path, pred, starts)
    schema.write_run(
        run_path, method="chronos2", dataset=args.dataset, seed=None,
        steps=[{"name": "inference", "seconds": seconds}],
        peak_gpu_mb=timer.peak_gpu_mb(), weights=sum(p.numel() for p in pipe.model.parameters()),
        source=f"{MODEL}, chronos-forecasting 2.3.2", data_sha1=ds.fingerprint(), train_days=0.0,
        context_steps=int(context), windows_per_forward=args.windows_per_forward,
    )
    print("exported:", run_path)


if __name__ == "__main__":
    main()
