import json
import os
import time

import numpy as np
import torch

from basicts.runners import SimpleTimeSeriesForecastingRunner


class CostRunner(SimpleTimeSeriesForecastingRunner):
    """Records the seconds of each epoch in a file, so that a run that continues from a checkpoint keeps its total."""

    def _cost_path(self):
        return os.path.join(self.ckpt_save_dir, "cost.json")

    def _load_cost(self):
        if os.path.exists(self._cost_path()):
            with open(self._cost_path()) as f:
                return json.load(f)
        return {"epochs": [], "peak_gpu_mb": 0.0}

    def _save_cost(self, cost):
        if torch.cuda.is_available():
            cost["peak_gpu_mb"] = max(cost["peak_gpu_mb"], torch.cuda.max_memory_allocated() / 2 ** 20)
        with open(self._cost_path(), "w") as f:
            json.dump(cost, f)

    @staticmethod
    def _now():
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter()

    def on_epoch_start(self, epoch):
        super().on_epoch_start(epoch)
        self._epoch_start = self._now()

    def on_epoch_end(self, epoch):
        train_end = self._now()
        super().on_epoch_end(epoch)
        cost = self._load_cost()
        cost["epochs"] = [e for e in cost["epochs"] if e["epoch"] < epoch]
        cost["epochs"].append({"epoch": epoch, "train": train_end - self._epoch_start, "validation": self._now() - train_end})
        self._save_cost(cost)

    # The release writes a short last batch at a wrong offset, so the forecast is collected here.
    def _save_test_results(self, batch_idx, batch_data):
        if batch_idx == 0:
            self._forecast_parts = []
        self._forecast_parts.append(batch_data["prediction"][..., 0])

    def on_training_end(self, cfg, train_epoch=None):
        start = self._now()
        super().on_training_end(cfg, train_epoch)
        cost = self._load_cost()
        cost["test"] = self._now() - start
        cost["weights"] = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        cost["forecast"] = os.path.join(self.ckpt_save_dir, "forecast.npy")
        np.save(cost["forecast"], np.concatenate(self._forecast_parts))
        self._save_cost(cost)
        with open(cfg["TFC_COST_COPY"], "w") as f:
            json.dump(cost, f)
