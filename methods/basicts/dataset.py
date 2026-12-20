import numpy as np

from basicts.data import TimeSeriesForecastingDataset
from core import data


class WindowSplitDataset(TimeSeriesForecastingDataset):
    """BasicTS splits the time steps; the shared protocol splits the windows. This class gives the windows of the protocol."""

    def __init__(self, *args, budget_days=None, budget_checks=1, **kwargs):
        self.budget_days = budget_days
        self.budget_checks = budget_checks
        self.epoch_windows = None
        super().__init__(*args, **kwargs)

    def _load_data(self):
        array = np.memmap(self.data_file_path, dtype="float32", mode="r", shape=tuple(self.description["shape"]))
        parts = data.split_windows(len(array))
        if self.budget_days is not None and self.mode != "test":
            budget = data.budget_windows(len(array), self.budget_days, self.description["frequency (minutes)"])
            if self.mode == "train":
                self.epoch_windows = -(-len(parts["train"]) // self.budget_checks)
            parts = budget
        starts = parts[self.mode]
        return array[starts[0] - self.input_len:starts[-1] + self.output_len].copy()

    # A budget repeats its windows, so that budget_checks epochs have the gradient steps of an epoch on the full training part.
    def __len__(self):
        return self.epoch_windows or super().__len__()

    def __getitem__(self, index):
        return super().__getitem__(index % super().__len__())
