import numpy as np

from basicts.data import TimeSeriesForecastingDataset
from core import data


class WindowSplitDataset(TimeSeriesForecastingDataset):
    """BasicTS splits the time steps; the shared protocol splits the windows. This class gives the windows of the protocol."""

    def _load_data(self):
        array = np.memmap(self.data_file_path, dtype="float32", mode="r", shape=tuple(self.description["shape"]))
        starts = data.split_windows(len(array))[self.mode]
        return array[starts[0] - self.input_len:starts[-1] + self.output_len].copy()
