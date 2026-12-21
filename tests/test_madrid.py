import numpy as np
import pandas as pd
import pytest

from data.madrid import read_intensity, year_grid

COLUMNS = ["sensor_id", "entry_date", "traffic_intensity", "sensor_occupancy", "avg_speed", "read_error", "is_interpolated"]
START = pd.Timestamp("2024-01-01")
DAY = 96


def write_csv(path, rows):
    pd.DataFrame(rows, columns=COLUMNS).to_csv(path, index=False)


def test_year_grid_of_a_leap_year():
    assert year_grid(2024) == (START, 366 * DAY)


def test_cells_units_and_filled_marks(tmp_path):
    times = pd.date_range(START, periods=DAY, freq="15min").strftime("%Y-%m-%d %H:%M:%S")
    rows = [[7, t, 400, 1, 50, "N", 100 if i == 1 else 0] for i, t in enumerate(times)]
    rows.append([9, times[5], 40, 1, 50, "N", 11])
    write_csv(tmp_path / "t.csv", rows)
    values, filled = read_intensity(tmp_path / "t.csv", [7, 9], START, DAY)
    assert values.shape == (DAY, 2)
    assert values[0, 0] == 100 and values[5, 1] == 10 and np.isnan(values[0, 1])
    assert filled[1, 0] and not filled[0, 0] and not filled[5, 1]


def test_a_step_with_no_row_is_refused(tmp_path):
    write_csv(tmp_path / "t.csv", [[7, "2024-01-01 00:00:00", 400, 1, 50, "N", 0]])
    with pytest.raises(ValueError, match="no row"):
        read_intensity(tmp_path / "t.csv", [7], START, DAY)


def test_two_rows_for_one_cell_are_refused(tmp_path):
    write_csv(tmp_path / "t.csv", [[7, "2024-01-01 00:00:00", 400, 1, 50, "N", 0]] * 2)
    with pytest.raises(ValueError, match="two rows"):
        read_intensity(tmp_path / "t.csv", [7], START, DAY)
