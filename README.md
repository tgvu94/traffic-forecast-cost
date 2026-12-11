# traffic-forecast-cost

The error and the cost of traffic forecasting methods of different classes, under one protocol on one type of GPU.

Each method runs with the code that its authors released. This repository holds no code of a method. It holds the shared protocol, one adapter per method, and the patches that a release needs.

## The protocol

- **Data.** One set of files per dataset. Every method reads these files, through a converter when its release needs a different format.
- **Task.** 12 steps in, 12 steps out.
- **Split.** In time order, 6:2:2 of the windows. The test windows are the same for every method.
- **Hyperparameters.** The values of each release. No tuning.
- **Score.** Each method writes its test forecast to a file. One script (`core/score.py`) gives the masked MAE, RMSE and MAPE of every method. A target that is equal to the null value of the dataset is not scored. The RMSE is the root of the mean squared error over all scored targets.
- **Seeds.** 0, 1 and 2 for every training.
- **Cost.** Three lines per method and dataset: the compute at the city (seconds of each step, peak GPU memory), the compute before the city (pre-training), and the days of data at the city.

## Methods

| Class | Method | Source |
|---|---|---|
| Floor | Historical average | This repository |
| Hand design | Graph WaveNet, STID, STAEformer | BasicTS |
| NAS | AutoCTS++; a random search in its search space | AutoCTS++ release |
| NAS | AutoSTF | AutoSTF release |
| Shared model | Chronos-2, zero-shot | chronos-forecasting |
| Shared model | FlexST, few-shot | FlexST release |

`methods.lock` gives the URL, the commit and the license of each release.

## Datasets

| Name | Sensors | Step | Null value |
|---|---|---|---|
| `pems08` | 170 | 5 min | 0 |
| `sd` (LargeST, year 2019) | 716 | 15 min | 0 |
| `chengdu` | 524 | 10 min | 0 |

The data are not in this repository. A dataset is a folder with `values.npy` (time by sensor), `adj.npy` (sensor by sensor) and `meta.json`.

## Layout

```
core/         shared code: data and split, output files, score, timers
methods/      one folder per method: adapter, configs, patches, requirements
methods.lock  the releases and their commits
third_party/  the releases (not in git; made by setup_third_party.sh)
jobs/         the submit wrapper
results/      scores and costs (small files only)
tests/
```

An adapter has three commands: `prepare` (the shared files to the format of the release, with a check), `run` (the search, the training or the inference of the release) and `export` (the files below).

## Output of one run

- `forecast.npz`: `pred` (window, step, sensor) in the units of the dataset, and `starts` (the first target step of each window).
- `run.json`: the method, the dataset, the seed, the seconds of each step, the peak GPU memory, the count of weights, the commit of the release, the sha1 of the data files and the days of data.
- `score.json`: written by `python -m core.score <run folder>`.

## Setup

```
cp env.example.sh env.local.sh    # then set the paths
git config core.hooksPath hooks
./setup_third_party.sh
python -m pytest tests
```

Outputs go to `$TFC_OUT`, outside the clone. Git refuses a file above 1 MB.
