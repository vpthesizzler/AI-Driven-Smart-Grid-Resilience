# Dataset

This project uses the Open Power System Data (OPSD) time-series dataset.

Dataset:
time_series_60min_singleindex.csv

The dataset contains hourly electricity system measurements including:

- Electricity demand (load)
- Wind generation
- Solar generation
- Day-ahead electricity prices
- Timestamp information

The dataset is publicly available from:

https://open-power-system-data.org/

Due to file size considerations, the raw dataset is not included in this repository.

To reproduce the experiments:

1. Download the OPSD time-series dataset.
2. Place the file:

time_series_60min_singleindex.csv

inside this folder:

data/

3. Run:

src/smart_grid_resilience.py

