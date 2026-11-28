# Data licence and attribution

The match data in `data/snapshot/` is derived from **[Cricsheet](https://cricsheet.org)**, whose JSON and CSV
match data is released under the **Open Data Commons Attribution License, version 1.0**
(<https://opendatacommons.org/licenses/by/1.0/>). Any public use of the dataset must attribute it.

> Ball-by-ball data: Cricsheet (cricsheet.org), Open Data Commons Attribution License 1.0.

Changes made here: men's T20 matches dated on or before the cutoff in `src/t20wp/config.py` were selected
from Cricsheet's all-matches JSON download and reshaped into two Parquet tables (one row per match, one row
per delivery). `manifest.csv` lists every selected match with the SHA-256 of its original JSON file, and
`source.json` records the download time and the checksum of the zip it came from.

The code in this repository is under the MIT licence (`LICENSE`); that licence does not cover the data.
