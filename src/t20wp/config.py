"""Fixed choices, made before looking at the test seasons."""

from __future__ import annotations

from datetime import date

# Data snapshot: men's T20 matches on Cricsheet dated on or before this day.
CUTOFF = date(2026, 11, 25)

# Time split by match date. The model never sees a later season than the one it is scored on.
TRAIN_END = date(2022, 12, 31)      # fit on everything up to here
VALID_YEAR = 2023                   # choose settings and fit recalibration here
TEST_START = date(2024, 1, 1)       # scored once, at the end, on 2024 onwards

CRICSHEET_URLS = ["https://cricsheet.org/downloads/all_json.zip"]

# Wicket kinds that do not cost the batting side a wicket.
NOT_A_WICKET = {"retired hurt", "retired not out"}

# A narrower slice for the player analysis and for a second view of calibration: the main men's
# franchise leagues, and T20 internationals between full members (Afghanistan matches are
# withheld by Cricsheet, so it does not appear).
MAJOR_LEAGUES = (
    "Indian Premier League", "Big Bash League", "Pakistan Super League", "Caribbean Premier League",
    "T20 Blast", "Vitality Blast", "NatWest T20 Blast", "SA20", "International League T20",
    "Major League Cricket", "Bangladesh Premier League", "Lanka Premier League",
)
FULL_MEMBERS = (
    "Australia", "Bangladesh", "England", "India", "Ireland", "New Zealand", "Pakistan",
    "South Africa", "Sri Lanka", "West Indies", "Zimbabwe",
)

# Player analysis: predict a player's rate in season Y from the seasons before it.
PLAYER_TARGET_YEARS = (2023, 2024, 2025)
PLAYER_PRIOR_YEARS = 3          # look back this many calendar years
PLAYER_MIN_TARGET_BALLS = 60    # a season rate is only scored when it rests on this many balls

SEED = 20261128
