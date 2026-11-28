"""Chase states: the position before every delivery of a completed 20-over chase."""

from __future__ import annotations

import polars as pl

from .config import FULL_MEMBERS, MAJOR_LEAGUES

FEATURES = ["runs_needed", "balls_left", "wickets_left", "target", "req_rate", "international"]
# +1: more is better for the chasing side; -1: more is worse; 0: no constraint.
MONOTONE = {"runs_needed": -1, "balls_left": 1, "wickets_left": 1, "target": 0, "req_rate": -1, "international": 0}


def is_major() -> pl.Expr:
    league = pl.any_horizontal([pl.col("event").str.contains(name, literal=True) for name in MAJOR_LEAGUES])
    full = pl.col("team1").is_in(list(FULL_MEMBERS)) & pl.col("team2").is_in(list(FULL_MEMBERS))
    return pl.when(pl.col("team_type") == "club").then(league.fill_null(False)).otherwise(full)


def chase_states(matches: pl.DataFrame, balls: pl.DataFrame) -> pl.DataFrame:
    """One row per second-innings delivery of a usable match, describing the state just before it.

    Only live states are kept: runs still needed, and balls and wickets left. The label is whether
    the chasing side went on to win.
    """
    usable = (matches.filter(pl.col("reason").is_null()).with_columns(major=is_major())
              .with_columns(group=competition_group())
              .select("match_id", "date", "year", "target", "chase_won", "team_type", "major", "group"))
    b = (balls.filter(pl.col("innings") == 2).join(usable, on="match_id", how="inner").sort(["match_id", "seq"])
         .with_columns(
             runs_before=pl.col("runs_total").cum_sum().over("match_id") - pl.col("runs_total"),
             legal_before=pl.col("legal").cast(pl.Int32).cum_sum().over("match_id") - pl.col("legal").cast(pl.Int32),
             wkts_before=pl.col("wicket").cast(pl.Int32).cum_sum().over("match_id") - pl.col("wicket").cast(pl.Int32),
         ))
    s = b.select(
        "match_id", "date", "year", "major", "group", "seq", "over",
        runs_needed=(pl.col("target") - pl.col("runs_before")).cast(pl.Int32),
        balls_left=(120 - pl.col("legal_before")).cast(pl.Int32),
        wickets_left=(10 - pl.col("wkts_before")).cast(pl.Int32),
        target=pl.col("target").cast(pl.Int32),
        international=(pl.col("team_type") == "international").cast(pl.Int8),
        y=pl.col("chase_won").cast(pl.Int8),
    ).filter((pl.col("runs_needed") > 0) & (pl.col("balls_left") > 0) & (pl.col("wickets_left") > 0))
    return s.with_columns(req_rate=(pl.col("runs_needed") * 6 / pl.col("balls_left")).cast(pl.Float64))


def phase(over: pl.Expr) -> pl.Expr:
    return pl.when(over < 6).then(pl.lit("powerplay (overs 1-6)")).when(over < 15).then(
        pl.lit("middle (overs 7-15)")).otherwise(pl.lit("death (overs 16-20)"))


def competition_group() -> pl.Expr:
    """A coarse grouping for the drift breakdown (needs event, team_type and major)."""
    return (pl.when(pl.col("event").str.contains("Indian Premier League", literal=True)).then(pl.lit("IPL"))
            .when((pl.col("team_type") == "club") & pl.col("major")).then(pl.lit("Other major leagues"))
            .when((pl.col("team_type") == "international") & pl.col("major"))
            .then(pl.lit("Internationals, full members"))
            .when(pl.col("team_type") == "international").then(pl.lit("Internationals, other"))
            .otherwise(pl.lit("Other club competitions")))
