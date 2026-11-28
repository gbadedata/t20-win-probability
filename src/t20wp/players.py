"""Player rates: does shrinking a small sample towards the average predict next season better?

For each target year Y, a player's rate over the previous PLAYER_PRIOR_YEARS years is used to
predict his rate in Y. Three predictions are compared, scored on players with at least
PLAYER_MIN_TARGET_BALLS balls in Y and weighted by those balls:

- the average of all players (ignores the player),
- the player's own past rate (raw),
- the past rate shrunk towards the average by n / (n + k), with k estimated from the prior years
  alone (empirical Bayes, method of moments).

Rates: batters' runs per ball faced and dismissals per ball faced; bowlers' runs conceded per legal
ball (byes and leg byes are not charged to the bowler).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from .config import PLAYER_MIN_TARGET_BALLS, PLAYER_PRIOR_YEARS, PLAYER_TARGET_YEARS


def player_balls(matches: pl.DataFrame, balls: pl.DataFrame, major_only: pl.Expr) -> pl.DataFrame:
    keep = matches.filter(major_only).select("match_id", "year")
    return balls.join(keep, on="match_id", how="inner")


def rates(b: pl.DataFrame) -> dict[str, pl.DataFrame]:
    faced = b.filter(pl.col("wides") == 0)  # a wide is not a ball faced; a no-ball is
    bat = faced.group_by("batter_id", "year").agg(
        n=pl.len(), runs=pl.col("runs_batter").sum(),
        outs=(pl.col("wicket") & (pl.col("player_out") == pl.col("batter"))).sum())
    bowl = b.filter(pl.col("legal")).group_by("bowler_id", "year").agg(n=pl.len()).join(
        b.group_by("bowler_id", "year").agg(
            runs=(pl.col("runs_batter") + pl.col("wides") + pl.col("noballs")).sum()),
        on=["bowler_id", "year"], how="left")
    return {
        "batting_runs_per_ball": bat.rename({"batter_id": "player"}).select("player", "year", "n", x="runs"),
        "dismissals_per_ball": bat.rename({"batter_id": "player"}).select("player", "year", "n", x="outs"),
        "bowling_runs_per_ball": bowl.rename({"bowler_id": "player"}).select("player", "year", "n", x="runs"),
    }


def _shrinkage_k(n: np.ndarray, x: np.ndarray, per_ball_var: float) -> tuple[float, float, float]:
    """Population mean, between-player variance tau2 and k = per-ball variance / tau2."""
    r = x / n
    mu = x.sum() / n.sum()
    var_between = np.average((r - mu) ** 2, weights=n) - per_ball_var * len(n) / n.sum()
    tau2 = max(var_between, 1e-9)
    return mu, tau2, per_ball_var / tau2


def evaluate(table: pl.DataFrame, per_ball_var: float | None, years=PLAYER_TARGET_YEARS) -> dict:
    """per_ball_var: variance of one ball's outcome (runs), or None for a 0/1 outcome, where it is mu(1-mu)."""
    out = {"years": {}, "by_prior_balls": {}}
    rows = []
    for y in years:
        prior = table.filter((pl.col("year") < y) & (pl.col("year") >= y - PLAYER_PRIOR_YEARS)).group_by(
            "player").agg(pl.col("n").sum(), pl.col("x").sum())
        target = table.filter(pl.col("year") == y).filter(pl.col("n") >= PLAYER_MIN_TARGET_BALLS)
        n, x = prior["n"].to_numpy().astype(float), prior["x"].to_numpy().astype(float)
        p0 = x.sum() / n.sum()
        var = p0 * (1 - p0) if per_ball_var is None else per_ball_var
        mu, tau2, k = _shrinkage_k(n, x, var)
        j = target.join(prior, on="player", how="inner", suffix="_prior")
        nt, rt = j["n"].to_numpy().astype(float), (j["x"] / j["n"]).to_numpy()
        npr, rpr = j["n_prior"].to_numpy().astype(float), (j["x_prior"] / j["n_prior"]).to_numpy()
        preds = {"average": np.full_like(rt, mu), "raw": rpr, "shrunk": (npr * rpr + k * mu) / (npr + k)}
        mse = {m: float(np.average((p - rt) ** 2, weights=nt)) for m, p in preds.items()}
        out["years"][y] = {"players": len(j), "mu": mu, "tau2": tau2, "k_balls": k, "weighted_mse": mse}
        rows.append(pl.DataFrame({"prior_balls": npr, "w": nt, **{f"se_{m}": (p - rt) ** 2 for m, p in preds.items()}}))
    allr = pl.concat(rows).with_columns(
        band=pl.when(pl.col("prior_balls") < 100).then(pl.lit("under 100 balls"))
        .when(pl.col("prior_balls") < 500).then(pl.lit("100 to 499 balls")).otherwise(pl.lit("500 balls or more")))
    for band, g in allr.group_by("band"):
        w = g["w"].to_numpy()
        out["by_prior_balls"][band[0]] = {
            "players": g.height,
            **{m: float(np.average(g[f"se_{m}"].to_numpy(), weights=w)) for m in ("average", "raw", "shrunk")}}
    w = allr["w"].to_numpy()
    out["overall"] = {m: float(np.average(allr[f"se_{m}"].to_numpy(), weights=w)) for m in ("average", "raw", "shrunk")}
    out["overall"]["players_seasons"] = allr.height
    out["overall"]["shrunk_vs_raw_change"] = out["overall"]["shrunk"] / out["overall"]["raw"] - 1
    return out


def per_ball_variance(b: pl.DataFrame, value: pl.Expr, filt: pl.Expr) -> float:
    """Variance of the per-ball outcome across balls before the first target year (no look-ahead)."""
    v = b.filter(filt & (pl.col("year") < min(PLAYER_TARGET_YEARS))).select(value.alias("v"))["v"].to_numpy()
    return float(np.var(v.astype(float)))
