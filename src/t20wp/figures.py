"""Figures for the README, drawn from results.json and the fitted model."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from .features import FEATURES, chase_states  # noqa: E402

INK, MUTED, GRID = "#1F2937", "#6B7280", "#E5E7EB"
COLORS = {"Gradient boosting, monotone constraints": "#1F3864", "Logistic regression": "#C2410C",
          "Target only (before the chase starts)": "#9CA3AF"}


def _style():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Inter", "DejaVu Sans"],
                         "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "figure.dpi": 150})


def reliability(result: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--", label="Perfect calibration")
    for name, pts in result["reliability"].items():
        p = [r["predicted"] for r in pts]
        o = [r["observed"] for r in pts]
        s = [max(8, r["n"] / 400) for r in pts]
        ax.plot(p, o, color=COLORS.get(name, INK), lw=1.6, label=name)
        ax.scatter(p, o, s=s, color=COLORS.get(name, INK), alpha=0.85, zorder=3)
    d0, d1 = result["states"]["test_dates"]
    ax.set(xlabel="Predicted chance the chasing side wins", ylabel="How often it actually won",
           xlim=(0, 1), ylim=(0, 1))
    ax.set_title(f"Calibration on unseen seasons ({d0[:4]} to {d1[:4]})", loc="left", fontsize=11, color=INK,
                 fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.text(0.99, 0.02, "Marker size: number of states", transform=ax.transAxes, ha="right", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def worm(matches: pl.DataFrame, balls: pl.DataFrame, model, path: Path) -> dict | None:
    """The chasing side's probability ball by ball, for one memorable test-period match."""
    cand = matches.filter(pl.col("reason").is_null() & (pl.col("date") == pl.date(2024, 6, 29))
                          & pl.col("event").str.contains("World Cup", literal=True))
    if cand.height == 0:
        return None
    m = cand.row(0, named=True)
    s = chase_states(cand, balls).sort("seq")
    p = model.predict(s.select(FEATURES).to_numpy().astype(float))
    b = balls.filter((pl.col("match_id") == m["match_id"]) & (pl.col("innings") == 2)).sort("seq")
    legal_cum = b["legal"].cast(pl.Int32).cum_sum().to_numpy()
    seq_to_ball = dict(zip(b["seq"].to_list(), legal_cum - b["legal"].cast(pl.Int32).to_numpy(), strict=True))
    x = np.array([seq_to_ball[q] for q in s["seq"].to_list()]) / 6
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    ax.plot(x, p, color=COLORS["Gradient boosting, monotone constraints"], lw=1.8)
    wk = b.filter(pl.col("wicket"))
    for q in wk["seq"].to_list():
        ax.axvline(seq_to_ball[q] / 6, color="#B91C1C", lw=0.8, alpha=0.5)
    ax.axhline(0.5, color=MUTED, lw=0.8, ls="--")
    ax.set(ylim=(0, 1), xlim=(0, 20), xlabel="Overs into the chase", ylabel=f"Chance {m['chasing']} win")
    ax.set_title(f"{m['event']}, {m['date']}: {m['chasing']} chasing {m['target_runs']} against {m['bat_first']}",
                 loc="left", fontsize=10.5, color=INK, fontweight="bold")
    ax.text(0.01, 0.04, "Red lines: wickets", transform=ax.transAxes, fontsize=8, color="#B91C1C")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    peak = int(np.argmax(p))
    st = s.row(peak, named=True)
    return {"match_id": m["match_id"], "chasing": m["chasing"], "target": m["target_runs"],
            "chase_won": m["chase_won"], "peak_p": float(p[peak]),
            "peak_state": {k: st[k] for k in ("runs_needed", "balls_left", "wickets_left")}}


def players(result: dict, path: Path) -> None:
    order = ["under 100 balls", "100 to 499 balls", "500 balls or more"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
    titles = {"batting_runs_per_ball": "Batters: runs per ball", "dismissals_per_ball": "Batters: dismissals per ball",
              "bowling_runs_per_ball": "Bowlers: runs conceded per ball"}
    for ax, (key, title) in zip(axes, titles.items(), strict=True):
        bands = result["players"][key]["by_prior_balls"]
        present = [b for b in order if b in bands]
        xs = np.arange(len(present))
        raw = [bands[b]["raw"] / bands[b]["average"] for b in present]
        shr = [bands[b]["shrunk"] / bands[b]["average"] for b in present]
        ax.bar(xs - 0.18, raw, width=0.36, color="#C2410C", label="Own past rate")
        ax.bar(xs + 0.18, shr, width=0.36, color="#1F3864", label="Shrunk towards the average")
        ax.axhline(1, color=MUTED, lw=0.8, ls="--")
        labels = {"under 100 balls": "<100", "100 to 499 balls": "100-499", "500 balls or more": "500+"}
        ax.set_xticks(xs, [labels[b] for b in present])
        ax.set_title(title, loc="left", fontsize=10, color=INK, fontweight="bold")
        ax.set_xlabel("Balls in the previous three seasons")
    axes[0].set_ylabel("Error vs. predicting the average\n(1 = no better)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def make_all(result: dict, matches, balls, model, figures: Path) -> None:
    figures.mkdir(parents=True, exist_ok=True)
    _style()
    reliability(result, figures / "01_calibration.png")
    result["worm"] = worm(matches, balls, model, figures / "02_match_worm.png")
    players(result, figures / "03_player_shrinkage.png")
