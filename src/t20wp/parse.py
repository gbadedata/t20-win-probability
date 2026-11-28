"""Cricsheet JSON (format 1.x) to two tables: one row per match, one row per delivery.

Every match is kept in `matches` with a `reason`: null when it can be used for the chase model,
otherwise the first rule it breaks. Nothing is dropped silently.
"""

from __future__ import annotations

import json
import zipfile
from collections.abc import Iterable, Iterator
from pathlib import Path

import polars as pl

from .config import NOT_A_WICKET

# Applied in this order; the first that applies is the match's reason. The snapshot stores facts
# only; these rules run on load (apply_rules), so changing a rule never needs a new download.
REASONS = [
    ("no_result", "Abandoned or no result"),
    ("tie", "Tied in regulation (a super over decided it)"),
    ("rain_rule", "Target revised by a rain rule (DLS or similar)"),
    ("reduced_overs", "Not a full 20-over match"),
    ("not_six_ball_overs", "Overs of other than six balls"),
    ("incomplete", "Fewer than two innings recorded"),
    ("first_innings_cut_short", "No recorded target, and the first innings stopped before 20 overs with wickets left"),
    ("target_mismatch", "Recorded target is not the first-innings total + 1"),
    ("winner_inconsistent", "Recorded winner disagrees with the scores"),
]
REASON_CODES = [r for r, _ in REASONS]

MATCH_SCHEMA = {
    "match_id": pl.String, "date": pl.Date, "year": pl.Int32, "event": pl.String, "team_type": pl.String,
    "team1": pl.String, "team2": pl.String, "venue": pl.String, "overs": pl.Int32, "balls_per_over": pl.Int32,
    "result": pl.String, "method": pl.String, "winner": pl.String,
    "bat_first": pl.String, "chasing": pl.String,
    "inn1_runs": pl.Int32, "inn1_wkts": pl.Int32, "inn1_legal": pl.Int32,
    "target_runs": pl.Int32, "target_overs": pl.Float64,
    "inn2_runs": pl.Int32, "inn2_wkts": pl.Int32, "inn2_legal": pl.Int32,
    "chase_won": pl.Boolean,
}
BALL_SCHEMA = {
    "match_id": pl.String, "innings": pl.Int8, "seq": pl.Int16, "over": pl.Int8, "legal": pl.Boolean,
    "batter": pl.String, "bowler": pl.String, "non_striker": pl.String,
    "batter_id": pl.String, "bowler_id": pl.String,
    "runs_batter": pl.Int16, "runs_extras": pl.Int16, "runs_total": pl.Int16,
    "wides": pl.Int16, "noballs": pl.Int16, "byes": pl.Int16, "legbyes": pl.Int16, "penalty": pl.Int16,
    "wicket": pl.Boolean, "player_out": pl.String, "wicket_kind": pl.String,
}


def is_mens_t20(info: dict) -> bool:
    return info.get("match_type") == "T20" and info.get("gender") == "male"


def _innings_summary(inn: dict) -> tuple[int, int, int]:
    """Runs (with innings-level penalty runs), wickets and legal balls of one innings."""
    runs = wkts = legal = 0
    for over in inn.get("overs", []):
        for d in over.get("deliveries", []):
            runs += d["runs"]["total"]
            ex = d.get("extras", {})
            if not (ex.get("wides") or ex.get("noballs")):
                legal += 1
            wkts += sum(1 for w in d.get("wickets", []) if w.get("kind") not in NOT_A_WICKET)
    pen = inn.get("penalty_runs", {})
    return runs + pen.get("pre", 0) + pen.get("post", 0), wkts, legal


def parse_match(match_id: str, doc: dict) -> tuple[dict, list[dict]]:
    info = doc["info"]
    people = info.get("registry", {}).get("people", {})
    main = [inn for inn in doc.get("innings", []) if not inn.get("super_over")]
    s1 = _innings_summary(main[0]) if len(main) > 0 else (None, None, None)
    s2 = _innings_summary(main[1]) if len(main) > 1 else (None, None, None)
    target = main[1].get("target", {}) if len(main) > 1 else {}
    target_runs, target_overs = target.get("runs"), target.get("overs")
    outcome = info.get("outcome", {})
    teams = info.get("teams", [None, None])
    d0 = info["dates"][0]
    match = {
        "match_id": match_id, "date": d0, "year": int(d0[:4]), "event": info.get("event", {}).get("name"),
        "team_type": info.get("team_type"), "team1": teams[0], "team2": teams[1], "venue": info.get("venue"),
        "overs": info.get("overs"), "balls_per_over": info.get("balls_per_over", 6),
        "result": outcome.get("result"), "method": outcome.get("method"), "winner": outcome.get("winner"),
        "bat_first": main[0]["team"] if main else None, "chasing": main[1]["team"] if len(main) > 1 else None,
        "inn1_runs": s1[0], "inn1_wkts": s1[1], "inn1_legal": s1[2],
        "target_runs": target_runs, "target_overs": float(target_overs) if target_overs is not None else None,
        "inn2_runs": s2[0], "inn2_wkts": s2[1], "inn2_legal": s2[2],
        "chase_won": (outcome.get("winner") == main[1]["team"]) if len(main) > 1 and outcome.get("winner") else None,
    }
    balls = []
    for i, inn in enumerate(main[:2], start=1):
        seq = 0
        for over in inn.get("overs", []):
            for d in over.get("deliveries", []):
                ex = d.get("extras", {})
                wk = [w for w in d.get("wickets", []) if w.get("kind") not in NOT_A_WICKET]
                balls.append({
                    "match_id": match_id, "innings": i, "seq": seq, "over": over["over"],
                    "legal": not (ex.get("wides") or ex.get("noballs")),
                    "batter": d["batter"], "bowler": d["bowler"], "non_striker": d.get("non_striker"),
                    "batter_id": people.get(d["batter"]), "bowler_id": people.get(d["bowler"]),
                    "runs_batter": d["runs"]["batter"], "runs_extras": d["runs"]["extras"],
                    "runs_total": d["runs"]["total"],
                    "wides": ex.get("wides", 0), "noballs": ex.get("noballs", 0), "byes": ex.get("byes", 0),
                    "legbyes": ex.get("legbyes", 0), "penalty": ex.get("penalty", 0),
                    "wicket": bool(wk), "player_out": wk[0]["player_out"] if wk else None,
                    "wicket_kind": wk[0]["kind"] if wk else None,
                })
                seq += 1
    return match, balls


def apply_rules(matches: pl.DataFrame) -> pl.DataFrame:
    """Add target (recorded, or derived as first-innings total + 1), its source, and the reason code."""
    m = matches.drop("reason", "target", "target_source", strict=False)
    target = pl.coalesce(pl.col("target_runs"), pl.col("inn1_runs") + 1)
    expected = pl.when(pl.col("inn2_runs") >= target).then(pl.col("chasing")).otherwise(pl.col("bat_first"))
    rules = [
        pl.col("result") == "no result",
        pl.col("result") == "tie",
        pl.col("method").is_not_null(),
        (pl.col("overs") != 20) | (pl.col("target_overs").is_not_null() & (pl.col("target_overs") != 20)),
        pl.col("balls_per_over") != 6,
        pl.col("chasing").is_null(),
        pl.col("target_runs").is_null() & (pl.col("inn1_legal") < 120) & (pl.col("inn1_wkts") < 10),
        pl.col("target_runs").is_not_null() & (pl.col("target_runs") != pl.col("inn1_runs") + 1),
        pl.col("winner") != expected,
    ]
    reason = pl.lit(None, dtype=pl.String)
    for code, cond in reversed(list(zip(REASON_CODES, rules, strict=True))):
        reason = pl.when(cond.fill_null(False)).then(pl.lit(code)).otherwise(reason)
    return m.with_columns(
        target=target.cast(pl.Int32),
        target_source=pl.when(pl.col("target_runs").is_not_null()).then(pl.lit("recorded")).otherwise(pl.lit("derived")),
        reason=reason,
    )


def iter_zip(path: Path) -> Iterator[tuple[str, bytes]]:
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            if name.endswith(".json"):
                yield Path(name).stem, z.read(name)


def build_tables(docs: Iterable[tuple[str, dict]]) -> tuple[pl.DataFrame, pl.DataFrame]:
    matches, balls = [], []
    for match_id, doc in docs:
        m, b = parse_match(match_id, doc)
        matches.append(m)
        balls.extend(b)
    raw_schema = {k: (pl.String if v == pl.Date else v) for k, v in MATCH_SCHEMA.items()}
    mdf = pl.DataFrame(matches, schema=raw_schema)
    mdf = apply_rules(mdf.with_columns(pl.col("date").str.to_date()).sort(["date", "match_id"]))
    bdf = pl.DataFrame(balls, schema=BALL_SCHEMA)
    return mdf, bdf


def load_json_docs(paths: Iterable[Path]) -> Iterator[tuple[str, dict]]:
    for p in paths:
        yield p.stem, json.loads(p.read_text(encoding="utf-8"))
