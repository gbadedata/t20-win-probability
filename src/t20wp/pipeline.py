"""End-to-end run on the pinned snapshot: python -m t20wp.pipeline"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from . import models as M
from . import players as P
from .config import SEED, TEST_START, TRAIN_END, VALID_YEAR
from .features import FEATURES, chase_states, is_major, phase
from .parse import REASONS, apply_rules

ROOT = Path(__file__).resolve().parents[2]


def exclusion_log(matches: pl.DataFrame) -> list[dict]:
    counts = dict(matches.group_by("reason").len().iter_rows())
    used = matches.filter(pl.col("reason").is_null())
    rows = [{"reason": "used", "description": "Completed 20-over chase with a consistent result",
             "matches": used.height,
             "of_which_target_derived": int((used["target_source"] == "derived").sum())}]
    rows += [{"reason": r, "description": d, "matches": int(counts.get(r, 0))} for r, d in REASONS]
    assert sum(r["matches"] for r in rows) == matches.height
    return rows


def split(states: pl.DataFrame):
    tr = states.filter(pl.col("date") <= TRAIN_END)
    va = states.filter(pl.col("year") == VALID_YEAR)
    te = states.filter(pl.col("date") >= TEST_START)
    return tr, va, te


def xy(df: pl.DataFrame):
    return df.select(FEATURES).to_numpy().astype(float), df["y"].to_numpy().astype(float)


def run(snapshot: Path, out: Path, figures: Path | None) -> dict:
    matches = apply_rules(pl.read_parquet(snapshot / "matches.parquet"))
    balls = pl.read_parquet(snapshot / "deliveries.parquet")
    log = exclusion_log(matches)
    states = chase_states(matches, balls)
    tr, va, te = split(states)
    Xtr, ytr = xy(tr)
    Xva, yva = xy(va)
    Xte, yte = xy(te)

    fitted, settings = [], {}
    fitted.append(M.fit_target_only(Xtr, ytr))
    fitted.append(M.fit_logistic(Xtr, ytr))
    gbm_free, settings["gbm_unconstrained"] = M.fit_gbm(Xtr, ytr, Xva, yva, monotone=False, seed=SEED)
    gbm_mono, settings["gbm_monotone"] = M.fit_gbm(Xtr, ytr, Xva, yva, monotone=True, seed=SEED)
    fitted += [gbm_free, gbm_mono]
    # Isotonic recalibration, fitted on the validation season only and reported as its own model,
    # so the test seasons stay untouched and the comparison is honest.
    gbm_iso = M.recalibrate(gbm_mono, Xva, yva)
    fitted.append(gbm_iso)

    # ---- the test seasons, scored once
    preds = {f.name: f.predict(Xte) for f in fitted}
    test_scores = {name: M.scores(yte, p) for name, p in preds.items()}
    ids = te["match_id"].to_numpy()
    best, base = gbm_mono.name, fitted[1].name
    boot = M.match_bootstrap(ids, yte, preds[best], preds[base], reps=1000, seed=SEED)
    boot_iso = M.match_bootstrap(ids, yte, preds[gbm_iso.name], preds[best], reps=1000, seed=SEED)
    audit = {f.name: M.monotonicity_audit(f, Xte, SEED) for f in fitted[1:4]}

    te_ph = te.with_columns(phase=phase(pl.col("over")))
    by_phase = {}
    for ph in ["powerplay (overs 1-6)", "middle (overs 7-15)", "death (overs 16-20)"]:
        m = (te_ph["phase"] == ph).to_numpy()
        by_phase[ph] = {"states": int(m.sum()),
                        **{n: {"brier": M.brier(yte[m], preds[n][m]), "ece": M.ece(yte[m], preds[n][m])}
                           for n in (base, best)}}
    # How each model ranked on the validation season, where settings were chosen. The isotonic
    # model is fitted on this season, so its validation score is in-sample and left out.
    validation = {f.name: M.scores(yva, f.predict(Xva)) for f in fitted if f.iso is None}
    # Drift diagnostic: calibration-in-the-large by slice, on the validation season and on the test
    # seasons, for the logistic model. Reported, not used to change any model.
    drift = {}
    for label, frame, X_, y_ in (("validation 2023", va, Xva, yva), ("test 2024 onwards", te, Xte, yte)):
        p_ = fitted[1].predict(X_)
        for s_name, mask in (("major competitions", frame["major"].to_numpy()),
                             ("other matches", ~frame["major"].to_numpy())):
            a, _ = M.calibration_line(y_[mask], p_[mask])
            drift[f"{label} | {s_name}"] = {"states": int(mask.sum()), "intercept": a,
                                            "mean_predicted": float(p_[mask].mean()),
                                            "observed": float(y_[mask].mean())}
    groups = ["IPL", "Other major leagues", "Internationals, full members", "Internationals, other",
              "Other club competitions"]
    for label, frame, X_, y_ in (("validation 2023", va, Xva, yva), ("test 2024 onwards", te, Xte, yte)):
        p_ = fitted[1].predict(X_)
        g_ = frame["group"].to_numpy()
        for g in groups:
            mask = g_ == g
            if mask.sum() >= 2000:
                a, _ = M.calibration_line(y_[mask], p_[mask])
                drift[f"{label} | {g}"] = {"states": int(mask.sum()),
                                           "matches": int(frame.filter(pl.Series(mask))["match_id"].n_unique()),
                                           "intercept": a, "mean_predicted": float(p_[mask].mean()),
                                           "observed": float(y_[mask].mean())}
    major = te["major"].to_numpy()
    by_slice = {s: {"states": int(mask.sum()), "matches": int(len(np.unique(ids[mask]))),
                    **{n: M.scores(yte[mask], preds[n][mask]) for n in (base, best)}}
                for s, mask in (("major competitions", major), ("other matches", ~major))}

    # ---- players (major competitions only, so the rates compare like with like)
    pb = P.player_balls(matches, balls, is_major())
    tables = P.rates(pb)
    var_runs = P.per_ball_variance(pb, pl.col("runs_batter"), pl.col("wides") == 0)
    var_bowl = P.per_ball_variance(pb, pl.col("runs_batter") + pl.col("wides") + pl.col("noballs"), pl.lit(True))
    player_results = {
        "batting_runs_per_ball": P.evaluate(tables["batting_runs_per_ball"], var_runs),
        "dismissals_per_ball": P.evaluate(tables["dismissals_per_ball"], None),
        "bowling_runs_per_ball": P.evaluate(tables["bowling_runs_per_ball"], var_bowl),
    }

    result = {
        "snapshot": json.loads((snapshot / "source.json").read_text()),
        "matches_in_snapshot": matches.height,
        "exclusions": log,
        "states": {"train": tr.height, "validation": va.height, "test": te.height,
                   "train_matches": tr["match_id"].n_unique(), "validation_matches": va["match_id"].n_unique(),
                   "test_matches": te["match_id"].n_unique(),
                   "test_dates": [str(te["date"].min()), str(te["date"].max())],
                   "chase_win_rate_train": float(ytr.mean()), "chase_win_rate_test": float(yte.mean())},
        "settings": settings,
        "test": test_scores,
        "monotone_vs_logistic": boot,
        "isotonic_vs_monotone": boot_iso,
        "monotonicity_audit": audit,
        "by_phase": by_phase,
        "by_slice": by_slice,
        "reliability": {n: M.reliability(yte, preds[n]) for n in (base, best, fitted[0].name)},
        "reliability_major_logistic": M.reliability(yte[major], preds[base][major]),
        "validation": validation,
        "drift": drift,
        "players": player_results,
    }
    if figures is not None:
        from .figures import make_all
        make_all(result, matches, balls, fitted[1], figures)  # logistic: the model validation selects
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(result, indent=2, default=float) + "\n")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", type=Path, default=ROOT / "data" / "snapshot")
    ap.add_argument("--out", type=Path, default=ROOT / "reports")
    ap.add_argument("--figures", type=Path, default=ROOT / "figures")
    a = ap.parse_args()
    r = run(a.snapshot, a.out, a.figures)
    print(json.dumps({k: r["test"][k] for k in r["test"]}, indent=2))


if __name__ == "__main__":
    main()
