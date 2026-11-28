import numpy as np
import polars as pl

from t20wp.features import chase_states
from t20wp.models import ece, log_loss, match_bootstrap
from t20wp.parse import build_tables, is_mens_t20


def tables(docs, keys):
    return build_tables([(k, docs[k]) for k in keys])


def test_every_rule_gets_its_reason(docs):
    m, _ = tables(docs, list(docs))
    got = dict(m.select("match_id", "reason").iter_rows())
    assert got == {"win": None, "loss": None, "no_result": "no_result", "tie": "tie", "dls": "rain_rule",
                   "short": "reduced_overs", "wrong_target": "target_mismatch",
                   "wrong_winner": "winner_inconsistent", "retired": None}


def test_innings_totals_wickets_and_legal_balls(docs):
    m, b = tables(docs, ["win", "retired"])
    win = m.filter(pl.col("match_id") == "win").row(0, named=True)
    assert (win["inn1_runs"], win["inn1_wkts"], win["inn1_legal"], win["target_runs"]) == (15, 1, 6, 16)
    assert win["chase_won"] is True
    # retired hurt is not a wicket
    ret = m.filter(pl.col("match_id") == "retired").row(0, named=True)
    assert ret["inn1_wkts"] == 1 and ret["inn1_runs"] == 16
    assert b.filter((pl.col("match_id") == "win") & (pl.col("innings") == 1))["legal"].sum() == 6


def test_penalty_runs_count_towards_the_total(docs):
    from conftest import delivery, innings
    d = docs["win"]
    d["innings"][0] = innings("Alpha", [delivery(4), delivery(6)], penalty={"pre": 5})
    d["innings"][1]["target"]["runs"] = 16
    m, _ = build_tables([("pen", d)])
    assert m["inn1_runs"][0] == 15 and m["reason"][0] is None


def test_super_over_innings_are_ignored(docs):
    from conftest import delivery, innings
    d = docs["tie"]
    d["innings"].append({**innings("Beta", [delivery(6)]), "super_over": True})
    m, b = build_tables([("so", d)])
    assert m["reason"][0] == "tie" and set(b["innings"].unique()) == {1, 2}


def test_chase_states_describe_the_position_before_each_ball(docs):
    m, b = tables(docs, ["win", "loss"])
    s = chase_states(m, b).sort(["match_id", "seq"])
    win = s.filter(pl.col("match_id") == "win")
    assert win["runs_needed"].to_list() == [16, 10, 4]
    assert win["balls_left"].to_list() == [120, 119, 118]
    assert win["y"].to_list() == [1, 1, 1]
    loss = s.filter(pl.col("match_id") == "loss")
    assert loss["wickets_left"].to_list() == [10, 10, 9]
    assert loss["y"].to_list() == [0, 0, 0]


def test_unusable_matches_never_reach_the_model(docs):
    m, b = tables(docs, list(docs))
    assert set(chase_states(m, b)["match_id"].unique()) == {"win", "loss", "retired"}


def test_filter_is_mens_t20():
    assert is_mens_t20({"match_type": "T20", "gender": "male"})
    assert not is_mens_t20({"match_type": "IT20", "gender": "male"})
    assert not is_mens_t20({"match_type": "T20", "gender": "female"})


def test_metrics_and_match_bootstrap():
    y = np.array([0, 1, 1, 0, 1, 0], dtype=float)
    p = np.array([0.1, 0.9, 0.8, 0.2, 0.7, 0.3])
    assert abs(log_loss(y, np.full(6, 0.5)) - np.log(2)) < 1e-12
    assert ece(y, y * 0.98 + 0.01) < 0.02
    boot = match_bootstrap(np.array(["a", "a", "b", "b", "c", "c"]), y, p, np.full(6, 0.5), reps=200, seed=1)
    assert boot["log_loss_diff"] < 0 and boot["log_loss_diff_ci"][1] < 0 and boot["matches"] == 3


def test_missing_target_is_derived_when_the_first_innings_is_complete():
    from conftest import delivery, match
    all_out = [delivery(1, wicket="bowled")] * 10           # 10 runs, all out after 10 balls
    m, _ = build_tables([("d", match(all_out, [delivery(6), delivery(6)], winner="Beta", target=0))])
    row = m.row(0, named=True)
    assert (row["reason"], row["target_source"], row["target"]) == (None, "derived", 11)


def test_missing_target_with_a_short_first_innings_is_set_aside(docs):
    from conftest import delivery, match
    short = [delivery(4)] * 6                                # 6 balls, no wickets, no recorded target
    m, _ = build_tables([("c", match(short, [delivery(6)] * 5, winner="Beta", target=0))])
    assert m["reason"][0] == "first_innings_cut_short"


def test_rules_rerun_on_load_give_the_same_reasons(docs):
    from t20wp.parse import apply_rules
    m, _ = tables(docs, list(docs))
    again = apply_rules(m.drop("reason"))
    assert again["reason"].to_list() == m["reason"].to_list()
