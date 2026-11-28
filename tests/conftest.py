"""Small matches in Cricsheet's JSON layout, built ball by ball, for offline tests."""

from __future__ import annotations

import pytest


def delivery(runs=0, extras=None, wicket=None, batter="A Bat", bowler="B Bowl"):
    extras = extras or {}
    ex_total = sum(extras.values())
    d = {"batter": batter, "bowler": bowler, "non_striker": "C Other",
         "runs": {"batter": runs, "extras": ex_total, "total": runs + ex_total}}
    if extras:
        d["extras"] = extras
    if wicket:
        d["wickets"] = [{"player_out": batter, "kind": wicket}]
    return d


def innings(team, deliveries, target=None, penalty=None):
    overs, i, legal_in_over, current = [], 0, 0, []
    for d in deliveries:
        current.append(d)
        ex = d.get("extras", {})
        if not (ex.get("wides") or ex.get("noballs")):
            legal_in_over += 1
        if legal_in_over == 6:
            overs.append({"over": i, "deliveries": current})
            i, legal_in_over, current = i + 1, 0, []
    if current:
        overs.append({"over": i, "deliveries": current})
    inn = {"team": team, "overs": overs}
    if target:
        inn["target"] = {"runs": target, "overs": 20}
    if penalty:
        inn["penalty_runs"] = penalty
    return inn


def match(first, second, winner=None, result=None, method=None, date="2024-05-01", overs=20,
          teams=("Alpha", "Beta"), event="Test League", team_type="club", target=None, extra_innings=()):
    i1 = innings(teams[0], first)
    runs1 = sum(d["runs"]["total"] for d in first)
    outcome = {}
    if winner:
        outcome["winner"] = winner
    if result:
        outcome["result"] = result
    if method:
        outcome["method"] = method
    return {"meta": {"data_version": "1.1.0"},
            "info": {"dates": [date], "event": {"name": event}, "gender": "male", "match_type": "T20",
                     "overs": overs, "balls_per_over": 6, "team_type": team_type, "teams": list(teams),
                     "venue": "Ground", "outcome": outcome,
                     "registry": {"people": {"A Bat": "p1", "B Bowl": "p2", "C Other": "p3"}}},
            "innings": [i1, innings(teams[1], second, target=(runs1 + 1 if target is None else target) or None),
                        *extra_innings]}


@pytest.fixture
def docs():
    one = [delivery(4), delivery(1), delivery(0, wicket="bowled"), delivery(6), delivery(0, {"wides": 1}),
           delivery(2), delivery(1)]                       # 15 runs (incl. 1 wide), 6 legal balls, 1 wicket
    chase_win = [delivery(6), delivery(6), delivery(4)]    # 16 >= 16: chasing side wins
    chase_loss = [delivery(1), delivery(0, wicket="caught"), delivery(2)]
    return {
        "win": match(one, chase_win, winner="Beta"),
        "loss": match(one, chase_loss, winner="Alpha"),
        "no_result": match(one, chase_loss, result="no result"),
        "tie": match(one, chase_loss, result="tie"),
        "dls": match(one, chase_loss, winner="Alpha", method="D/L"),
        "short": match(one, chase_loss, winner="Alpha", overs=10),
        "wrong_target": match(one, chase_loss, winner="Alpha", target=20),
        "wrong_winner": match(one, chase_win, winner="Alpha"),
        "retired": match([delivery(1, wicket="retired hurt"), *one], chase_win[:2] + [delivery(5)], winner="Beta"),
    }
