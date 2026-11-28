<div align="center">

# T20 win probability: calibrated, and checked on seasons it never saw

**What is a chasing side's real chance of winning from here? Trained on 2005-2022, chosen on 2023, and scored once on 3,278 men's T20 matches from 2024 to November 2026. Plus the player rates you can trust, and the ones you can't.**

[![ci](https://github.com/gbadedata/t20-win-probability/actions/workflows/ci.yml/badge.svg)](https://github.com/gbadedata/t20-win-probability/actions/workflows/ci.yml)
![Data](https://img.shields.io/badge/data-Cricsheet%20ball--by--ball-1F3864)
![Polars](https://img.shields.io/badge/Polars-2.x-CD792C?logo=polars&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
[![License: MIT](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)

[Findings](#findings) · [Data](#data) · [How it works](#how-it-works) · [Limits](#what-this-does-not-show) · [Reproduce](#reproduce) · [Results file](reports/results.json)

</div>

A price is a probability. A model that says 60% when the side wins 70% of the time is wrong in a way accuracy never shows, so every model here is judged first on **calibration**: when it says 60%, does the chasing side win about 60% of the time? The test seasons were scored once, at the end, and every interval resamples whole matches, because the 110 or so states inside one chase are not independent.

| | |
|:--|:--|
| **Data** | 10,928 men's T20 matches and 2,495,865 deliveries from [Cricsheet](https://cricsheet.org), Feb 2005 to 25 Nov 2026; 9,796 usable chases |
| **Split** | Fit on 2005-2022 (5,678 matches), choose settings on 2023 (840), score once on 2024 to Nov 2026 (3,278 matches, 358,582 chase states) |
| **Best model** | Logistic regression on runs needed, balls left and wickets in hand: log loss **0.362**, Brier **0.118**, calibration error **0.022** on the unseen seasons |
| **Biggest finding** | Chasing has got easier in the top competitions. From the same positions, IPL chasers were expected to win 42% of the time and **won 53%** in 2024-26 |
| **Players** | Under 100 balls, a player's own rate predicts his next season **4 times worse** than assuming he is average; shrinking it fixes that |

## Findings

### 1. The simple model won, and the validation season said it would

| Model (test seasons, 2024 to Nov 2026) | Log loss | Brier | Calibration error | AUC | Calibration slope |
|---|---:|---:|---:|---:|---:|
| Target only (known before the chase starts) | 0.567 | 0.193 | 0.043 | 0.780 | 0.87 |
| **Logistic regression** | **0.362** | **0.118** | 0.022 | **0.917** | 1.02 |
| Gradient boosting, unconstrained | 0.367 | 0.119 | 0.022 | 0.916 | 1.05 |
| Gradient boosting, monotone constraints | 0.366 | 0.119 | 0.022 | 0.915 | 1.02 |
| ... plus isotonic recalibration (fitted on 2023) | 0.367 | 0.119 | **0.016** | 0.915 | 0.96 |

The logistic regression, with eleven features built from runs needed, balls left, wickets in hand and the target, beat gradient boosting on log loss by 0.0044 (95% interval 0.0006 to 0.0084, resampling matches). On Brier score the two can't be told apart (interval −0.0002 to 0.0022). This was not hindsight: on the 2023 validation season the logistic model already led, 0.365 against 0.372, so choosing on validation picks it.

Knowing the state of the chase is worth a great deal: the target alone reaches an AUC of 0.78, the full state 0.92.

![Calibration on the unseen seasons](figures/01_calibration.png)

### 2. Chasing has got easier, most of all in the IPL

Every model's calibration intercept on the test seasons is about +0.19: from the same position, chasing sides won more often than 2005-2022 says they should. Broken down by competition (a diagnostic; no model was changed after seeing it):

| Logistic model, 2024 to Nov 2026 | Matches | Predicted | What happened | Calibration intercept |
|---|---:|---:|---:|---:|
| IPL | 208 | 41.8% | **53.4%** | +1.02 |
| Other major leagues (BBL, PSL, CPL, Blast, SA20, ...) | 1,088 | 46.5% | 52.3% | +0.46 |
| Internationals between full members | 252 | 39.6% | 45.4% | +0.50 |
| Other club competitions | 450 | 50.9% | 49.8% | −0.10 |
| Internationals, other teams | 1,280 | 47.8% | 45.1% | −0.28 |

*Predicted and observed are averages over chase states, so longer chases weigh more.*

In the major competitions combined, where the model says 45%, the chasing side won 58% of the time; where it says 25%, it won 38%. The shift was already there in 2023 (intercept +0.38 in the major competitions) and grew. The less even fixtures outside the major competitions move the other way, which is what you would expect when a strong side bats first. Isotonic recalibration on 2023 removes most of the overall shift (intercept −0.07, calibration error 0.022 to 0.016) but does not improve log loss, because it applies one correction to competitions drifting in opposite directions.

![Predicted against observed by competition](figures/04_drift_by_competition.png)

**What follows for a model in use:** a win-probability model for the major leagues needs to weight recent seasons or carry a competition-and-era term, and its calibration needs watching season by season. That fix would be chosen on validation data and confirmed on seasons after this snapshot; it has deliberately not been tuned on the test seasons here.

### 3. An unconstrained model sometimes gets cricket backwards

On 20,000 sampled test states, the unconstrained gradient boosting model said that **losing a wicket raised the chasing side's chance** by more than a percentage point in 0.56% of them, and that **needing four more runs raised it** in 0.63%. Its scores barely suffer, which is the danger: a price that sometimes moves the wrong way is easy to exploit and hard to spot in an aggregate metric. Monotone constraints on runs needed, balls left, wickets in hand and required rate remove it completely at no measurable cost (log loss 0.366 against 0.367), and the logistic model also showed no reversals.

### 4. A 95% chance that lost

![South Africa's chase in the 2024 T20 World Cup final](figures/02_match_worm.png)

In the 2024 T20 World Cup final, South Africa needed 27 from 28 balls with six wickets in hand. The model put them at **95%**. They lost by seven runs. A calibrated 95% is supposed to lose one time in twenty; the reliability plot above is what says this model's 95% means 95%.

### 5. Player rates: small samples lie, and shrinkage tells you by how much

For 2023, 2024 and 2025, each player's rate over the previous three seasons was used to predict his rate that season (major competitions only; scored on players with at least 60 balls that season, weighted by balls). The shrunk rate is the past rate pulled towards the average by n / (n + k), with k estimated from the earlier seasons alone.

| Error relative to "everyone is average" (lower is better) | Under 100 balls | 100 to 499 | 500 or more |
|---|---:|---:|---:|
| Batters, runs per ball: own past rate | 4.09 | 1.21 | 0.74 |
| Batters, runs per ball: **shrunk** | **0.98** | **0.98** | **0.71** |
| Batters, dismissals per ball: own past rate | 11.11 | 1.36 | 0.68 |
| Batters, dismissals per ball: **shrunk** | **0.89** | **0.95** | **0.63** |
| Bowlers, runs per ball: own past rate | 3.66 | 0.97 | 0.79 |
| Bowlers, runs per ball: **shrunk** | **0.96** | **0.79** | **0.75** |

A batter's own strike rate earns half the weight only after about **120 to 140 balls** (k for 2023, 2024, 2025: 139, 136, 120); for dismissals it is about 145 to 150 balls, and for bowlers about 116 to 120. Below 100 balls a player's record is close to noise: his raw rate predicts next season four times worse than the average does, eleven times worse for dismissals, while the shrunk rate is never worse than the average. Over 1,296 batter-seasons, shrinkage cuts the error of the raw rate by 31% for runs and 68% for dismissals, and by 30% over 1,254 bowler-seasons.

![Player rate shrinkage](figures/03_player_shrinkage.png)

## Data

**Source.** [Cricsheet](https://cricsheet.org) ball-by-ball data, under the [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1.0/) (see [DATA_LICENSE.md](DATA_LICENSE.md)). The [`snapshot` workflow](.github/workflows/snapshot.yml) downloads Cricsheet's all-matches JSON on GitHub's runners, keeps men's T20 matches dated on or before 25 November 2026, and commits the result to [`data/snapshot/`](data/snapshot):

- `manifest.csv`: every match with the SHA-256 of its original JSON file, so a later download can be checked file by file (Cricsheet corrects files from time to time);
- `matches.parquet` and `deliveries.parquet`: one row per match and one per delivery, built with Polars;
- `source.json`: download time (28 Nov 2026, 02:07 UTC) and the SHA-256 of the 150 MB zip.

The snapshot holds facts only. The rules that decide which matches a chase model can use run in code on load ([`apply_rules`](src/t20wp/parse.py)), first rule broken wins, and every match is accounted for:

| Matches | Reason |
|---:|---|
| **9,796** | **Used: a completed 20-over chase with a consistent result** (743 of them with the target derived, below) |
| 374 | Target revised by a rain rule (DLS or similar) |
| 224 | Not a full 20-over match |
| 215 | Abandoned or no result |
| 187 | Overs of other than six balls |
| 116 | Tied in regulation (a super over decided it) |
| 15 | No recorded target, and the first innings stopped before 20 overs with wickets left |
| 1 | Recorded target is not the first-innings total + 1 |
| 0 | Recorded winner disagrees with the scores |
| **10,928** | **Total** |

**Two checks worth knowing about.**
- *The target reconciliation.* For every match with a recorded target and no rain rule, the target should be the first-innings total (including innings-level penalty runs) plus one. It held for all but one of 9,054 matches (an Asia qualifier, 166 against a target of 169), which is excluded.
- *The missing targets.* 758 complete matches have no target field at all, mostly from 2016 to 2021 and 2026. Dropping them would have thrown out real matches unevenly across seasons, so the target is derived as the first-innings total plus one when no rain rule applies. The derived targets pass the same winner check as the recorded ones (zero disagreements), and the 15 matches whose first innings can't be confirmed as complete are set aside.

## How it works

```mermaid
flowchart LR
    CS["Cricsheet<br/>all_json.zip"] -->|snapshot workflow| SN["data/snapshot<br/>manifest + Parquet"]
    SN --> R["apply_rules<br/>reason per match"]
    R --> ST["Chase states<br/>before every delivery"]
    ST --> TR["Fit: 2005-2022"]
    ST --> VA["Choose: 2023"]
    ST --> TE["Score once:<br/>2024 to Nov 2026"]
    TR --> MO["Target only · Logistic ·<br/>Boosting ± monotone ·<br/>Isotonic"]
    VA --> MO
    MO --> TE
    SN --> PL["Player rates:<br/>past 3 seasons to next"]
```

- **A chase state** is the position before a second-innings delivery: runs needed, legal balls left, wickets in hand, the target, the required rate, and whether it is an international. Wides and no-balls don't use up a ball; retired hurt doesn't cost a wicket. Only live states are kept, and the label is whether the chasing side won.
- **Models.** A pre-chase baseline that sees only the target; a logistic regression with curvature terms; gradient boosting with and without monotone constraints, its leaf size, learning rate and number of trees chosen by log loss on 2023; and the constrained model with isotonic recalibration fitted on 2023.
- **Metrics.** Log loss and Brier score (proper scores: they reward honest probabilities), calibration error over ten bins, AUC, and the calibration intercept and slope from regressing the outcome on the model's log-odds (0 and 1 when calibrated). Differences come with 95% intervals from 1,000 bootstrap resamples of whole matches.
- **Players.** Rates for batters (runs and dismissals per ball faced; a wide is not a ball faced) and bowlers (runs conceded per legal ball, not counting byes and leg byes), in the IPL, BBL, PSL, CPL, Blast, SA20, ILT20, MLC, BPL, LPL and internationals between full members.

## What this does not show

- **No betting edge is claimed.** There is no odds data here, so nothing says this model beats a market. It shows the probabilities are honest on unseen seasons, which is the precondition for pricing, not proof of profit.
- **The state is deliberately thin.** No team strength, venue, toss, pitch or who is batting. That is why it transfers across competitions, and why it can't separate a strong chasing side from a weak one; the associate-international results show what that costs.
- **The competition shift was found on the test seasons.** It is reported, not fixed. A fix (recent-season weighting, a competition-and-era term) has to be chosen on validation data and confirmed on seasons after this snapshot.
- **First innings are not modelled.** A full match model would project the first-innings total too; this covers chases only.
- **Player rates ignore context.** No adjustment for opposition, phase of the innings or venue, and international and franchise cricket are pooled. The shrinkage result is about how much a sample tells you, not a player rating.
- **Men's T20 only.**

## Reproduce

Python 3.11 or later. The committed snapshot is all you need; no network required.

```bash
pip install -e ".[dev]"
pytest -q                     # 11 tests on small matches in Cricsheet's format
python -m t20wp.pipeline      # about 2 minutes: reports/results.json and figures/
```

To rebuild the snapshot from Cricsheet, run the `snapshot` workflow from the Actions tab, or download `https://cricsheet.org/downloads/all_json.zip` and run `python -m t20wp.snapshot --zip all_json.zip`.

## Repository layout

```text
src/t20wp/
  config.py      cutoff, split dates, competitions, player-analysis settings
  snapshot.py    Cricsheet zip -> manifest and Parquet tables
  parse.py       JSON -> match and delivery rows; apply_rules gives each match its reason
  features.py    chase states, competition groups
  models.py      the models, metrics, match-level bootstrap, monotonicity audit
  players.py     player rates and empirical-Bayes shrinkage
  figures.py     the four figures
  pipeline.py    end-to-end run
data/snapshot/   pinned data (Cricsheet, ODC-By 1.0)
reports/         results.json
figures/         charts used above
tests/           offline tests on hand-built matches
```

---

Ball-by-ball data: [Cricsheet](https://cricsheet.org), Open Data Commons Attribution License 1.0.
Built by **Oluwagbade Odimayo** · [Portfolio](https://gbadedata.com) · [LinkedIn](https://www.linkedin.com/in/oluwagbade-odimayo-)
