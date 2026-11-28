"""Rerun the pipeline on the committed snapshot and compare headline numbers with reports/results.json.

    python scripts/check_results.py      # exits 1 if anything moved by more than the tolerance
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from t20wp.pipeline import run  # noqa: E402

TOL = 2e-3


def headline(r: dict) -> dict:
    out = {f"test {k} {m}": v[m] for k, v in r["test"].items() for m in ("log_loss", "brier", "ece")}
    out |= {f"drift {k}": v["intercept"] for k, v in r["drift"].items()}
    out |= {f"players {k}": v["overall"]["shrunk_vs_raw_change"] for k, v in r["players"].items()}
    out |= {"used matches": r["exclusions"][0]["matches"], "test states": r["states"]["test"]}
    return out


def main() -> int:
    committed = headline(json.loads((ROOT / "reports" / "results.json").read_text()))
    with tempfile.TemporaryDirectory() as tmp:
        fresh = headline(run(ROOT / "data" / "snapshot", Path(tmp), None))
    bad = {k: (committed[k], fresh.get(k)) for k in committed
           if fresh.get(k) is None or abs(committed[k] - fresh[k]) > TOL}
    for k, (a, b) in bad.items():
        print(f"MOVED  {k}: committed {a} rerun {b}")
    print(f"{len(committed) - len(bad)} of {len(committed)} headline numbers reproduced within {TOL}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
