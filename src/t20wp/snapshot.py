"""Build the pinned data snapshot from Cricsheet's all-matches download.

Run by .github/workflows/snapshot.yml (GitHub's runners can reach cricsheet.org):

    python -m t20wp.snapshot --zip all_json.zip --out data/snapshot

Writes, for men's T20 matches dated on or before config.CUTOFF:
- manifest.csv: match id, date, event and the SHA-256 of each source JSON file, so anyone who
  downloads Cricsheet later can check they have the same files (Cricsheet corrects files now and then);
- matches.parquet and deliveries.parquet: the parsed tables;
- source.json: where and when the zip came from, its size and SHA-256.

Cricsheet data is released under the Open Data Commons Attribution License 1.0
(https://opendatacommons.org/licenses/by/1.0/); see DATA_LICENSE.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from .config import CUTOFF
from .parse import build_tables, is_mens_t20, iter_zip


def build(zip_path: Path, out: Path, url: str | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    manifest, docs = [], []
    for match_id, raw in iter_zip(zip_path):
        doc = json.loads(raw)
        info = doc.get("info", {})
        if not is_mens_t20(info) or info["dates"][0] > CUTOFF.isoformat():
            continue
        manifest.append({"match_id": match_id, "date": info["dates"][0], "event": info.get("event", {}).get("name"),
                         "team_type": info.get("team_type"), "sha256": hashlib.sha256(raw).hexdigest()})
        docs.append((match_id, doc))
    matches, balls = build_tables(docs)
    pl.DataFrame(manifest).sort(["date", "match_id"]).write_csv(out / "manifest.csv")
    matches.write_parquet(out / "matches.parquet", compression="zstd", compression_level=19)
    balls.write_parquet(out / "deliveries.parquet", compression="zstd", compression_level=19)
    data = zip_path.read_bytes()
    source = {"url": url, "downloaded_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "zip_bytes": len(data), "zip_sha256": hashlib.sha256(data).hexdigest(),
              "cutoff": CUTOFF.isoformat(), "matches": matches.height, "deliveries": balls.height,
              "licence": "Open Data Commons Attribution License 1.0 (Cricsheet, cricsheet.org)"}
    (out / "source.json").write_text(json.dumps(source, indent=2) + "\n")
    return source


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/snapshot"))
    ap.add_argument("--url", default=None)
    a = ap.parse_args()
    print(json.dumps(build(a.zip, a.out, a.url), indent=2))


if __name__ == "__main__":
    main()
