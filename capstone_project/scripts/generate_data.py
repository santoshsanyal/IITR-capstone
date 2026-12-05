"""Generate synthetic market reports, news PDFs and the KPI table, build the index, optionally push to S3.

Usage:
    python scripts/generate_data.py [--seed 42] [--news 40] [--upload]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from research_assistant.config import settings  # noqa: E402
from research_assistant.data_gen.synthetic import generate_all  # noqa: E402
from research_assistant.rag.store import build_index  # noqa: E402
from research_assistant.storage import Storage  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--news", type=int, default=40)
    ap.add_argument("--upload", action="store_true", help="also upload data/raw to S3 (needs S3_BUCKET)")
    args = ap.parse_args()

    out = generate_all(settings.raw_dir, seed=args.seed, n_news=args.news)
    print(f"KPI table : {out['kpis']}")
    print(f"Reports   : {len(out['reports'])} PDFs in {settings.raw_dir / 'reports'}")
    print(f"News      : {len(out['news'])} PDFs in {settings.raw_dir / 'news'}")
    vs = build_index(settings.raw_dir, settings.index_dir)
    print(f"Index     : {len(vs)} chunks from {len(vs.sources())} files → {settings.index_dir}")
    if args.upload:
        n = Storage().sync_raw_to_s3()
        print(f"S3 upload : {n} files" if n else "S3 upload skipped (S3_BUCKET not set)")


if __name__ == "__main__":
    main()
