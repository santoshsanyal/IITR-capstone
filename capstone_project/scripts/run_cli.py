"""Command-line runner for the full workflow (useful for testing on EC2 over SSH).

    python scripts/run_cli.py "Compare Technology and Energy and give investment insights"
    python scripts/run_cli.py --auto-approve "Which sector has the best outlook?"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from research_assistant.llm import mode_label  # noqa: E402
from research_assistant.workflow import ResearchAssistant  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--auto-approve", action="store_true")
    args = ap.parse_args()

    ra = ResearchAssistant()
    print(f"LLM: {mode_label()} | storage: {ra.storage.backend} | chunks: {len(ra.store)}\n")
    out = ra.handle(args.query)
    d = out["decision"]
    print(f"Router → {out['route']} (sectors={d.sectors or 'all'}; {d.reason})\n")
    if out["route"] == "simple_qa":
        print(out["answer"])
        return
    run = out["run"]
    print(run.brief)
    print(f"\nTimings (s): {run.timings}")
    if args.auto_approve:
        decision = "a"
    else:
        decision = input("\n[a]pprove / [r]eject with feedback / [q]uit: ").strip().lower()
    while decision == "r":
        run = ra.reject(run, input("Feedback: "))
        print(run.brief)
        decision = input("\n[a]pprove / [r]eject / [q]uit: ").strip().lower()
    if decision == "a":
        run = ra.approve(run)
        print(f"Approved and saved → {run.saved_to}")


if __name__ == "__main__":
    main()
