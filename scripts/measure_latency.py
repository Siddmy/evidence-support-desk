"""End-to-end latency of SupportDeskEngine.ask() on the DEV questions (the frozen test split is never opened).

Used to compare the code of the baseline configuration with the code of the final configuration
under the same conditions: the same script is pointed at two checkouts with --root, one process after the other.

    python scripts/measure_latency.py                                   # this checkout
    python scripts/measure_latency.py --root ../desk-baseline --label baseline   # another checkout, same questions

Every timed call clears the query caches first, so each call pays for encoding its own question.
The numbers depend on the hardware and on what else it is doing; the report records the conditions.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=str(HERE), help="checkout whose src/ and config/ are measured")
    parser.add_argument("--label", default="final")
    parser.add_argument("--systems", nargs="*", default=None, help="default: the selected system and the fallback")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", default=None, help="default: reports/latency_dev_<label>.json in this checkout")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    sys.path.insert(0, str(root / "src"))
    os.environ.setdefault("SUPPORTDESK_EMBED_MODEL", str(HERE / "models" / "all-MiniLM-L6-v2"))
    from supportdesk.engine import SupportDeskEngine

    questions = [json.loads(line)["question"] for line in (HERE / "data" / "eval" / "dev.jsonl").read_text().splitlines() if line.strip()]
    engine = SupportDeskEngine()
    cfg = json.loads((root / "config" / "systems.json").read_text())
    wanted = args.systems or [cfg["selected_system"], cfg["fallback_system"]]
    systems = [s for s in wanted if s in engine.available_systems()]
    load_before = os.getloadavg()
    report = {
        "label": args.label, "questions": "data/eval/dev.jsonl", "n_questions": len(questions), "repeats": args.repeats,
        "measured": "SupportDeskEngine.ask() end to end, in process, query caches cleared before every call",
        "conditions": {"python": platform.python_version(), "cpu_count": os.cpu_count(), "load_average_before": [round(x, 2) for x in load_before]},
        "systems": {},
    }
    for name in systems:
        for q in questions[:5]:  # warm-up, not timed
            engine.ask(q, system=name)
        times = []
        for _ in range(args.repeats):
            for q in questions:
                engine.index.clear_query_caches()
                t = time.perf_counter()
                engine.ask(q, system=name)
                times.append((time.perf_counter() - t) * 1000)
        report["systems"][name] = {
            "calls": len(times), "p50_ms": round(float(np.percentile(times, 50)), 2), "p95_ms": round(float(np.percentile(times, 95)), 2),
            "mean_ms": round(float(np.mean(times)), 2), "max_ms": round(float(np.max(times)), 2),
        }
        print(f"{args.label:8s} {name:14s} p50={report['systems'][name]['p50_ms']:.2f} ms  p95={report['systems'][name]['p95_ms']:.2f} ms  ({len(times)} calls)")
    report["conditions"]["load_average_after"] = [round(x, 2) for x in os.getloadavg()]
    out = Path(args.out) if args.out else HERE / "reports" / f"latency_dev_{args.label}.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out.relative_to(HERE) if out.is_relative_to(HERE) else out}")


if __name__ == "__main__":
    main()
