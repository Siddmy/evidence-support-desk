"""Create the dev / frozen-test split of the labelled questions and record SHA256 hashes.

Stratified by category with a fixed seed. Questions that were typed by hand during smoke testing
before the freeze are pinned to dev so the test split contains only unseen questions.
Run once, before any tuning. Refuses to overwrite an existing frozen test file.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "data" / "eval"
SEED = 20261213
PINNED_TO_DEV = {
    "Is the refund window still 30 days?",
    "What is the refund window for a customer in Germany?",
    "Can customers call the support phone line?",
    "How do I cancel?",
    "What is the weather in Paris today?",
    "how do i resett my pasword",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    test_path = EVAL / "test_frozen.jsonl"
    if test_path.exists() and "--force" not in sys.argv:
        sys.exit("test_frozen.jsonl already exists; the test split is frozen (use --force only to rebuild from scratch)")
    rows = [json.loads(line) for line in (EVAL / "questions.jsonl").read_text().splitlines() if line.strip()]
    rng = random.Random(SEED)
    by_cat: dict[str, list[dict]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)
    dev, test = [], []
    for cat in sorted(by_cat):
        pinned = [r for r in by_cat[cat] if r["question"] in PINNED_TO_DEV]
        free = [r for r in by_cat[cat] if r["question"] not in PINNED_TO_DEV]
        rng.shuffle(free)
        n_test = len(by_cat[cat]) // 2
        test.extend(free[:n_test])
        dev.extend(pinned + free[n_test:])
    for name, part in (("dev.jsonl", dev), ("test_frozen.jsonl", test)):
        part.sort(key=lambda r: r["id"])
        (EVAL / name).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in part))
    record = {
        "seed": SEED,
        "files": {n: {"sha256": sha256(EVAL / n), "questions": len(p)} for n, p in (("dev.jsonl", dev), ("test_frozen.jsonl", test))},
        "questions_sha256": sha256(EVAL / "questions.jsonl"),
        "pinned_to_dev": sorted(PINNED_TO_DEV),
    }
    (EVAL / "SPLIT_SHA256.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record["files"], indent=2))


if __name__ == "__main__":
    main()
