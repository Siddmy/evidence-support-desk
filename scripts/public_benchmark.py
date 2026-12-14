"""Independent retrieval benchmark on real public data (Bitext customer-support dataset, CDLA-Sharing-1.0).

Task: route a customer utterance to a help article of the right intent.
  * documents: for each of the dataset's intents, 3 "articles", each made of 3 agent responses
    sampled from that intent (fixed seed);
  * queries: 40 customer utterances per intent, sampled from rows that were NOT used for documents;
  * a retrieved article is relevant when it has the same intent as the query.
The retrieval systems, fusion weights and all settings are exactly those tuned on the fictional
dev split. Nothing is tuned on this data, and no abstention or answer extraction is evaluated here.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from supportdesk.retrieval import DEFAULT_SYSTEMS, RetrievalIndex, SystemSpec  # noqa: E402
from supportdesk.tracking import log_run  # noqa: E402

RAW = ROOT / "data" / "public" / "raw" / "bitext_customer_support.csv"
SEED = 20261214
ARTICLES_PER_INTENT, RESPONSES_PER_ARTICLE, QUERIES_PER_INTENT = 3, 3, 40


def load_and_clean() -> tuple[list[dict], dict]:
    with RAW.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    audit = {"rows_raw": len(rows)}
    rows = [r for r in rows if (r.get("instruction") or "").strip() and (r.get("response") or "").strip() and (r.get("intent") or "").strip()]
    audit["rows_after_dropping_empty_fields"] = len(rows)
    seen, unique = set(), []
    for r in rows:
        key = " ".join(r["instruction"].lower().split())
        if key not in seen:
            seen.add(key)
            unique.append(r)
    audit["rows_after_dropping_duplicate_utterances"] = len(unique)
    audit["intents"] = len({r["intent"] for r in unique})
    audit["categories"] = len({r["category"] for r in unique})
    audit["rows_flagged_with_typos_Z"] = sum("Z" in r["flags"] for r in unique)
    return unique, audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="config/systems.json", help="systems file to take fusion weights from (relative to the repo)")
    parser.add_argument("--out", default="reports/public_benchmark.json", help="where to write the report (relative to the repo)")
    args = parser.parse_args()
    if not RAW.exists():
        sys.exit("raw data missing: run scripts/download_public_data.py first")
    t0 = time.time()
    rows, audit = load_and_clean()
    rng = random.Random(SEED)
    by_intent: dict[str, list[dict]] = {}
    for r in rows:
        by_intent.setdefault(r["intent"], []).append(r)
    docs, doc_intent, queries = [], [], []
    for intent in sorted(by_intent):
        pool = by_intent[intent][:]
        rng.shuffle(pool)
        n_doc_rows = ARTICLES_PER_INTENT * RESPONSES_PER_ARTICLE
        for a in range(ARTICLES_PER_INTENT):
            chunk = pool[a * RESPONSES_PER_ARTICLE:(a + 1) * RESPONSES_PER_ARTICLE]
            docs.append(" ".join(c["response"] for c in chunk))
            doc_intent.append(intent)
        for r in pool[n_doc_rows:n_doc_rows + QUERIES_PER_INTENT]:
            queries.append({"text": r["instruction"], "intent": intent, "typo": "Z" in r["flags"]})
    doc_intent_arr = np.array(doc_intent)
    index = RetrievalIndex(docs, docs, enable_embeddings=True)
    cfg = json.loads((ROOT / args.config).read_text())
    report = {
        "dataset": "bitext/Bitext-customer-support-llm-chatbot-training-dataset",
        "raw_sha256": hashlib.sha256(RAW.read_bytes()).hexdigest(),
        "seed": SEED, "cleaning_audit": audit,
        "task": {"documents": len(docs), "queries": len(queries), "intents": len(by_intent),
                 "queries_with_typo_flag": sum(q["typo"] for q in queries),
                 "relevance": "an article is relevant when it was built from responses of the query's intent"},
        "settings": f"systems and fusion weights from {args.config} (tuned on the fictional dev split); no tuning on this data; "
                    "spelling normalisation is part of the support-desk engine and is not applied here",
        "systems": {},
    }
    for name, base in DEFAULT_SYSTEMS.items():
        weights = cfg["systems"].get(name, {}).get("weights", base.weights)
        spec = SystemSpec(name, dict(weights), base.fusion, base.description, base.rrf_k)
        if not index.system_available(spec):
            report["systems"][name] = {"available": False}
            continue
        ranks, lat = [], []
        for q in queries:
            index.clear_query_caches()  # every timed query pays for its own encoding
            t = time.perf_counter()
            order = np.argsort(-index.score(spec, q["text"]).order_key, kind="stable")
            lat.append((time.perf_counter() - t) * 1000)
            hits = np.flatnonzero(doc_intent_arr[order] == q["intent"])
            ranks.append(int(hits[0]) + 1)
        ranks = np.array(ranks)
        typo = np.array([q["typo"] for q in queries])
        m = {
            "available": True,
            "recall_at_1": round(float((ranks <= 1).mean()), 4),
            "recall_at_3": round(float((ranks <= 3).mean()), 4),
            "mrr": round(float((1 / ranks).mean()), 4),
            "recall_at_3_typo_queries": round(float((ranks[typo] <= 3).mean()), 4),
            "recall_at_3_clean_queries": round(float((ranks[~typo] <= 3).mean()), 4),
            "retrieval_p50_ms": round(float(np.percentile(lat, 50)), 2),
        }
        report["systems"][name] = m
        log_run("public_benchmark", {"system": name, "dataset": "bitext", "documents": len(docs), "queries": len(queries)},
                {k: v for k, v in m.items() if k != "available"})
        print(f"{name:14s} R@1={m['recall_at_1']:.3f} R@3={m['recall_at_3']:.3f} MRR={m['mrr']:.3f} "
              f"R@3 typo={m['recall_at_3_typo_queries']:.3f} clean={m['recall_at_3_clean_queries']:.3f}")
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
