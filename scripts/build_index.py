"""Validate the corpus, resolve current versions and write an index manifest to artifacts/.

The retrieval matrices are small and are rebuilt in memory at start-up (well under a second without
the embedding model), so the manifest is an audit artefact: which section is current, which
versions were filtered out and why.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from supportdesk.corpus import build_section_records, corpus_summary, load_corpus  # noqa: E402


def main() -> None:
    docs = load_corpus()  # raises CorpusError with the file and field on any schema problem
    records = build_section_records(docs)
    out = ROOT / "artifacts"
    out.mkdir(exist_ok=True)
    with (out / "sections.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps({"uid": r.uid, "policy_id": r.policy_id, "section_id": r.section_id, "version": r.version,
                                "status": r.status, "effective_date": r.effective_date, "authority": r.authority,
                                "region": r.region, "is_current": r.is_current, "filter_reason": r.filter_reason,
                                "superseded_by": r.superseded_by, "heading": r.heading, "text": r.text}) + "\n")
    summary = corpus_summary(docs)
    (out / "index_manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("corpus valid")
    print(json.dumps(summary, indent=2))
    print("wrote artifacts/sections.jsonl and artifacts/index_manifest.json")


if __name__ == "__main__":
    main()
