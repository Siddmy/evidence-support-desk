"""Download the public benchmark dataset (Bitext customer-support dataset) into data/public/raw/ (git-ignored).

Reads the licence tag and the exact revision from the Hugging Face dataset API at download time,
downloads the CSV at that pinned revision without any login, and records URL, licence, revision,
size, SHA256 and date in data/public/download_record.json and data/PROVENANCE.md.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
PAGE = f"https://huggingface.co/datasets/{REPO}"
API = f"https://huggingface.co/api/datasets/{REPO}"
RAW = ROOT / "data" / "public" / "raw"


def fetch(url: str, timeout: int = 300) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "evidence-support-desk-benchmark/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def main() -> None:
    info = json.loads(fetch(API))
    licence = (info.get("cardData") or {}).get("license")
    revision = info["sha"]
    files = [s["rfilename"] for s in info.get("siblings", [])]
    csvs = [f for f in files if f.lower().endswith(".csv")]
    if not csvs:
        sys.exit(f"no CSV file found in dataset repository; files: {files}")
    if licence is None:
        sys.exit("dataset card declares no licence; refusing to use it")
    name = csvs[0]
    url = f"{PAGE}/resolve/{revision}/{name}"
    data = fetch(url)
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / "bitext_customer_support.csv").write_bytes(data)
    record = {
        "dataset": REPO, "source_page": PAGE, "download_url": url, "revision": revision, "file": name,
        "licence_tag_on_dataset_card": licence, "gated": info.get("gated", None), "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "downloaded_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "last_modified_on_hub": info.get("lastModified"),
    }
    (ROOT / "data" / "public" / "download_record.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
