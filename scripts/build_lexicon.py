"""Build the general-English word list used by the spelling normaliser.

Source: the WordPiece vocabulary shipped with the local all-MiniLM-L6-v2 model
(models/all-MiniLM-L6-v2/tokenizer.json, Apache-2.0, the uncased BERT vocabulary). Only whole-word
entries made of 3 or more ASCII letters are kept; word pieces ("##ing"), digits and symbols are
dropped. The list is used for one thing: a question word found in it is treated as correctly spelt
and is never "corrected" towards a policy word. The committed file is the output of this script, so
the application does not need the model to use it.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "models" / "all-MiniLM-L6-v2" / "tokenizer.json"
TARGET = ROOT / "src" / "supportdesk" / "resources" / "english_words.txt"


def main() -> None:
    if not SOURCE.exists():
        sys.exit(f"{SOURCE.relative_to(ROOT)} not found: run scripts/download_model.py first")
    vocab = json.loads(SOURCE.read_text(encoding="utf-8"))["model"]["vocab"]
    words = sorted(w for w in vocab if re.fullmatch(r"[a-z]{3,}", w))
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text("\n".join(words) + "\n", encoding="utf-8")
    digest = hashlib.sha256(TARGET.read_bytes()).hexdigest()
    print(f"wrote {TARGET.relative_to(ROOT)}: {len(words)} words from {len(vocab)} vocabulary entries, sha256 {digest}")


if __name__ == "__main__":
    main()
