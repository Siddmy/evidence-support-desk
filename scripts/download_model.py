"""Download the optional sentence-embedding model once and save it under ./models (git-ignored).

Needs the optional dependencies in requirements-embeddings.txt and network access.
The application itself never downloads anything: it only loads the model from ./models
(or from the path in SUPPORTDESK_EMBED_MODEL) and silently skips embedding systems when it is absent.
"""
from pathlib import Path

from sentence_transformers import SentenceTransformer

NAME = "sentence-transformers/all-MiniLM-L6-v2"
target = Path(__file__).resolve().parents[1] / "models" / "all-MiniLM-L6-v2"
target.parent.mkdir(exist_ok=True)
SentenceTransformer(NAME, device="cpu").save(str(target))
print(f"saved {NAME} to models/all-MiniLM-L6-v2")
