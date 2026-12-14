import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("SUPPORTDESK_DISABLE_EMBEDDINGS", "1")  # API tests never load the optional model
os.environ.setdefault("SUPPORTDESK_DISABLE_MLFLOW", "1")

from supportdesk.corpus import load_corpus  # noqa: E402
from supportdesk.engine import SupportDeskEngine  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "embedding: needs the optional sentence-embedding model (skipped when absent)")


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def docs():
    return load_corpus()


@pytest.fixture(scope="session")
def engine() -> SupportDeskEngine:
    """Engine without the optional embedding model: fast, offline, deterministic."""
    return SupportDeskEngine(enable_embeddings=False)


def make_doc(**overrides) -> dict:
    """A minimal valid policy document as a plain dict, for schema and resolution tests."""
    base = {
        "doc_id": "POL-TEST-001.v1", "policy_id": "POL-TEST-001", "title": "Test Policy", "topic": "billing",
        "version": 1, "status": "current", "effective_date": "2025-01-01", "supersedes": None,
        "authority": "company_policy", "region": "GLOBAL", "owner": "QA",
        "sections": [{"section_id": "POL-TEST-001-S1", "heading": "Rule", "text": "This is the rule text for the test policy."}],
    }
    base.update(overrides)
    return base
