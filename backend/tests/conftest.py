import os
import tempfile
from pathlib import Path
import pytest

_temporary = tempfile.TemporaryDirectory(prefix="cognify-tests-")
ROOT = Path(_temporary.name)
os.environ.update(DATA_DIR=str(ROOT), DATABASE_URL="sqlite:///" + str(ROOT / "metadata.db"), OFFLINE_MODE="true", USE_NEURAL_RETRIEVAL="false", USE_DOCLING="false", CHECKPOINTING_ENABLED="false", MODEL_REQUESTS_PER_MINUTE="0", API_KEY="test-key", LITELLM_LOCAL_MODEL_COST_MAP="true")

from fastapi.testclient import TestClient
from app.main import app
from app import store


@pytest.fixture
def client():
    with TestClient(app) as client:
        client.headers["X-API-Key"] = "test-key"
        yield client


@pytest.fixture
def kb(client):
    result = client.post("/api/knowledge-bases", json={"name": "Networks"})
    assert result.status_code == 201
    return result.json()["knowledge_base_id"]


@pytest.fixture
def populated(client, kb):
    sample = Path(__file__).resolve().parents[2] / "datasets" / "computer_networks.md"
    result = client.post(f"/api/knowledge-bases/{kb}/documents", files={"file": (sample.name, sample.read_bytes(), "text/markdown")})
    assert result.status_code == 201, result.text
    return kb, result.json()


@pytest.fixture(scope="session", autouse=True)
def cleanup():
    yield
    from app.retrieval import qdrant
    if qdrant.cache_info().currsize:
        qdrant().close()
        qdrant.cache_clear()
    store.engine.dispose()
    _temporary.cleanup()
