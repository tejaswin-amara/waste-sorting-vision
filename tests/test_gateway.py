import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from wastesort import gateway


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(gateway, "get_predictor", lambda: lambda image: [])
    return TestClient(gateway.app)


def jpeg():
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32)).save(buffer, "JPEG")
    return buffer.getvalue()


def test_valid_image(client):
    assert client.post("/predict", content=jpeg()).json() == {"items": [], "count": 0}


def test_non_image_rejected(client):
    assert client.post("/predict", content=b"<svg></svg>").status_code == 415


def test_large_upload_rejected(client):
    body = b"0" * (gateway.MAX_BYTES + 1)
    assert client.post("/predict", content=body).status_code == 413


def test_busy_returns_503(client):
    with gateway.busy:
        reply = client.post("/predict", content=jpeg())
    assert reply.status_code == 503 and reply.headers["Retry-After"]


def test_model_failure_is_not_an_empty_success(client, monkeypatch):
    def broken():
        raise RuntimeError("no weights")

    monkeypatch.setattr(gateway, "get_predictor", broken)
    assert client.post("/predict", content=jpeg()).status_code == 503
