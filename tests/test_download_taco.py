# DRAFT — UNTESTED
import io
from types import SimpleNamespace

import pytest
from PIL import Image

from data import download_taco


def test_rotated_fallback_is_kept_undistorted(monkeypatch):
    buffer = io.BytesIO()
    Image.new("RGB", (480, 640)).save(buffer, "JPEG")
    reply = SimpleNamespace(status_code=200, url="u", content=buffer.getvalue())
    monkeypatch.setattr(download_taco.requests, "get", lambda *a, **k: reply)
    content, resized = download_taco.fetch("u", (4000, 3000))
    assert resized
    with Image.open(io.BytesIO(content)) as image:
        assert image.size == (3000, 4000)
