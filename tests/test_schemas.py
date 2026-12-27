"""Tests for unified Pydantic v2 API and JobManifest schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.pipeline.export_job import JobManifest
from src.domain.schemas import (
    HealthResponse,
    JobManifestSchema,
    JobResponse,
    ProbeResponse,
    QuotaPreflightResponse,
)


def test_job_manifest_schema_normalizes_and_ignores_extra_fields() -> None:
    raw = {
        "schema_version": 1,
        "job_id": "  abc123  ",
        "video_id": "  vid456 ",
        "request": {"url": "https://youtu.be/vid456"},
        "stage": "dubbing",
        "segments_total": -3,
        "segments_done": [2, 0, 2, "bad", True, 1],
        "filesize_bytes": True,
        "duration": 120,
        "future_field": "ignored",
    }
    manifest = JobManifest.from_dict(raw)
    assert manifest.job_id == "abc123"
    assert manifest.video_id == "vid456"
    assert manifest.segments_total == 0
    assert manifest.segments_done == [0, 1, 2]
    assert manifest.filesize_bytes is None
    assert manifest.duration == 120.0
    dumped = manifest.to_dict()
    assert "future_field" not in dumped
    assert dumped["segments_done"] == [0, 1, 2]


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"video_id": "v", "request": {"url": "https://youtu.be/v"}},
        {"job_id": "j", "video_id": "", "request": {"url": "https://youtu.be/v"}},
        {"job_id": "j", "video_id": "v", "request": {}},
        {"job_id": "j", "video_id": "v", "request": {"url": "   "}},
    ],
)
def test_job_manifest_schema_rejects_missing_required_fields(bad_payload: dict) -> None:
    with pytest.raises((ValidationError, ValueError)):
        JobManifestSchema.model_validate(bad_payload)


def test_response_schemas_appear_in_fastapi_openapi() -> None:
    from live_server import create_live_app

    app = create_live_app()
    spec = app.openapi()
    schemas = spec["components"]["schemas"]
    for model_cls in (
        ProbeResponse,
        QuotaPreflightResponse,
        JobResponse,
        HealthResponse,
    ):
        assert model_cls.__name__ in schemas
