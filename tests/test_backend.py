"""Integration tests for FastAPI backend, SQLite store, and Active-Learning export."""
from __future__ import annotations

import base64
import csv
import io
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from backend.app import create_app

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_jpeg_bytes(w: int = 320, h: int = 240) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (180, 190, 200)).save(buf, format="JPEG")
    return buf.getvalue()


def test_routes_predict_sync_review_and_export(tmp_path: Path):
    app = create_app(
        release_dir=REPO_ROOT,
        db_path=tmp_path / "test.db",
        captures_dir=tmp_path / "captures",
        use_int8=True,
    )
    client = TestClient(app)

    # 1. HTML console & health
    home = client.get("/")
    assert home.status_code == 200
    assert "MeterRead-VN" in home.text

    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["routes_count"] == 2

    # 2. Seeded routes & meters
    routes = client.get("/api/v1/routes").json()["routes"]
    assert len(routes) == 2
    meters = client.get(f"/api/v1/routes/{routes[0]['id']}/meters").json()["meters"]
    assert len(meters) >= 4
    meter_id = meters[0]["id"]

    # 3. Server predict upload
    img_bytes = _make_jpeg_bytes()
    pred_res = client.post(
        "/api/v1/readings/predict",
        files={"image": ("meter.jpg", img_bytes, "image/jpeg")},
        data={"meter_id": str(meter_id), "require_prev": "true"},
    )
    assert pred_res.status_code == 200
    pred_body = pred_res.json()
    assert pred_body["meter_id"] == meter_id
    assert pred_body["image_url"] is not None
    assert client.get(pred_body["image_url"]).status_code == 200

    # 4. On-device sync from Flutter (normal reading -> AUTO_ACCEPT)
    sync_res = client.post(
        "/api/v1/readings/sync",
        json={
            "meter_id": meter_id,
            "route_id": routes[0]["id"],
            "meter_code": meters[0]["code"],
            "ai_reading": "00423.037",
            "ai_int_reading": "00423",
            "ai_dec_reading": "037",
            "conf": 0.994,
            "orient_prob": 0.999,
            "rot180": False,
            "status": "AUTO_ACCEPT",
            "flags": [],
            "confidence_tier": "HIGH",
            "char_confs": [0.998] * 9,
            "box": [[10, 10], [100, 10], [100, 40], [10, 40]],
            "image_base64": base64.b64encode(img_bytes).decode("ascii"),
            "strip_base64": base64.b64encode(_make_jpeg_bytes(256, 48)).decode("ascii"),
        },
    )
    assert sync_res.status_code == 200
    sync_body = sync_res.json()
    assert sync_body["source"] == "mobile_ondevice"
    assert sync_body["status"] == "AUTO_ACCEPT"
    assert sync_body["usage"] == 18  # 00423 - 00405

    # 5. Human review correction
    rev_res = client.post(
        f"/api/v1/readings/{sync_body['id']}/review",
        json={"human_label": "00424.037", "action": "correct", "reviewer_note": "Adjusted last digit"},
    )
    assert rev_res.status_code == 200
    rev_body = rev_res.json()
    assert rev_body["reviewed"] is True
    assert rev_body["human_label"] == "00424.037"

    # 6. Telemetry reflects correction
    tel = client.get("/api/v1/telemetry").json()
    assert tel["total_readings"] == 2
    assert tel["corrected_count"] == 1
    assert tel["ondevice_count"] == 1

    # 7. Active-Learning zip export
    exp = client.get("/api/v1/export/active-learning")
    assert exp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(exp.content)) as zf:
        names = zf.namelist()
        assert "labels.csv" in names
        csv_rows = list(csv.DictReader(io.StringIO(zf.read("labels.csv").decode("utf-8"))))
        assert len(csv_rows) == 2
        assert any(r["was_corrected"] == "1" for r in csv_rows)
