"""FastAPI field-sync backend & Web Review / Active-Learning Console for MeterRead-VN."""
from __future__ import annotations

import csv
import io
import json
import os
import uuid
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel

from backend.db import MeterDatabase
from backend.seed import seed_if_empty
from meterread_infer import MeterReadONNX, validate_reading

REPO_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"


class ReviewRequest(BaseModel):
    human_label: str | None = None
    action: str = "confirm"
    reviewer_note: str = ""


class SyncReadingRequest(BaseModel):
    meter_id: int | None = None
    route_id: int | None = None
    meter_code: str = "ADHOC"
    ai_reading: str | None = None
    ai_int_reading: str | None = None
    ai_dec_reading: str | None = None
    human_label: str | None = None
    conf: float = 0.0
    orient_prob: float = 1.0
    rot180: bool = False
    status: str = "REVIEW"
    flags: list[str] = []
    confidence_tier: str = "LOW"
    char_confs: list[float] = []
    box: list[list[int]] | None = None
    usage: int | None = None
    reviewer_note: str = ""
    image_base64: str | None = None
    strip_base64: str | None = None


def _save_image_bytes(raw: bytes, dest: Path) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(io.BytesIO(raw)) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        rgb.save(dest, format="JPEG", quality=92)
    return dest.name


def _save_rgb_array(arr: np.ndarray, dest: Path) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(dest, format="PNG")
    return dest.name


def create_app(
    release_dir: Path | None = None,
    db_path: Path | None = None,
    captures_dir: Path | None = None,
    use_int8: bool | None = None,
) -> FastAPI:
    root = release_dir or REPO_ROOT
    data_dir = root / "data" / "app"
    db = MeterDatabase(db_path or (data_dir / "meterread.db"))
    seed_if_empty(db)
    cap_dir = captures_dir or (data_dir / "captures")
    cap_dir.mkdir(parents=True, exist_ok=True)

    int8_flag = (
        use_int8
        if use_int8 is not None
        else (os.environ.get("METERREAD_USE_INT8", "1") == "1" and (root / "models" / "det_unet_v2_320_int8.onnx").is_file())
    )

    state: dict[str, Any] = {"engine": None, "use_int8": int8_flag}

    def get_engine() -> MeterReadONNX:
        if state["engine"] is None:
            state["engine"] = MeterReadONNX(root, use_int8=state["use_int8"])
        return state["engine"]

    app = FastAPI(title="MeterRead-VN Field AI Console", version="2.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        if not html_path.is_file():
            raise HTTPException(status_code=404, detail="Console UI not found")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/captures/{filename}")
    def get_capture(filename: str) -> FileResponse:
        safe_name = Path(filename).name
        target = cap_dir / safe_name
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Capture not found")
        return FileResponse(target)

    @app.get("/api/v1/health")
    def health() -> dict[str, Any]:
        cfg = json.loads((root / "pipeline_config.json").read_text(encoding="utf-8"))
        arts = cfg["artifacts"]
        variant = "int8" if state["use_int8"] else "fp32"
        return {
            "status": "ok",
            "version": cfg.get("version", "2.0.0"),
            "model_variant": variant,
            "det_onnx": arts.get("det_onnx_int8") if state["use_int8"] else arts.get("det_onnx"),
            "rec_onnx": arts.get("rec_onnx_int8") if state["use_int8"] else arts.get("rec_onnx"),
            "routes_count": len(db.list_routes()),
            "telemetry": db.telemetry(),
        }

    @app.get("/api/v1/routes")
    def list_routes() -> dict[str, Any]:
        return {"routes": db.list_routes()}

    @app.get("/api/v1/routes/{route_id}/meters")
    def list_route_meters(route_id: int) -> dict[str, Any]:
        meters = db.list_route_meters(route_id)
        if not meters:
            routes = [r for r in db.list_routes() if r["id"] == route_id]
            if not routes:
                raise HTTPException(status_code=404, detail="Route not found")
        return {"route_id": route_id, "meters": meters}

    @app.get("/api/v1/telemetry")
    def telemetry() -> dict[str, Any]:
        return db.telemetry()

    @app.get("/api/v1/readings")
    def list_readings(
        status: str | None = None,
        reviewed: bool | None = None,
        route_id: int | None = None,
        source: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        return {
            "readings": db.list_readings(
                status=status,
                reviewed=reviewed,
                route_id=route_id,
                source=source,
                limit=limit,
            )
        }

    @app.get("/api/v1/readings/{reading_id}")
    def get_reading(reading_id: int) -> dict[str, Any]:
        rec = db.get_reading(reading_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Reading not found")
        return rec

    @app.post("/api/v1/readings/predict")
    async def predict_reading(
        image: UploadFile = File(...),
        meter_id: int | None = Form(default=None),
        require_prev: bool = Form(default=False),
        override_prev: str | None = Form(default=None),
        human_label: str | None = Form(default=None),
    ) -> dict[str, Any]:
        raw = await image.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Empty image upload")

        meter = db.get_meter(meter_id) if meter_id is not None else None
        if meter_id is not None and meter is None:
            raise HTTPException(status_code=404, detail="Meter not found")

        prev_reading = override_prev if override_prev is not None else (meter["prev_reading"] if meter else None)
        history_usages = meter["history_usages"] if meter else None
        n_digits = meter["n_digits"] if meter else None

        with Image.open(io.BytesIO(raw)) as im:
            im_ex = ImageOps.exif_transpose(im).convert("RGB")
            engine = get_engine()
            res = engine.predict(
                im_ex,
                n_digits=n_digits,
                prev_reading=prev_reading,
                history_usages=history_usages,
                fix_exif=False,
                return_strip=True,
                require_prev=require_prev,
            )

        uid = uuid.uuid4().hex[:12]
        img_name = _save_image_bytes(raw, cap_dir / f"{uid}_orig.jpg")
        strip_arr = res.pop("strip_rgb", None)
        strip_name = _save_rgb_array(strip_arr, cap_dir / f"{uid}_strip.png") if strip_arr is not None else None

        reviewed = bool(human_label and human_label.strip())
        final_status = "CONFIRMED" if reviewed else res["status"]

        saved = db.insert_reading(
            {
                "meter_id": meter["id"] if meter else None,
                "route_id": meter["route_id"] if meter else None,
                "meter_code": meter["code"] if meter else "ADHOC",
                "source": "server_predict",
                "ai_reading": res["reading"],
                "ai_int_reading": res["int_reading"],
                "ai_dec_reading": res["dec_reading"],
                "human_label": human_label.strip() if reviewed else None,
                "conf": res["conf"],
                "orient_prob": res["orient_prob"],
                "rot180": res["rot180"],
                "status": final_status,
                "flags": res["flags"],
                "confidence_tier": res["confidence_tier"],
                "char_confs": res["char_confs"],
                "box": res["box"],
                "usage": res["usage"],
                "image_file": img_name,
                "strip_file": strip_name,
                "reviewed": reviewed,
            }
        )
        return saved

    @app.post("/api/v1/readings/sync")
    def sync_ondevice_reading(body: SyncReadingRequest) -> dict[str, Any]:
        import base64

        meter = db.get_meter(body.meter_id) if body.meter_id is not None else None
        uid = uuid.uuid4().hex[:12]
        img_name = None
        strip_name = None
        if body.image_base64:
            img_name = _save_image_bytes(base64.b64decode(body.image_base64), cap_dir / f"{uid}_orig.jpg")
        if body.strip_base64:
            strip_bytes = base64.b64decode(body.strip_base64)
            with Image.open(io.BytesIO(strip_bytes)) as sim:
                strip_name = _save_rgb_array(np.asarray(sim.convert("RGB")), cap_dir / f"{uid}_strip.png")

        # Re-validate on server if meter context exists so business rules stay consistent
        status = body.status
        flags = list(body.flags)
        usage = body.usage
        if meter and body.ai_reading:
            recheck = validate_reading(
                body.ai_reading,
                body.conf,
                n_digits=meter["n_digits"],
                prev_reading=meter["prev_reading"],
                history_usages=meter["history_usages"],
                orient_prob=body.orient_prob,
            )
            flags = recheck["flags"]
            usage = recheck["usage"]
            status = "CONFIRMED" if body.human_label else recheck["status"]

        reviewed = bool(body.human_label and body.human_label.strip())
        if reviewed and status != "FLAGGED":
            status = "CONFIRMED"

        return db.insert_reading(
            {
                "meter_id": meter["id"] if meter else body.meter_id,
                "route_id": meter["route_id"] if meter else body.route_id,
                "meter_code": meter["code"] if meter else body.meter_code,
                "source": "mobile_ondevice",
                "ai_reading": body.ai_reading,
                "ai_int_reading": body.ai_int_reading,
                "ai_dec_reading": body.ai_dec_reading,
                "human_label": body.human_label.strip() if reviewed else None,
                "conf": body.conf,
                "orient_prob": body.orient_prob,
                "rot180": body.rot180,
                "status": status,
                "flags": flags,
                "confidence_tier": body.confidence_tier,
                "char_confs": body.char_confs,
                "box": body.box,
                "usage": usage,
                "image_file": img_name,
                "strip_file": strip_name,
                "reviewed": reviewed,
                "reviewer_note": body.reviewer_note,
            }
        )

    @app.post("/api/v1/readings/{reading_id}/review")
    def review_reading(reading_id: int, body: ReviewRequest) -> dict[str, Any]:
        if body.action not in ("confirm", "correct", "flag"):
            raise HTTPException(status_code=400, detail="Invalid action")
        updated = db.review_reading(reading_id, body.human_label, body.action, body.reviewer_note)
        if not updated:
            raise HTTPException(status_code=404, detail="Reading not found")
        return updated

    @app.get("/api/v1/export/active-learning")
    def export_active_learning() -> StreamingResponse:
        rows = db.export_rows()
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            csv_buf = io.StringIO()
            fieldnames = [
                "reading_id",
                "meter_code",
                "source",
                "ai_reading",
                "human_label",
                "final_label",
                "was_corrected",
                "conf",
                "orient_prob",
                "rot180",
                "status",
                "flags",
                "box_json",
                "image_file",
                "strip_file",
                "created_at",
            ]
            writer = csv.DictWriter(csv_buf, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                final_lbl = r["human_label"] or r["ai_reading"] or ""
                was_corr = int(bool(r["human_label"] and r["ai_reading"] and r["human_label"] != r["ai_reading"]))
                writer.writerow(
                    {
                        "reading_id": r["id"],
                        "meter_code": r["meter_code"],
                        "source": r["source"],
                        "ai_reading": r["ai_reading"] or "",
                        "human_label": r["human_label"] or "",
                        "final_label": final_lbl,
                        "was_corrected": was_corr,
                        "conf": r["conf"],
                        "orient_prob": r["orient_prob"],
                        "rot180": r["rot180"],
                        "status": r["status"],
                        "flags": "|".join(r["flags"]),
                        "box_json": json.dumps(r["box"]) if r["box"] is not None else "",
                        "image_file": f"images/{r['image_file']}" if r["image_file"] else "",
                        "strip_file": f"strips/{r['strip_file']}" if r["strip_file"] else "",
                        "created_at": r["created_at"],
                    }
                )
                if r["image_file"]:
                    img_p = cap_dir / Path(r["image_file"]).name
                    if img_p.is_file():
                        zf.write(img_p, f"images/{img_p.name}")
                if r["strip_file"]:
                    st_p = cap_dir / Path(r["strip_file"]).name
                    if st_p.is_file():
                        zf.write(st_p, f"strips/{st_p.name}")
            zf.writestr("labels.csv", csv_buf.getvalue().encode("utf-8"))

        buf.seek(0)
        return StreamingResponse(
            buf,
            media_type="application/zip",
            headers={"Content-Disposition": "attachment; filename=meterread_active_learning_pack.zip"},
        )

    return app


app = create_app()
