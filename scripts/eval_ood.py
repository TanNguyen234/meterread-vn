"""Evaluate MeterRead-VN v1 ONNX models on the Kaggle Yandex Toloka OOD dataset."""
from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from meterread_infer import (
    MeterReadONNX,
    _sigmoid,
    greedy_ctc_stats,
    to_nchw_norm,
    validate_reading,
    warp_meter_strip,
)


def parse_ood_value(value_str: str) -> tuple[str, str, str]:
    """Convert numeric Toloka meter value into (gt_int5, gt_dec3, gt_full8).

    Example: '65.475' -> ('00065', '475', '00065475').
    """
    milli = int(round(float(value_str) * 1000.0))
    int_part = milli // 1000
    dec_part = milli % 1000
    gt_int5 = f"{int_part:05d}"
    gt_dec3 = f"{dec_part:03d}"
    return gt_int5, gt_dec3, gt_int5 + gt_dec3


def edit_distance(a: str, b: str) -> int:
    """Compute Levenshtein edit distance between two strings."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


def compute_mask_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> tuple[float, float]:
    """Return (IoU, Dice) between binary uint8 masks."""
    p = pred_mask > 0
    g = gt_mask > 0
    inter = float(np.logical_and(p, g).sum())
    p_sum = float(p.sum())
    g_sum = float(g.sum())
    union = p_sum + g_sum - inter
    iou = (inter + 1e-6) / (union + 1e-6)
    dice = (2.0 * inter + 1e-6) / (p_sum + g_sum + 1e-6)
    return iou, dice


def run_recognizer_only(engine: MeterReadONNX, strip: np.ndarray) -> tuple[str, float, float, bool, np.ndarray]:
    """Run DualOrientCRNN ONNX directly on a 48x192 RGB strip."""
    s0 = to_nchw_norm(strip[None], engine.mean, engine.std)
    pair = np.ascontiguousarray(np.concatenate([s0, s0[:, :, ::-1, ::-1]], axis=0), dtype=np.float32)
    ml, ol = engine.rec_sess.run(None, {engine.rec_key: pair})
    o0, o1 = float(ol[0]), float(ol[1])
    flip180 = o1 > o0
    chosen = ml[:, 1:2, :] if flip180 else ml[:, 0:1, :]
    txts, _, mis, _, _ = greedy_ctc_stats(chosen)
    oriented_strip = strip[::-1, ::-1].copy() if flip180 else strip
    return txts[0], float(mis[0]), _sigmoid(abs(o1 - o0)), flip180, oriented_strip


def render_failure_gallery(
    records: list[dict[str, Any]],
    data_root: Path,
    engine: MeterReadONNX,
    out_path: Path,
) -> None:
    """Render a 4x4 failure & success gallery (det fail, oracle fail, high-conf fail, e2e ok)."""
    det_fails = sorted([r for r in records if r["det_iou"] < 0.5], key=lambda x: x["det_iou"])[:4]
    oracle_fails = sorted(
        [r for r in records if r["det_iou"] >= 0.5 and not r["oracle_int5_ok"]],
        key=lambda x: -x["oracle_conf"],
    )[:4]
    high_conf_fails = sorted(
        [r for r in records if r["e2e_conf"] >= float(engine.cfg["recognition"]["conf_thr"]) and not r["e2e_int5_ok"]],
        key=lambda x: -x["e2e_conf"],
    )[:4]
    if len(high_conf_fails) < 4:
        used = {r["photo_name"] for r in high_conf_fails}
        extra = sorted(
            [r for r in records if not r["e2e_int5_ok"] and r["photo_name"] not in used],
            key=lambda x: -x["e2e_conf"],
        )
        high_conf_fails.extend(extra[: 4 - len(high_conf_fails)])
    e2e_ok = sorted([r for r in records if r["e2e_int5_ok"]], key=lambda x: -x["e2e_conf"])[:4]

    groups = [
        ("DET FAIL (IoU<0.5)", det_fails, (180, 0, 0)),
        ("ORACLE REC FAIL (IoU>=0.5)", oracle_fails, (180, 90, 0)),
        ("HIGH-CONF INT5 FAIL", high_conf_fails, (140, 0, 140)),
        ("E2E INT5 PASS", e2e_ok, (0, 130, 0)),
    ]

    tile_w, tile_h = 440, 300
    sheet = Image.new("RGB", (tile_w * 4, tile_h * 4), (225, 225, 225))
    dc, rc = engine.cfg["detection"], engine.cfg["recognition"]

    for row_idx, (tag, items, color) in enumerate(groups):
        for col_idx, rec in enumerate(items[:4]):
            fname = rec["photo_name"]
            with Image.open(data_root / "images" / fname) as raw_im:
                im_ex = ImageOps.exif_transpose(raw_im).convert("RGB")
            with Image.open(data_root / "masks" / fname) as raw_mk:
                mk_ex = ImageOps.exif_transpose(raw_mk).convert("L")
            orig = np.asarray(im_ex, dtype=np.uint8)
            gt_full = (np.asarray(mk_ex, dtype=np.uint8) > 127).astype(np.uint8)
            oh, ow = orig.shape[:2]

            or_strip, _ = warp_meter_strip(
                orig, gt_full, int(rc["img_w"]), int(rc["img_h"]), float(dc["pad_w"]), float(dc["pad_h"])
            )
            if or_strip is not None and rec["oracle_rot180"]:
                or_strip = or_strip[::-1, ::-1].copy()

            e2e = engine.predict(im_ex, return_strip=True)
            vis = orig.copy()
            cnts, _ = cv2.findContours(gt_full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                cv2.drawContours(vis, cnts, -1, (0, 220, 0), max(2, min(oh, ow) // 100))
            if e2e["box"] is not None:
                cv2.polylines(vis, [np.array(e2e["box"], dtype=np.int32)], True, (255, 0, 0), max(2, min(oh, ow) // 100))

            tile = Image.new("RGB", (tile_w, tile_h), (248, 248, 248))
            vis_pil = Image.fromarray(vis)
            vis_pil.thumbnail((210, 210))
            tile.paste(vis_pil, (8, 24))
            if or_strip is not None:
                tile.paste(Image.fromarray(or_strip).resize((192, 48)), (234, 42))
            if e2e.get("strip_rgb") is not None:
                tile.paste(Image.fromarray(e2e["strip_rgb"]).resize((192, 48)), (234, 118))

            dr = ImageDraw.Draw(tile)
            dr.text((8, 5), f"{tag} | {fname}", fill=color)
            dr.text((234, 24), f"Oracle: {rec['oracle_pred']} ({rec['oracle_conf']:.2f})", fill=(0, 120, 0))
            dr.text((234, 100), f"E2E: {rec['e2e_pred']} ({rec['e2e_conf']:.2f})", fill=(180, 0, 0))
            dr.text((8, 240), f"GT={rec['value']} (int5={rec['gt_int5']}) | IoU={rec['det_iou']:.3f}", fill=(20, 20, 20))
            dr.text((8, 260), f"status={rec['e2e_status']} | flags={rec['e2e_flags']}", fill=(20, 20, 20))
            sheet.paste(tile, (col_idx * tile_w, row_idx * tile_h))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def evaluate_ood(
    data_dir: Path,
    release_dir: Path,
    out_csv: Path,
    limit: int | None = None,
    gallery_out: Path | None = None,
) -> dict[str, Any]:
    """Run 3-track OOD evaluation (Detector, Oracle-Crop CRNN, End-to-End + Selective)."""
    data_root = data_dir / "WaterMeters" if (data_dir / "WaterMeters" / "data.csv").is_file() else data_dir
    rows = list(csv.DictReader((data_root / "data.csv").open(encoding="utf-8")))
    if limit is not None:
        rows = rows[:limit]

    engine = MeterReadONNX(release_dir)
    dc, rc = engine.cfg["detection"], engine.cfg["recognition"]
    sz = int(dc["input_size"])
    thr = float(dc["mask_thr"])
    thr_logit = math.log(thr / (1.0 - thr))
    conf_thr = float(rc["conf_thr"])

    records: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for idx, r in enumerate(rows, 1):
        fname = r["photo_name"]
        gt_int5, gt_dec3, gt_full8 = parse_ood_value(r["value"])
        poly = ast.literal_eval(r["location"])["data"]

        with Image.open(data_root / "images" / fname) as raw_im:
            exif_orient = int(raw_im.getexif().get(274, 1))
            im_ex = ImageOps.exif_transpose(raw_im).convert("RGB")
        with Image.open(data_root / "masks" / fname) as raw_mk:
            mk_ex = ImageOps.exif_transpose(raw_mk).convert("L")

        orig = np.asarray(im_ex, dtype=np.uint8)
        gt_full = (np.asarray(mk_ex, dtype=np.uint8) > 127).astype(np.uint8)
        oh, ow = orig.shape[:2]
        orientation = "portrait" if oh > ow else "landscape"

        # 1) Detector pass (320x320 ONNX)
        resized = np.asarray(im_ex.resize((sz, sz), Image.BILINEAR), dtype=np.uint8)
        logits_d = engine.det_sess.run(None, {engine.det_key: to_nchw_norm(resized[None], engine.mean, engine.std)})[0]
        pred_mask_320 = (logits_d[0, 0] >= thr_logit).astype(np.uint8)
        pred_mask_full = cv2.resize(pred_mask_320, (ow, oh), interpolation=cv2.INTER_NEAREST)
        det_iou, det_dice = compute_mask_metrics(pred_mask_full, gt_full)

        # 2) Oracle-Crop recognition pass (GT mask -> warp_meter_strip -> DualOrientCRNN)
        or_strip, _ = warp_meter_strip(
            orig, gt_full, int(rc["img_w"]), int(rc["img_h"]), float(dc["pad_w"]), float(dc["pad_h"])
        )
        if or_strip is not None:
            or_pred, or_conf, or_op, or_rot, _ = run_recognizer_only(engine, or_strip)
        else:
            or_pred, or_conf, or_op, or_rot = "", 0.0, 0.0, False

        # 3) End-to-End pass reusing logits_d (exact same logic as MeterReadONNX.predict)
        bc = engine.cfg["business_rules"]
        e2e_strip, e2e_box = warp_meter_strip(
            orig,
            pred_mask_320,
            int(rc["img_w"]),
            int(rc["img_h"]),
            float(dc["pad_w"]),
            float(dc["pad_h"]),
        )
        if e2e_strip is None or e2e_box is None:
            e2e = validate_reading("", 0.0, conf_thr=conf_thr, detect_ok=False)
            e2e.update({"rot180": False, "box": None})
        else:
            e2e_txt, e2e_min_conf, e2e_op, e2e_rot, _ = run_recognizer_only(engine, e2e_strip)
            e2e = validate_reading(
                e2e_txt,
                e2e_min_conf,
                conf_thr=conf_thr,
                orient_prob=e2e_op,
                orient_thr=float(rc["orient_thr"]),
                max_usage_abs=int(bc["max_usage_abs"]),
                spike_factor=float(bc["spike_factor"]),
                min_spike_abs=int(bc["min_spike_abs"]),
                detect_ok=True,
            )
            e2e.update({"rot180": e2e_rot, "box": e2e_box.tolist()})
        e2e_pred = e2e["reading"] or ""

        records.append(
            {
                "photo_name": fname,
                "value": r["value"],
                "gt_int5": gt_int5,
                "gt_dec3": gt_dec3,
                "gt_full8": gt_full8,
                "width": ow,
                "height": oh,
                "orientation": orientation,
                "exif_orient": exif_orient,
                "poly_pts": len(poly),
                "gt_area_pct": round(float(gt_full.mean()) * 100.0, 3),
                "det_iou": round(det_iou, 5),
                "det_dice": round(det_dice, 5),
                "det_found": int(e2e["box"] is not None),
                "oracle_pred": or_pred,
                "oracle_len": len(or_pred),
                "oracle_conf": round(or_conf, 5),
                "oracle_orient_prob": round(or_op, 5),
                "oracle_rot180": bool(or_rot),
                "oracle_full8_ok": int(or_pred == gt_full8),
                "oracle_int5_ok": int(len(or_pred) >= 5 and or_pred[:5] == gt_int5),
                "e2e_pred": e2e_pred,
                "e2e_len": len(e2e_pred),
                "e2e_conf": float(e2e["conf"]),
                "e2e_orient_prob": float(e2e["orient_prob"]),
                "e2e_rot180": bool(e2e["rot180"]),
                "e2e_status": e2e["status"],
                "e2e_flags": "|".join(e2e["flags"]),
                "e2e_full8_ok": int(e2e_pred == gt_full8),
                "e2e_int5_ok": int(len(e2e_pred) >= 5 and e2e_pred[:5] == gt_int5),
            }
        )
        if idx % 200 == 0 or idx == len(rows):
            dt = time.perf_counter() - t0
            print(f"[OOD] {idx}/{len(rows)} ({idx / dt:.1f} img/s, {dt:.1f}s)", flush=True)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    n = len(records)
    ious = np.array([r["det_iou"] for r in records])
    dices = np.array([r["det_dice"] for r in records])

    or_full8_em = sum(r["oracle_full8_ok"] for r in records) / n
    or_int5_em = sum(r["oracle_int5_ok"] for r in records) / n
    or_ed_full8 = sum(edit_distance(r["gt_full8"], r["oracle_pred"]) for r in records) / (n * 8)

    e2e_full8_em = sum(r["e2e_full8_ok"] for r in records) / n
    e2e_int5_em = sum(r["e2e_int5_ok"] for r in records) / n
    e2e_ed_full8 = sum(edit_distance(r["gt_full8"], r["e2e_pred"]) for r in records) / (n * 8)

    auto_recs = [r for r in records if r["e2e_status"] == "AUTO_ACCEPT"]
    conf_recs = [r for r in records if r["e2e_conf"] >= conf_thr]

    summary = {
        "n_images": n,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "detector": {
            "mIoU": round(float(ious.mean()), 4),
            "median_IoU": round(float(np.median(ious)), 4),
            "Dice": round(float(dices.mean()), 4),
            "recall_0_5": round(float((ious >= 0.5).mean()), 4),
            "recall_0_75": round(float((ious >= 0.75).mean()), 4),
            "det_found_rate": round(sum(r["det_found"] for r in records) / n, 4),
            "by_orientation": {
                ori: {
                    "n": len(sub := [r for r in records if r["orientation"] == ori]),
                    "mIoU": round(float(np.mean([r["det_iou"] for r in sub])), 4),
                    "recall_0_5": round(float(np.mean([r["det_iou"] >= 0.5 for r in sub])), 4),
                }
                for ori in ("portrait", "landscape")
                if any(r["orientation"] == ori for r in records)
            },
        },
        "oracle_rec": {
            "full8_EM": round(or_full8_em, 4),
            "int5_prefix_EM": round(or_int5_em, 4),
            "full8_CER": round(or_ed_full8, 4),
            "len_dist": dict(sorted(Counter(r["oracle_len"] for r in records).items())),
        },
        "end_to_end": {
            "full8_EM": round(e2e_full8_em, 4),
            "int5_prefix_EM": round(e2e_int5_em, 4),
            "full8_CER": round(e2e_ed_full8, 4),
            "len_dist": dict(sorted(Counter(r["e2e_len"] for r in records).items())),
            "auto_accept_n": len(auto_recs),
            "auto_accept_cov": round(len(auto_recs) / n, 4),
            "auto_accept_int5_EM": round(sum(r["e2e_int5_ok"] for r in auto_recs) / len(auto_recs), 4) if auto_recs else 0.0,
            "auto_accept_full8_EM": round(sum(r["e2e_full8_ok"] for r in auto_recs) / len(auto_recs), 4) if auto_recs else 0.0,
            "min_conf_ge_thr_n": len(conf_recs),
            "min_conf_ge_thr_int5_EM": round(sum(r["e2e_int5_ok"] for r in conf_recs) / len(conf_recs), 4) if conf_recs else 0.0,
        },
    }

    if gallery_out is not None and n >= 16:
        render_failure_gallery(records, data_root, engine, gallery_out)

    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate MeterRead-VN v1 ONNX on Kaggle OOD dataset.")
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "raw" / "yandextoloka")
    ap.add_argument("--release-dir", type=Path, default=REPO_ROOT)
    ap.add_argument("--out-csv", type=Path, default=REPO_ROOT / "reports" / "ood_kaggle_preds_v1.csv")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--gallery-out", type=Path, default=None)
    args = ap.parse_args()

    summary = evaluate_ood(args.data_dir, args.release_dir, args.out_csv, args.limit, args.gallery_out)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
