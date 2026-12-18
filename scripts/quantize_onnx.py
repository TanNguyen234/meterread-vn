"""Reproducible Static QDQ INT8 quantization and verification for MeterRead-VN v2 ONNX models."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from meterread_infer import (
    MeterReadONNX,
    greedy_ctc_stats,
    letterbox_rgb,
    to_nchw_norm,
    unletterbox_mask,
    validate_reading,
    warp_meter_strip,
)

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class _DetCalibReader(CalibrationDataReader):
    def __init__(self, data_root: Path, rows: list[dict[str, str]]):
        self.items = []
        for r in rows:
            with Image.open(data_root / "images" / r["photo_name"]) as im:
                orig = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
            lb, _, _, _, _ = letterbox_rgb(orig, 320, 114)
            self.items.append({"image": to_nchw_norm(lb[None], MEAN, STD)})
        self.idx = 0

    def get_next(self):
        if self.idx >= len(self.items):
            return None
        item = self.items[self.idx]
        self.idx += 1
        return item


class _RecCalibReader(CalibrationDataReader):
    def __init__(self, data_root: Path, rows: list[dict[str, str]]):
        self.items = []
        for r in rows:
            with Image.open(data_root / "images" / r["photo_name"]) as im:
                orig = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
            with Image.open(data_root / "masks" / r["photo_name"]) as mk:
                gt = (np.asarray(ImageOps.exif_transpose(mk).convert("L")) > 127).astype(np.uint8)
            strip, _ = warp_meter_strip(orig, gt, 256, 48, 1.08, 1.18)
            if strip is not None:
                s0 = to_nchw_norm(strip[None], MEAN, STD)
                pair = np.ascontiguousarray(np.concatenate([s0, s0[:, :, ::-1, ::-1]], axis=0), dtype=np.float32)
                self.items.append({"strip": pair})
        self.idx = 0

    def get_next(self):
        if self.idx >= len(self.items):
            return None
        item = self.items[self.idx]
        self.idx += 1
        return item


def quantize_models(
    release_dir: Path,
    data_dir: Path,
    split_csv: Path,
    calib_limit: int = 80,
) -> dict[str, str]:
    data_root = data_dir / "WaterMeters" if (data_dir / "WaterMeters" / "data.csv").is_file() else data_dir
    rows = list(csv.DictReader(split_csv.open(encoding="utf-8")))
    calib_rows = [r for r in rows if r["role"] == "train" and r["gt_dec3"] != "000"][:calib_limit]

    det_fp32 = release_dir / "models" / "det_unet_v2_320.onnx"
    rec_fp32 = release_dir / "models" / "rec_crnn_v2_48x256.onnx"
    det_int8 = release_dir / "models" / "det_unet_v2_320_int8.onnx"
    rec_int8 = release_dir / "models" / "rec_crnn_v2_48x256_int8.onnx"

    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = Path(tmp_s)
        det_prep = tmp / "det_prep.onnx"
        rec_prep = tmp / "rec_prep.onnx"
        quant_pre_process(str(det_fp32), str(det_prep))
        quant_pre_process(str(rec_fp32), str(rec_prep))

        quantize_static(
            str(det_prep),
            str(det_int8),
            _DetCalibReader(data_root, calib_rows),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
        )
        quantize_static(
            str(rec_prep),
            str(rec_int8),
            _RecCalibReader(data_root, calib_rows),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
        )

    return {"det_int8": str(det_int8), "rec_int8": str(rec_int8)}


def verify_int8(release_dir: Path, data_dir: Path, split_csv: Path) -> dict[str, float]:
    data_root = data_dir / "WaterMeters" if (data_dir / "WaterMeters" / "data.csv").is_file() else data_dir
    rows = list(csv.DictReader(split_csv.open(encoding="utf-8")))
    test_rows = [r for r in rows if r["role"] == "test"]

    engine = MeterReadONNX(release_dir, use_int8=True)
    lat_ms = []
    int5_ok = full8_ok = has_dec_n = auto_n = auto_ok = 0

    for r in test_rows:
        with Image.open(data_root / "images" / r["photo_name"]) as im:
            im_ex = ImageOps.exif_transpose(im).convert("RGB")
        t0 = time.perf_counter()
        res = engine.predict(im_ex, fix_exif=False)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        if (res["int_reading"] or "") == r["gt_int5"]:
            int5_ok += 1
        if r["gt_dec3"] != "000":
            has_dec_n += 1
            if (res["reading"] or "") == r["gt_full"]:
                full8_ok += 1
        if res["status"] == "AUTO_ACCEPT":
            auto_n += 1
            if (res["int_reading"] or "") == r["gt_int5"]:
                auto_ok += 1

    n = len(test_rows)
    return {
        "n": n,
        "median_ms": round(statistics.median(lat_ms), 2),
        "mean_ms": round(statistics.mean(lat_ms), 2),
        "int5_EM": round(int5_ok / n, 4),
        "full8_EM": round(full8_ok / has_dec_n, 4),
        "auto_accept_cov": round(auto_n / n, 4),
        "auto_accept_int5_EM": round(auto_ok / max(auto_n, 1), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Quantize v2 ONNX models to Static QDQ INT8 and verify.")
    ap.add_argument("--release-dir", type=Path, default=REPO_ROOT)
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "raw" / "yandextoloka")
    ap.add_argument("--split-csv", type=Path, default=REPO_ROOT / "reports" / "toloka_split_v2.csv")
    ap.add_argument("--calib-limit", type=int, default=80)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    paths = quantize_models(args.release_dir, args.data_dir, args.split_csv, args.calib_limit)
    print("Quantized models:", paths)
    if args.verify:
        metrics = verify_int8(args.release_dir, args.data_dir, args.split_csv)
        print("Verification:", json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
