"""MeterRead-VN v2.2 training, Static QDQ INT8 quantization & strict non-regression benchmark.

Key upgrades over v2.0:
  1. Fast XNNPACK-native Detector: MobileNetV2-LiteUNet (pure Conv/BN/ReLU6, zero Hardswish)
     outputting 160x160 mask logits (4x smaller MethodChannel transfer & 4x faster BFS)
     with 10% hard-negative background bars/distractors during training.
  2. Multi-Decimal Recognition (0/1/2/3 red decimal wheels + 4/5/6 integer wheels):
     DualOrientCRNN-12 trained on Dryad + Toloka + proportional synthetic 1/2/3-decimal
     and 4-digit strips with mild live-camera blur/softness augmentation.
  3. On-Kaggle Static QDQ INT8 quantization + held-out multi-decimal (n=600) & Toloka E2E
     head-to-head comparison against v2.0 non-regression gates.
"""
from __future__ import annotations

import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

SEED = 42
DET_SIZE = 320
DET_OUT_SIZE = 160
LETTERBOX_FILL = 114
IMG_H, IMG_W = 48, 256
BLANK_ID = 0
CTC_CHARS = "0123456789."
NUM_CLASSES = 1 + len(CTC_CHARS)  # 0=blank, 1..10='0'..'9', 11='.'
CHAR_TO_ID = {ch: i + 1 for i, ch in enumerate(CTC_CHARS)}
IMAGENET_MEAN_TUPLE = (0.485, 0.456, 0.406)
IMAGENET_STD_TUPLE = (0.229, 0.224, 0.225)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def letterbox_params(orig_h: int, orig_w: int, target: int = DET_SIZE) -> tuple[int, int, int, int, float]:
    scale = min(target / float(orig_w), target / float(orig_h))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    pad_x = (target - new_w) // 2
    pad_y = (target - new_h) // 2
    return pad_x, pad_y, new_w, new_h, scale


def letterbox_rgb(
    img_u8: np.ndarray, target: int = DET_SIZE, fill: int = LETTERBOX_FILL
) -> tuple[np.ndarray, int, int, int, int]:
    oh, ow = img_u8.shape[:2]
    pad_x, pad_y, new_w, new_h, _ = letterbox_params(oh, ow, target)
    interp = cv2.INTER_AREA if (new_w < ow or new_h < oh) else cv2.INTER_LINEAR
    resized = cv2.resize(img_u8, (new_w, new_h), interpolation=interp)
    canvas = np.full((target, target, 3), fill, dtype=np.uint8)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return canvas, pad_x, pad_y, new_w, new_h


def letterbox_mask(mask_u8: np.ndarray, target: int = DET_SIZE) -> np.ndarray:
    oh, ow = mask_u8.shape[:2]
    pad_x, pad_y, new_w, new_h, _ = letterbox_params(oh, ow, target)
    resized = cv2.resize(mask_u8, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((target, target), dtype=np.uint8)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return canvas


def unletterbox_mask(mask_sq: np.ndarray, orig_h: int, orig_w: int, target: int | None = None) -> np.ndarray:
    t = int(mask_sq.shape[0]) if target is None else int(target)
    pad_x, pad_y, new_w, new_h, _ = letterbox_params(orig_h, orig_w, t)
    return mask_sq[pad_y : pad_y + new_h, pad_x : pad_x + new_w]


def unletterbox_mask_fullres(mask_sq: np.ndarray, orig_h: int, orig_w: int, target: int | None = None) -> np.ndarray:
    crop = unletterbox_mask(mask_sq, orig_h, orig_w, target)
    return cv2.resize(crop.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)


def to_nchw_norm(imgs_u8: np.ndarray) -> np.ndarray:
    m = np.asarray(IMAGENET_MEAN_TUPLE, dtype=np.float32).reshape(1, 3, 1, 1)
    s = np.asarray(IMAGENET_STD_TUPLE, dtype=np.float32).reshape(1, 3, 1, 1)
    arr = np.transpose(imgs_u8, (0, 3, 1, 2)).astype(np.float32) / 255.0
    return np.ascontiguousarray((arr - m) / s, dtype=np.float32)


def parse_ood_value(value_str: str | float) -> tuple[str, str, str]:
    milli = int(round(float(value_str) * 1000.0))
    int_part = milli // 1000
    dec_part = milli % 1000
    gt_int5 = f"{int_part:05d}"
    gt_dec3 = f"{dec_part:03d}"
    return gt_int5, gt_dec3, f"{gt_int5}.{gt_dec3}"


def build_toloka_split(df, seed: int = SEED):
    out = df.copy()
    parsed = out["value"].map(parse_ood_value)
    out["gt_int5"] = parsed.map(lambda t: t[0])
    out["gt_dec3"] = parsed.map(lambda t: t[1])
    out["gt_full"] = parsed.map(lambda t: t[2])
    out["val_group"] = out["value"].map(lambda v: round(float(v), 3))

    groups = sorted(out["val_group"].unique().tolist())
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    n_g = len(groups)
    n_tr = int(round(0.70 * n_g))
    n_va = int(round(0.10 * n_g))
    role_map: dict[float, str] = {}
    for g in groups[:n_tr]:
        role_map[g] = "train"
    for g in groups[n_tr : n_tr + n_va]:
        role_map[g] = "val"
    for g in groups[n_tr + n_va :]:
        role_map[g] = "test"
    out["role"] = out["val_group"].map(role_map)

    tr_g = set(out.loc[out["role"] == "train", "val_group"])
    va_g = set(out.loc[out["role"] == "val", "val_group"])
    te_g = set(out.loc[out["role"] == "test", "val_group"])
    assert tr_g.isdisjoint(va_g) and tr_g.isdisjoint(te_g) and va_g.isdisjoint(te_g)
    tr_p = set(out.loc[out["role"] == "train", "photo_name"])
    va_p = set(out.loc[out["role"] == "val", "photo_name"])
    te_p = set(out.loc[out["role"] == "test", "photo_name"])
    assert tr_p.isdisjoint(va_p) and tr_p.isdisjoint(te_p) and va_p.isdisjoint(te_p)
    return out


def warp_meter_strip(
    rgb: np.ndarray,
    mask: np.ndarray,
    out_w: int = IMG_W,
    out_h: int = IMG_H,
    pad_w: float = 1.08,
    pad_h: float = 1.18,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    bw = (mask > 0).astype(np.uint8)
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, None
    cnt = max(cnts, key=cv2.contourArea).astype(np.float32)
    mh, mw = bw.shape[:2]
    oh, ow = rgb.shape[:2]
    cnt[:, 0, 0] *= ow / mw
    cnt[:, 0, 1] *= oh / mh
    if cv2.contourArea(cnt) < 16.0:
        return None, None
    quad = cv2.boxPoints(cv2.minAreaRect(cnt)).astype(np.float32)
    e1, e2 = quad[1] - quad[0], quad[2] - quad[1]
    l1, l2 = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
    if l1 < 2.0 or l2 < 2.0:
        return None, None
    u, v, lw, lh = (e1 / l1, e2 / l2, l1, l2) if l1 >= l2 else (e2 / l2, e1 / l1, l2, l1)
    if u[0] < 0.0:
        u = -u
    if u[0] * v[1] - u[1] * v[0] < 0.0:
        v = -v
    center = quad.mean(axis=0)
    hw, hh = 0.5 * lw * pad_w, 0.5 * lh * pad_h
    src = np.stack(
        [
            center - hw * u - hh * v,
            center + hw * u - hh * v,
            center + hw * u + hh * v,
            center - hw * u + hh * v,
        ],
        axis=0,
    ).astype(np.float32)
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    mat = cv2.getPerspectiveTransform(src, dst)
    strip = cv2.warpPerspective(rgb, mat, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return strip, src.astype(np.int32)


def decode_ctc_12_np(logits_tbc: np.ndarray, chars: str = CTC_CHARS) -> tuple[list[str], list[float], list[float]]:
    z = logits_tbc - np.max(logits_tbc, axis=2, keepdims=True)
    ez = np.exp(z)
    probs = ez / np.sum(ez, axis=2, keepdims=True)
    part = np.partition(probs, -2, axis=2)
    p1_bt = part[:, :, -1].T
    id_bt = np.argmax(probs, axis=2).T
    texts, mean_p, min_p = [], [], []
    for ids, p1s in zip(id_bt, p1_bt):
        out_ch, peaks = [], []
        prev, best_p = BLANK_ID, 0.0
        for raw_i, p1 in zip(ids, p1s):
            cid = int(raw_i)
            if cid == BLANK_ID:
                if prev != BLANK_ID:
                    peaks.append(best_p)
            elif cid == prev:
                best_p = max(best_p, float(p1))
            else:
                if prev != BLANK_ID:
                    peaks.append(best_p)
                if 1 <= cid <= len(chars):
                    out_ch.append(chars[cid - 1])
                best_p = float(p1)
            prev = cid
        if prev != BLANK_ID:
            peaks.append(best_p)
        texts.append("".join(out_ch))
        mean_p.append(float(np.mean(peaks)) if peaks else 0.0)
        min_p.append(float(np.min(peaks)) if peaks else 0.0)
    return texts, mean_p, min_p


def split_int_dec(pred: str) -> tuple[str, str | None]:
    if "." in pred:
        parts = pred.split(".")
        return parts[0], parts[1] if len(parts) == 2 else None
    return pred, None


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


def exact_match(y_true: list[str], y_pred: list[str]) -> float:
    return sum(t == p for t, p in zip(y_true, y_pred)) / max(len(y_true), 1)


def cer(y_true: list[str], y_pred: list[str]) -> float:
    edits = sum(levenshtein(t, p) for t, p in zip(y_true, y_pred))
    chars = sum(len(t) for t in y_true)
    return edits / max(chars, 1)


def style_red_decimal_patch(patch_u8: np.ndarray, style_id: int) -> np.ndarray:
    """Applies realistic red-decimal water-meter styling to a cropped digit patch."""
    out = patch_u8.astype(np.float32)
    if style_id == 0:
        # Solid red wheel background
        out[:, :, 0] = np.clip(out[:, :, 0] * 1.15 + 80.0, 0, 255)
        out[:, :, 1] = np.clip(out[:, :, 1] * 0.50, 0, 255)
        out[:, :, 2] = np.clip(out[:, :, 2] * 0.50, 0, 255)
    elif style_id == 1:
        # White/light wheel with reddish digits & red border box
        out[:, :, 0] = np.clip(out[:, :, 0] * 1.25 + 32.0, 0, 255)
        out[:, :, 1] = np.clip(out[:, :, 1] * 0.72, 0, 255)
        out[:, :, 2] = np.clip(out[:, :, 2] * 0.72, 0, 255)
        cv2.rectangle(out, (1, 1), (out.shape[1] - 2, out.shape[0] - 2), (205, 38, 38), 2)
    else:
        # Red frame + darker red interior
        out[:, :, 0] = np.clip(out[:, :, 0] * 1.10 + 55.0, 0, 255)
        out[:, :, 1] = np.clip(out[:, :, 1] * 0.58, 0, 255)
        out[:, :, 2] = np.clip(out[:, :, 2] * 0.58, 0, 255)
        cv2.line(out, (0, 0), (0, out.shape[0] - 1), (220, 42, 42), 2)
    return out.astype(np.uint8)


def compose_multidec_strip(
    base_img5: np.ndarray,
    base_lbl5: str,
    pool_img5: np.ndarray,
    pool_lbl5: str,
    n_int: int,
    n_dec: int,
    rng: random.Random,
    *,
    with_dot_bar: bool = False,
) -> tuple[np.ndarray, str]:
    """Composes proportional 48x256 water-meter strips supporting 4..5 integer and 0..3 red decimal wheels."""
    assert n_int in (4, 5) and n_dec in (0, 1, 2, 3)
    cell_w = IMG_W / 5.0
    if n_int == 4:
        int_crop = base_img5[:, : int(round(4 * cell_w)), :]
        int_lbl = base_lbl5[:4]
    else:
        int_crop = base_img5
        int_lbl = base_lbl5

    if n_dec == 0:
        out = cv2.resize(int_crop, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)
        return out, int_lbl

    # Proportional width allocation so digit aspect ratio matches real mechanical wheels
    sep_w = 8 if with_dot_bar else 0
    usable_w = IMG_W - sep_w
    int_w = int(round(usable_w * (n_int / float(n_int + n_dec))))
    dec_w = usable_w - int_w

    left = cv2.resize(int_crop, (int_w, IMG_H), interpolation=cv2.INTER_LINEAR)
    start_d = rng.randint(0, 5 - n_dec)
    x0 = int(round(start_d * cell_w))
    x1 = int(round((start_d + n_dec) * cell_w))
    raw_dec = pool_img5[:, x0:x1, :]
    dec_lbl = pool_lbl5[start_d : start_d + n_dec]

    style_r = rng.random()
    style_id = 0 if style_r < 0.48 else (1 if style_r < 0.82 else 2)
    right = style_red_decimal_patch(cv2.resize(raw_dec, (dec_w, IMG_H), interpolation=cv2.INTER_LINEAR), style_id)

    if with_dot_bar:
        sep = np.full((IMG_H, sep_w, 3), 232, dtype=np.uint8)
        if rng.random() < 0.65:
            cv2.circle(sep, (sep_w // 2, int(IMG_H * 0.78)), 2, (28, 28, 28), -1)
        else:
            cv2.line(sep, (sep_w // 2, int(IMG_H * 0.68)), (sep_w // 2 - 1, int(IMG_H * 0.86)), (28, 28, 28), 2)
        out = np.concatenate([left, sep, right], axis=1)
    else:
        out = np.concatenate([left, right], axis=1)
    return out, f"{int_lbl}.{dec_lbl}"


def _run_inline_unit_checks() -> None:
    for oh, ow in [(1333, 1000), (1000, 1333), (720, 1280)]:
        img = np.zeros((oh, ow, 3), dtype=np.uint8)
        msk = np.zeros((oh, ow), dtype=np.uint8)
        msk[oh // 3 : oh // 2, ow // 4 : (3 * ow) // 4] = 255
        lb_m = letterbox_mask(msk, DET_OUT_SIZE)
        assert lb_m.shape == (DET_OUT_SIZE, DET_OUT_SIZE)
        restored = unletterbox_mask_fullres((lb_m > 127).astype(np.uint8), oh, ow, DET_OUT_SIZE)
        iou = float((restored & (msk > 127)).sum()) / float((restored | (msk > 127)).sum())
        assert iou > 0.94, f"160x160 roundtrip letterbox IoU too low: {iou}"

    rng = random.Random(SEED)
    dummy_s = np.full((IMG_H, IMG_W, 3), 120, dtype=np.uint8)
    for ni, nd in [(4, 0), (4, 1), (5, 1), (4, 2), (5, 2), (5, 3)]:
        im, lb = compose_multidec_strip(dummy_s, "01234", dummy_s, "56789", ni, nd, rng, with_dot_bar=(nd > 0 and ni == 5))
        assert im.shape == (IMG_H, IMG_W, 3), f"Bad strip shape for ({ni},{nd}): {im.shape}"
        if nd == 0:
            assert "." not in lb and len(lb) == ni
        else:
            ip, dp = lb.split(".")
            assert len(ip) == ni and len(dp) == nd

    dummy_l = np.full((8, 1, NUM_CLASSES), -10.0, dtype=np.float32)
    for t, cid in enumerate([0, 1, 1, 11, 2, 0, 2, 3]):
        dummy_l[t, 0, cid] = 5.0
    assert decode_ctc_12_np(dummy_l)[0] == ["0.112"]


def _ensure_onnx_packages() -> None:
    for pkg in ("onnx", "onnxruntime"):
        try:
            __import__(pkg)
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


def _find_datasets() -> tuple[Path, Path]:
    kaggle_in = Path("/kaggle/input")
    dryad_dd: Path | None = None
    toloka_root: Path | None = None
    for p in kaggle_in.rglob("Word-Wheel_Water_Meter_Dataset"):
        if p.is_dir() and (p / "detection").is_dir() and (p / "recognition").is_dir():
            dryad_dd = p
            break
    for p in kaggle_in.rglob("data.csv"):
        cand = p.parent
        if (cand / "images").is_dir() and (cand / "masks").is_dir():
            toloka_root = cand
            break
    if dryad_dd is None or toloka_root is None:
        raise FileNotFoundError(f"Could not locate datasets under {kaggle_in}: dryad={dryad_dd}, toloka={toloka_root}")
    return dryad_dd, toloka_root


def main() -> None:
    set_seed(SEED)
    _run_inline_unit_checks()
    _ensure_onnx_packages()

    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
    from torchvision.models import MobileNet_V2_Weights, ResNet18_Weights, mobilenet_v2, resnet18

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | PyTorch: {torch.__version__} | ONNX: {onnx.__version__} | ORT: {ort.__version__}", flush=True)

    mean_t = torch.tensor(IMAGENET_MEAN_TUPLE, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD_TUPLE, device=device).view(1, 3, 1, 1)
    use_amp = device.type == "cuda"

    work = Path("/kaggle/working")
    models_dir = work / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    dd, toloka_root = _find_datasets()
    print(f"Dryad: {dd}\nToloka: {toloka_root}", flush=True)

    # =========================================================================
    # 0. ZERO-LEAKAGE SPLITS (IDENTICAL SEED=42 TO v2.0 FOR APPLES-TO-APPLES)
    # =========================================================================
    toloka_raw = pd.read_csv(toloka_root / "data.csv")
    toloka_df = build_toloka_split(toloka_raw, seed=SEED)
    toloka_df[["photo_name", "value", "gt_int5", "gt_dec3", "gt_full", "role"]].to_csv(
        work / "toloka_split_v22.csv", index=False
    )

    det_dir = dd / "detection"
    det_tr_img, det_tr_msk = det_dir / "train" / "train_img", det_dir / "train" / "train_seg_label"
    det_te_img, det_te_msk = det_dir / "test" / "test_img", det_dir / "test" / "test_seg_label"
    all_det_files = sorted(p.name for p in det_tr_img.iterdir() if p.is_file())
    perm = np.random.default_rng(SEED).permutation(len(all_det_files))
    dryad_det_va_files = [all_det_files[i] for i in perm[:1000]]
    dryad_det_tr_files = [all_det_files[i] for i in perm[1000:9000]]
    dryad_det_te_files = sorted(p.name for p in det_te_img.iterdir() if p.is_file())

    rec_frames = []
    for n in (5, 6):
        for s in ("train", "test"):
            base = dd / "recognition" / f"recognition_{n}-digit" / s
            t = pd.read_csv(base / f"{n}-digit_{s}_rec_label_CSV.csv", header=None, dtype=str)
            t.columns = ["file", "label"] + [f"c{i}" for i in range(1, t.shape[1] - 1)]
            t["path"] = t["file"].map(lambda f, b=base, nn=n, ss=s: str(b / f"{nn}-digit_{ss}_img" / f))
            t["n"], t["split"] = n, s
            rec_frames.append(t)
    rec_all = pd.concat(rec_frames, ignore_index=True)
    rec_all = rec_all[(rec_all["label"].str.len() == rec_all["n"]) & rec_all["label"].str.fullmatch(r"\d+").fillna(False)].reset_index(drop=True)
    rec_all["role"] = rec_all["split"]
    for n in (5, 6):
        idx = rec_all[(rec_all["n"] == n) & (rec_all["split"] == "train")].index
        val_idx = pd.Series(idx).sample(frac=0.1, random_state=SEED).values
        rec_all.loc[val_idx, "role"] = "val"
    dryad_rec_tr = rec_all[rec_all["role"] == "train"].reset_index(drop=True)
    dryad_rec_va = rec_all[rec_all["role"] == "val"].reset_index(drop=True)
    dryad_rec_te = rec_all[rec_all["role"] == "test"].reset_index(drop=True)

    # =========================================================================
    # 1. STAGE 1: FAST XNNPACK-NATIVE MobileNetV2-LiteUNet (320 -> 160x160)
    # =========================================================================
    class LiteUpBlock(nn.Module):
        def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
            super().__init__()
            self.proj = nn.Sequential(
                nn.Conv2d(in_ch + skip_ch, out_ch, 1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )
            self.dw = nn.Sequential(
                nn.Conv2d(out_ch, out_ch, 3, padding=1, groups=out_ch, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            return self.dw(self.proj(torch.cat([x, skip], dim=1)))

    class MobileNetV2LiteUNet(nn.Module):
        def __init__(self):
            super().__init__()
            feats = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT).features
            self.enc1 = feats[:2]    # 16 ch, 160x160
            self.enc2 = feats[2:4]   # 24 ch, 80x80
            self.enc3 = feats[4:7]   # 32 ch, 40x40
            self.enc4 = feats[7:14]  # 96 ch, 20x20
            self.enc5 = feats[14:19] # 1280 ch, 10x10
            self.up4 = LiteUpBlock(1280, 96, 128)
            self.up3 = LiteUpBlock(128, 32, 96)
            self.up2 = LiteUpBlock(96, 24, 64)
            self.up1 = LiteUpBlock(64, 16, 32)
            self.head = nn.Sequential(
                nn.Conv2d(32, 16, 3, padding=1, bias=False),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 1, 1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            s1 = self.enc1(x)
            s2 = self.enc2(s1)
            s3 = self.enc3(s2)
            s4 = self.enc4(s3)
            s5 = self.enc5(s4)
            d = self.up1(self.up2(self.up3(self.up4(s5, s4), s3), s2), s1)
            return self.head(d)  # [B, 1, 160, 160]

    def load_dryad_det(files: list[str], img_dir: Path, msk_dir: Path, tag: str):
        n = len(files)
        X = np.empty((n, DET_SIZE, DET_SIZE, 3), dtype=np.uint8)
        M = np.empty((n, DET_OUT_SIZE, DET_OUT_SIZE), dtype=np.uint8)

        def _one(args):
            i, fn = args
            with Image.open(img_dir / fn) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
            with Image.open(msk_dir / fn) as mk:
                m_arr = (np.asarray(mk.convert("L")) > 127).astype(np.uint8)
            lb_i, _, _, _, _ = letterbox_rgb(arr, DET_SIZE)
            lb_m = letterbox_mask(m_arr, DET_OUT_SIZE)
            return i, lb_i, lb_m

        with ThreadPoolExecutor(max_workers=12) as ex:
            for done, (i, lb_i, lb_m) in enumerate(ex.map(_one, enumerate(files)), 1):
                X[i], M[i] = lb_i, lb_m
                if done % 2500 == 0 or done == n:
                    print(f"[{tag}] {done}/{n}", flush=True)
        return X, M

    def load_toloka_det_and_strips(sub_df, tag: str):
        rows_meta = sub_df.to_dict("records")
        n = len(rows_meta)
        X = np.empty((n, DET_SIZE, DET_SIZE, 3), dtype=np.uint8)
        M = np.empty((n, DET_OUT_SIZE, DET_OUT_SIZE), dtype=np.uint8)
        extra = [{} for _ in range(n)]

        def _one(args):
            i, rec = args
            fn = rec["photo_name"]
            with Image.open(toloka_root / "images" / fn) as raw_im:
                orig = np.asarray(ImageOps.exif_transpose(raw_im).convert("RGB"), dtype=np.uint8)
            with Image.open(toloka_root / "masks" / fn) as raw_mk:
                gt = (np.asarray(ImageOps.exif_transpose(raw_mk).convert("L")) > 127).astype(np.uint8)
            lb_i, _, _, _, _ = letterbox_rgb(orig, DET_SIZE)
            lb_m = letterbox_mask(gt, DET_OUT_SIZE)
            strip, _ = warp_meter_strip(orig, gt, IMG_W, IMG_H, 1.08, 1.18)
            return i, lb_i, lb_m, orig.shape[0], orig.shape[1], strip, gt

        with ThreadPoolExecutor(max_workers=12) as ex:
            for i, lb_i, lb_m, oh, ow, strip, gt in ex.map(_one, enumerate(rows_meta)):
                X[i], M[i] = lb_i, lb_m
                rec = rows_meta[i]
                extra[i] = {
                    "photo_name": rec["photo_name"],
                    "orig_h": oh,
                    "orig_w": ow,
                    "gt_mask": gt if rec["role"] == "test" else None,
                    "strip": strip,
                    "gt_int5": rec["gt_int5"],
                    "gt_dec3": rec["gt_dec3"],
                    "gt_full": rec["gt_full"],
                    "has_dec": rec["gt_dec3"] != "000",
                    "role": rec["role"],
                }
        print(f"[{tag}] loaded {n} Toloka pairs", flush=True)
        return X, M, extra

    X_det_dry_tr, M_det_dry_tr = load_dryad_det(dryad_det_tr_files, det_tr_img, det_tr_msk, "dryad_det_tr")
    X_det_dry_va, M_det_dry_va = load_dryad_det(dryad_det_va_files, det_tr_img, det_tr_msk, "dryad_det_va")

    tol_tr_df = toloka_df[toloka_df["role"] == "train"].reset_index(drop=True)
    tol_va_df = toloka_df[toloka_df["role"] == "val"].reset_index(drop=True)
    tol_te_df = toloka_df[toloka_df["role"] == "test"].reset_index(drop=True)
    X_det_tol_tr, M_det_tol_tr, meta_tol_tr = load_toloka_det_and_strips(tol_tr_df, "toloka_tr")
    X_det_tol_va, M_det_tol_va, meta_tol_va = load_toloka_det_and_strips(tol_va_df, "toloka_va")
    X_det_tol_te, M_det_tol_te, meta_tol_te = load_toloka_det_and_strips(tol_te_df, "toloka_te")

    X_det_mix = np.concatenate([X_det_dry_tr, X_det_tol_tr], axis=0)
    M_det_mix = np.concatenate([M_det_dry_tr, M_det_tol_tr], axis=0)
    det_weights = np.concatenate(
        [np.ones(len(X_det_dry_tr), dtype=np.float64), np.full(len(X_det_tol_tr), 4.5, dtype=np.float64)]
    )

    class DetDataset(Dataset):
        def __init__(self, imgs: np.ndarray, masks: np.ndarray):
            self.imgs, self.masks = imgs, masks

        def __len__(self) -> int:
            return len(self.imgs)

        def __getitem__(self, i: int):
            return self.imgs[i], self.masks[i]

    det_sampler = WeightedRandomSampler(
        weights=torch.as_tensor(det_weights, dtype=torch.double),
        num_samples=11000,
        replacement=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    det_train_loader = DataLoader(DetDataset(X_det_mix, M_det_mix), batch_size=32, sampler=det_sampler)
    det_dry_va_loader = DataLoader(DetDataset(X_det_dry_va, M_det_dry_va), batch_size=64, shuffle=False)
    det_tol_va_loader = DataLoader(DetDataset(X_det_tol_va, M_det_tol_va), batch_size=64, shuffle=False)

    def aug_det_batch(x: torch.Tensor, m160: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, _, H, W = x.shape
        flip = torch.rand(B, 1, 1, 1, device=x.device) < 0.5
        xf = torch.where(flip, x.flip(-1), x)
        mf = torch.where(flip, m160.flip(-1), m160)

        angle = torch.rand(B, device=x.device) * (2.0 * np.pi)
        scale = 0.60 + torch.rand(B, device=x.device) * 0.72
        tx = (torch.rand(B, device=x.device) - 0.5) * 0.26
        ty = (torch.rand(B, device=x.device) - 0.5) * 0.26
        ca, sa = torch.cos(angle) / scale, torch.sin(angle) / scale
        theta = torch.stack([ca, -sa * (H / W), tx, sa * (W / H), ca, ty], dim=1).view(B, 2, 3)
        xa = F.grid_sample(xf, F.affine_grid(theta, xf.size(), align_corners=False), mode="bilinear", padding_mode="border", align_corners=False)
        ma = F.grid_sample(mf, F.affine_grid(theta, mf.size(), align_corners=False), mode="nearest", padding_mode="zeros", align_corners=False)
        keep = ma.sum(dim=(1, 2, 3), keepdim=True) >= 6.0
        x_out = torch.where(keep, xa, xf)
        m_out = torch.where(keep, ma, mf)

        # 10% hard-negative distractors (flat bars/noise painted over foreground -> zero mask)
        neg_mask = torch.rand(B, device=x.device) < 0.10
        if neg_mask.any():
            m_up = F.interpolate(m_out, size=(H, W), mode="nearest")
            for idx in torch.where(neg_mask)[0].tolist():
                c_bg = torch.rand(3, 1, 1, device=x.device) * 0.8 + 0.1
                bar_val = torch.rand(3, 1, 1, device=x.device)
                # Paint out real meter region and draw a random UI-bar distractor rectangle
                x_out[idx] = torch.where(m_up[idx] > 0.5, c_bg.expand(3, H, W), x_out[idx])
                y0 = random.randint(20, H - 70)
                x0 = random.randint(20, W - 160)
                bh = random.randint(24, 52)
                bw = random.randint(100, min(220, W - x0 - 1))
                x_out[idx, :, y0 : y0 + bh, x0 : x0 + bw] = bar_val
                m_out[idx].zero_()

        alpha = 0.65 + torch.rand(B, 1, 1, 1, device=x.device) * 0.70
        beta = (torch.rand(B, 1, 1, 1, device=x.device) - 0.5) * 0.26
        gain = 0.88 + torch.rand(B, 3, 1, 1, device=x.device) * 0.24
        noise = torch.randn_like(x_out) * 0.015
        return (x_out * alpha * gain + beta + noise).clamp(0.0, 1.0), m_out

    def bce_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        logits = logits.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets)
        probs = torch.sigmoid(logits)
        inter = (probs * targets).sum(dim=(1, 2, 3))
        denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
        has_fg = (targets.sum(dim=(1, 2, 3)) > 0).float()
        dice = (2.0 * inter + eps) / (denom + eps)
        dice_loss = ((1.0 - dice) * has_fg).sum() / has_fg.sum().clamp_min(1.0)
        return 0.5 * bce + 0.5 * dice_loss

    @torch.no_grad()
    def eval_det_loader(model: nn.Module, loader: DataLoader, thr: float = 0.5):
        model.eval()
        iou_s = dice_s = r50_s = r75_s = 0.0
        total = 0
        for xb_u8, mb_u8 in loader:
            x = (xb_u8.to(device).permute(0, 3, 1, 2).float() / 255.0 - mean_t) / std_t
            y = mb_u8.to(device).float()
            with torch.amp.autocast("cuda", enabled=use_amp):
                probs = torch.sigmoid(model(x).float()).squeeze(1)
            pred = (probs >= thr).float()
            inter = (pred * y).sum(dim=(1, 2))
            union = pred.sum(dim=(1, 2)) + y.sum(dim=(1, 2)) - inter
            iou = (inter + 1e-6) / (union + 1e-6)
            dice = (2.0 * inter + 1e-6) / (pred.sum(dim=(1, 2)) + y.sum(dim=(1, 2)) + 1e-6)
            iou_s += float(iou.sum().item())
            dice_s += float(dice.sum().item())
            r50_s += float((iou >= 0.5).sum().item())
            r75_s += float((iou >= 0.75).sum().item())
            total += x.size(0)
        return iou_s / total, dice_s / total, r50_s / total, r75_s / total

    det_model = MobileNetV2LiteUNet().to(device)
    with torch.no_grad():
        _d_out = det_model(torch.zeros(2, 3, DET_SIZE, DET_SIZE, device=device))
    assert _d_out.shape == (2, 1, DET_OUT_SIZE, DET_OUT_SIZE), f"Bad det shape: {_d_out.shape}"
    det_params = sum(p.numel() for p in det_model.parameters())
    print(f"MobileNetV2LiteUNet: {det_params:,} params | output={tuple(_d_out.shape)}", flush=True)

    EPOCHS_DET = 18
    opt_d = torch.optim.AdamW(det_model.parameters(), lr=5e-4, weight_decay=1e-4)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=EPOCHS_DET, eta_min=1e-5)
    scaler_d = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_det = models_dir / "best_mbv2_det_v22.pt"
    best_det_score, best_det_ep = -1.0, 0
    for ep in range(1, EPOCHS_DET + 1):
        det_model.train()
        t_ep = time.time()
        loss_sum, cnt = 0.0, 0
        for xb_u8, mb_u8 in det_train_loader:
            x = xb_u8.to(device).permute(0, 3, 1, 2).float() / 255.0
            m = mb_u8.to(device).unsqueeze(1).float()
            x, m = aug_det_batch(x, m)
            x = (x - mean_t) / std_t
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = det_model(x)
            loss = bce_dice_loss(logits, m)
            scaler_d.scale(loss).backward()
            scaler_d.unscale_(opt_d)
            torch.nn.utils.clip_grad_norm_(det_model.parameters(), 5.0)
            scaler_d.step(opt_d)
            scaler_d.update()
            bs = x.size(0)
            loss_sum += float(loss.item()) * bs
            cnt += bs
        sched_d.step()
        d_iou, _, d_r50, _ = eval_det_loader(det_model, det_dry_va_loader)
        t_iou, _, t_r50, _ = eval_det_loader(det_model, det_tol_va_loader)
        score = 0.45 * d_iou + 0.55 * t_iou
        mark = ""
        if score > best_det_score:
            best_det_score, best_det_ep = score, ep
            torch.save(det_model.state_dict(), ckpt_det)
            mark = " *best*"
        print(
            f"[DetV22 Ep {ep:02d}/{EPOCHS_DET}] loss={loss_sum/cnt:.4f} | "
            f"Dryad mIoU={d_iou:.4f} (R50={d_r50*100:.1f}%) | "
            f"Toloka mIoU={t_iou:.4f} (R50={t_r50*100:.1f}%) ({time.time()-t_ep:.1f}s){mark}",
            flush=True,
        )

    del X_det_dry_tr, M_det_dry_tr, X_det_mix, M_det_mix
    det_model.load_state_dict(torch.load(ckpt_det, map_location=device, weights_only=True))
    det_model.eval()

    def _eval_dryad_det_test():
        iou_s = dice_s = r50_s = r75_s = 0.0
        done_s = 0
        BS = 64

        def _load_te(fn: str):
            with Image.open(det_te_img / fn) as im:
                lb_i, _, _, _, _ = letterbox_rgb(np.asarray(im.convert("RGB"), dtype=np.uint8), DET_SIZE)
            with Image.open(det_te_msk / fn) as mk:
                lb_m = letterbox_mask((np.asarray(mk.convert("L")) > 127).astype(np.uint8), DET_OUT_SIZE)
            return lb_i, lb_m

        with ThreadPoolExecutor(max_workers=12) as ex, torch.no_grad():
            for st in range(0, len(dryad_det_te_files), BS):
                pairs = list(ex.map(_load_te, dryad_det_te_files[st : st + BS]))
                xb = np.stack([p[0] for p in pairs])
                mb = np.stack([p[1] for p in pairs])
                x = (torch.from_numpy(xb).to(device).permute(0, 3, 1, 2).float() / 255.0 - mean_t) / std_t
                y = torch.from_numpy(mb).to(device).float()
                with torch.amp.autocast("cuda", enabled=use_amp):
                    probs = torch.sigmoid(det_model(x).float()).squeeze(1)
                pred = (probs >= 0.5).float()
                inter = (pred * y).sum(dim=(1, 2))
                union = pred.sum(dim=(1, 2)) + y.sum(dim=(1, 2)) - inter
                iou = (inter + 1e-6) / (union + 1e-6)
                dice = (2.0 * inter + 1e-6) / (pred.sum(dim=(1, 2)) + y.sum(dim=(1, 2)) + 1e-6)
                iou_s += float(iou.sum().item())
                dice_s += float(dice.sum().item())
                r50_s += float((iou >= 0.5).sum().item())
                r75_s += float((iou >= 0.75).sum().item())
                done_s += len(pairs)
        return {
            "n": done_s,
            "mIoU": round(iou_s / done_s, 4),
            "Dice": round(dice_s / done_s, 4),
            "recall_0_5": round(r50_s / done_s, 4),
            "recall_0_75": round(r75_s / done_s, 4),
        }

    dryad_det_test_metrics = _eval_dryad_det_test()
    print("Dryad det_test v2.2:", dryad_det_test_metrics, flush=True)

    tol_te_ious, tol_te_dices = [], []
    with torch.no_grad():
        for i in range(0, len(X_det_tol_te), 32):
            xb = X_det_tol_te[i : i + 32]
            x = (torch.from_numpy(xb).to(device).permute(0, 3, 1, 2).float() / 255.0 - mean_t) / std_t
            with torch.amp.autocast("cuda", enabled=use_amp):
                probs = torch.sigmoid(det_model(x).float()).squeeze(1).cpu().numpy()
            for j, prob_map in enumerate(probs):
                m_info = meta_tol_te[i + j]
                oh, ow = m_info["orig_h"], m_info["orig_w"]
                gt_full = m_info["gt_mask"]
                pm_full = unletterbox_mask_fullres((prob_map >= 0.5).astype(np.uint8), oh, ow, DET_OUT_SIZE)
                inter = float(np.logical_and(pm_full > 0, gt_full > 0).sum())
                union = float(np.logical_or(pm_full > 0, gt_full > 0).sum())
                tol_te_ious.append((inter + 1e-6) / (union + 1e-6))
                tol_te_dices.append((2.0 * inter + 1e-6) / (float((pm_full > 0).sum()) + float((gt_full > 0).sum()) + 1e-6))
                m_info["gt_mask"] = None

    toloka_det_test_metrics = {
        "n": len(tol_te_ious),
        "mIoU": round(float(np.mean(tol_te_ious)), 4),
        "Dice": round(float(np.mean(tol_te_dices)), 4),
        "recall_0_5": round(float(np.mean(np.array(tol_te_ious) >= 0.5)), 4),
        "recall_0_75": round(float(np.mean(np.array(tol_te_ious) >= 0.75)), 4),
    }
    print("Toloka det_test v2.2 (full-res):", toloka_det_test_metrics, flush=True)
    del X_det_dry_va, M_det_dry_va, X_det_tol_va, M_det_tol_va, X_det_tol_te, M_det_tol_te

    # =========================================================================
    # 2. STAGE 2: MULTI-DECIMAL DualOrientCRNN-12 (0/1/2/3 RED + 4/5/6 INT)
    # =========================================================================
    def _load_strip_256(path: str) -> np.ndarray:
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB").resize((IMG_W, IMG_H), Image.BILINEAR), dtype=np.uint8)

    def build_dryad_strips(df_sub, tag: str) -> np.ndarray:
        paths = df_sub["path"].tolist()
        out = np.empty((len(paths), IMG_H, IMG_W, 3), dtype=np.uint8)
        with ThreadPoolExecutor(max_workers=12) as ex:
            for i, arr in enumerate(ex.map(_load_strip_256, paths)):
                out[i] = arr
                if (i + 1) % 3500 == 0 or (i + 1) == len(paths):
                    print(f"[{tag}] {i+1}/{len(paths)}", flush=True)
        return out

    X_dry_tr_s = build_dryad_strips(dryad_rec_tr, "dry_rec_tr")
    X_dry_va_s = build_dryad_strips(dryad_rec_va, "dry_rec_va")
    X_dry_te_s = build_dryad_strips(dryad_rec_te, "dry_rec_te")
    y_dry_tr_s = dryad_rec_tr["label"].tolist()
    y_dry_va_s = dryad_rec_va["label"].tolist()
    y_dry_te_s = dryad_rec_te["label"].tolist()

    dry_5d_tr_idx = np.where(dryad_rec_tr["n"].to_numpy() == 5)[0]
    dry_5d_te_idx = np.where(dryad_rec_te["n"].to_numpy() == 5)[0]
    dry5_only_imgs = X_dry_tr_s[dry_5d_tr_idx]
    dry5_only_lbls = [y_dry_tr_s[k] for k in dry_5d_tr_idx]

    tol_rec_tr_items = [m for m in meta_tol_tr if m["strip"] is not None and m["has_dec"]]
    X_tol_tr_s = np.stack([m["strip"] for m in tol_rec_tr_items])
    y_tol_tr_s = [m["gt_full"] for m in tol_rec_tr_items]

    X_rec_mix = np.concatenate([X_dry_tr_s, X_tol_tr_s], axis=0)
    y_rec_mix = y_dry_tr_s + y_tol_tr_s
    is_dry5_flag = np.concatenate([(dryad_rec_tr["n"].to_numpy() == 5), np.zeros(len(X_tol_tr_s), dtype=bool)])
    w_dry = np.where(dryad_rec_tr["n"].to_numpy() == 6, 2.5, 1.0)
    w_tol = np.full(len(X_tol_tr_s), 8.0)
    rec_weights = np.concatenate([w_dry, w_tol])

    class MultiDecStripDataset(Dataset):
        def __init__(self, arr_u8, labels, is_dry5=None, pool_imgs=None, pool_lbls=None, synth_prob=0.0):
            self.arr = arr_u8
            self.labels = labels
            self.is_dry5 = is_dry5
            self.pool_imgs = pool_imgs
            self.pool_lbls = pool_lbls
            self.synth_prob = synth_prob

        def __len__(self) -> int:
            return len(self.labels)

        def __getitem__(self, i: int):
            img = self.arr[i]
            lbl = self.labels[i]
            if (
                self.synth_prob > 0.0
                and self.is_dry5 is not None
                and self.is_dry5[i]
                and self.pool_imgs is not None
                and random.random() < self.synth_prob
            ):
                rng = random.Random(random.getrandbits(32))
                j = rng.randrange(len(self.pool_imgs))
                roll = rng.random()
                if roll < 0.08:
                    # Clean 4-digit integer meter (XXXX)
                    n_int, n_dec, dot_bar = 4, 0, False
                elif roll < 0.43:
                    # 1 red decimal wheel (XXXX.Y or XXXXX.Y)
                    n_int = 4 if rng.random() < 0.4 else 5
                    n_dec = 1
                    dot_bar = rng.random() < 0.35
                elif roll < 0.78:
                    # 2 red decimal wheels (XXXX.YY or XXXXX.YY)
                    n_int = 4 if rng.random() < 0.35 else 5
                    n_dec = 2
                    dot_bar = rng.random() < 0.35
                else:
                    # 3 red decimal wheels (XXXXX.YYY)
                    n_int, n_dec = 5, 3
                    dot_bar = rng.random() < 0.25
                img, lbl = compose_multidec_strip(
                    img, lbl, self.pool_imgs[j], self.pool_lbls[j], n_int, n_dec, rng, with_dot_bar=dot_bar
                )
            return img, lbl

    def collate_strips(batch):
        xs, labels = zip(*batch)
        x_t = torch.from_numpy(np.stack(xs))
        tgt_lens = torch.tensor([len(s) for s in labels], dtype=torch.long)
        targets = torch.tensor([CHAR_TO_ID[ch] for s in labels for ch in s], dtype=torch.long)
        return x_t, targets, tgt_lens, list(labels)

    rec_sampler = WeightedRandomSampler(
        weights=torch.as_tensor(rec_weights, dtype=torch.double),
        num_samples=20000,
        replacement=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    rec_train_loader = DataLoader(
        MultiDecStripDataset(X_rec_mix, y_rec_mix, is_dry5_flag, dry5_only_imgs, dry5_only_lbls, synth_prob=0.32),
        batch_size=64,
        sampler=rec_sampler,
        collate_fn=collate_strips,
    )

    def aug_rec_batch(x: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape
        alpha = 1.0 + (torch.rand(B, 1, 1, 1, device=x.device) - 0.5) * 0.45
        beta = (torch.rand(B, 1, 1, 1, device=x.device) - 0.5) * 0.18
        gain = 0.90 + torch.rand(B, 3, 1, 1, device=x.device) * 0.20
        x = (x * alpha * gain + beta).clamp(0.0, 1.0)
        # Mild live-camera softness & blur (p=0.20)
        blur_sel = torch.rand(B, device=x.device) < 0.20
        if blur_sel.any():
            xb = F.avg_pool2d(x[blur_sel], kernel_size=3, stride=1, padding=1)
            x = x.clone()
            x[blur_sel] = xb
        soft_sel = torch.rand(B, device=x.device) < 0.18
        if soft_sel.any():
            xs = F.interpolate(x[soft_sel], size=(H // 2, W // 2), mode="bilinear", align_corners=False)
            xs = F.interpolate(xs, size=(H, W), mode="bilinear", align_corners=False)
            x[soft_sel] = xs
        angle = (torch.rand(B, device=x.device) - 0.5) * (7.0 * np.pi / 180.0)
        scale = 1.0 + (torch.rand(B, device=x.device) - 0.5) * 0.10
        tx = (torch.rand(B, device=x.device) - 0.5) * 0.06
        ty = (torch.rand(B, device=x.device) - 0.5) * 0.06
        ca, sa = torch.cos(angle) / scale, torch.sin(angle) / scale
        theta = torch.stack([ca, -sa * (H / W), tx, sa * (W / H), ca, ty], dim=1).view(B, 2, 3)
        return F.grid_sample(x, F.affine_grid(theta, x.size(), align_corners=False), mode="bilinear", padding_mode="border", align_corners=False)

    class DualOrientCRNN(nn.Module):
        def __init__(self, num_classes: int = NUM_CLASSES):
            super().__init__()
            bb = resnet18(weights=ResNet18_Weights.DEFAULT)
            for layer in (bb.layer2, bb.layer3):
                layer[0].conv1.stride = (2, 1)
                layer[0].downsample[0].stride = (2, 1)
            self.cnn = nn.Sequential(bb.conv1, bb.bn1, bb.relu, bb.maxpool, bb.layer1, bb.layer2, bb.layer3)
            self.collapse_h = nn.Sequential(
                nn.Conv2d(256, 256, kernel_size=(3, 1)),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
            )
            self.fc_aux = nn.Linear(256, num_classes)
            self.rnn = nn.LSTM(256, 128, num_layers=2, bidirectional=True, dropout=0.2)
            self.fc_main = nn.Linear(256, num_classes)
            self.orient_head = nn.Linear(256, 1)

        def forward(self, x: torch.Tensor):
            f = self.collapse_h(self.cnn(x)).squeeze(2)
            orient_logit = self.orient_head(f.mean(dim=2)).squeeze(1)
            seq = f.permute(2, 0, 1).contiguous()
            aux_logits = self.fc_aux(seq)
            rnn_out, _ = self.rnn(seq)
            main_logits = self.fc_main(rnn_out)
            return main_logits, aux_logits, orient_logit

    @torch.no_grad()
    def predict_strips(model: nn.Module, strips_u8: np.ndarray, batch_size: int = 64):
        model.eval()
        preds, min_confs, orient_probs, rots = [], [], [], []
        for st in range(0, len(strips_u8), batch_size):
            xb = torch.from_numpy(strips_u8[st : st + batch_size]).to(device)
            x0 = xb.permute(0, 3, 1, 2).float() / 255.0
            x1 = torch.flip(x0, dims=[-2, -1])
            x_both = (torch.cat([x0, x1], dim=0) - mean_t) / std_t
            with torch.amp.autocast("cuda", enabled=use_amp):
                ml, _, ol = model(x_both)
            m0, m1 = ml.float().chunk(2, dim=1)
            o0, o1 = ol.float().chunk(2, dim=0)
            flips = (o1 > o0).cpu().numpy()
            ops = torch.sigmoid((o1 - o0).abs()).cpu().numpy()
            t0, _, mi0 = decode_ctc_12_np(m0.cpu().numpy())
            t1, _, mi1 = decode_ctc_12_np(m1.cpu().numpy())
            for fl, p0, p1, c0, c1, op in zip(flips, t0, t1, mi0, mi1, ops):
                preds.append(p1 if fl else p0)
                min_confs.append(float(c1 if fl else c0))
                orient_probs.append(float(op))
                rots.append(bool(fl))
        return preds, min_confs, orient_probs, rots

    def score_toloka_meta(model: nn.Module, metas):
        valid_idx = [i for i, m in enumerate(metas) if m["strip"] is not None]
        strips = np.stack([metas[i]["strip"] for i in valid_idx])
        preds_v, _, _, _ = predict_strips(model, strips)
        pred_map = {idx: p for idx, p in zip(valid_idx, preds_v)}
        int5_hits = full_hits = dec_n = 0
        for i, m in enumerate(metas):
            p = pred_map.get(i, "")
            pi, _ = split_int_dec(p)
            if pi == m["gt_int5"]:
                int5_hits += 1
            if m["has_dec"]:
                dec_n += 1
                if p == m["gt_full"]:
                    full_hits += 1
        return {
            "n": len(metas),
            "int5_EM": round(int5_hits / len(metas), 4),
            "full8_EM": round(full_hits / max(dec_n, 1), 4),
        }

    # Build deterministic held-out multi-decimal eval set (strictly from dryad_rec_te!)
    eval_rng = random.Random(SEED + 22)
    te5_imgs = X_dry_te_s[dry_5d_te_idx]
    te5_lbls = [y_dry_te_s[k] for k in dry_5d_te_idx]
    mdec_sets: dict[str, tuple[list[np.ndarray], list[str]]] = {}
    for key, ni, nd, dbar_p in [
        ("4d_int", 4, 0, 0.0),
        ("1_dec", 5, 1, 0.35),
        ("2_dec", 5, 2, 0.35),
        ("3_dec", 5, 3, 0.25),
    ]:
        imgs_k, lbls_k = [], []
        for k in range(150):
            i1 = k % len(te5_imgs)
            i2 = eval_rng.randrange(len(te5_imgs))
            n_int_k = (4 if k % 2 == 0 else 5) if nd in (1, 2) else ni
            im_k, lb_k = compose_multidec_strip(
                te5_imgs[i1], te5_lbls[i1], te5_imgs[i2], te5_lbls[i2],
                n_int_k, nd, eval_rng, with_dot_bar=(eval_rng.random() < dbar_p),
            )
            imgs_k.append(im_k)
            lbls_k.append(lb_k)
        mdec_sets[key] = (imgs_k, lbls_k)

    crnn = DualOrientCRNN(NUM_CLASSES).to(device)
    EPOCHS_REC = 30
    ctc_crit = nn.CTCLoss(blank=BLANK_ID, reduction="none", zero_infinity=False)
    opt_r = torch.optim.AdamW(crnn.parameters(), lr=1e-3, weight_decay=1e-4)
    sched_r = torch.optim.lr_scheduler.CosineAnnealingLR(opt_r, T_max=EPOCHS_REC, eta_min=1e-5)
    scaler_r = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_rec = models_dir / "best_crnn_v22_multidec.pt"
    best_rec_score, best_rec_ep = -1.0, 0

    for ep in range(1, EPOCHS_REC + 1):
        crnn.train()
        t_ep = time.time()
        loss_sum, sample_cnt = 0.0, 0
        aux_w = 0.5 if ep <= 4 else 0.2
        for xb_u8, targets, tgt_lens, _ in rec_train_loader:
            x0 = aug_rec_batch(xb_u8.to(device).permute(0, 3, 1, 2).float() / 255.0)
            x1 = torch.flip(x0, dims=[-2, -1])
            x_both = (torch.cat([x0, x1], dim=0) - mean_t) / std_t
            targets, tgt_lens = targets.to(device), tgt_lens.to(device)

            opt_r.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                main_logits, aux_logits, orient_logits = crnn(x_both)
            B, T = x0.size(0), main_logits.size(0)
            in_lens = torch.full((B,), T, dtype=torch.long, device=device)
            m0, m1 = main_logits.float().log_softmax(dim=2).chunk(2, dim=1)
            a0, a1 = aux_logits.float().log_softmax(dim=2).chunk(2, dim=1)
            l_m0, l_m1 = ctc_crit(m0, targets, in_lens, tgt_lens), ctc_crit(m1, targets, in_lens, tgt_lens)
            l_a0, l_a1 = ctc_crit(a0, targets, in_lens, tgt_lens), ctc_crit(a1, targets, in_lens, tgt_lens)
            valid = torch.isfinite(l_m0) & torch.isfinite(l_m1) & torch.isfinite(l_a0) & torch.isfinite(l_a1)
            if not valid.any():
                continue
            l_m0, l_m1, l_a0, l_a1 = l_m0[valid], l_m1[valid], l_a0[valid], l_a1[valid]
            o0, o1 = orient_logits.float().chunk(2, dim=0)
            o0, o1 = o0[valid], o1[valid]
            with torch.no_grad():
                diff = (l_a0 - l_a1) if ep <= 4 else ((l_a0 + l_m0) - (l_a1 + l_m1))
                pick_180 = diff > 0
                conf_mask = diff.abs() > 1.0
            loss_main = torch.where(pick_180, l_m1, l_m0).mean()
            loss_aux = torch.where(pick_180, l_a1, l_a0).mean()
            if conf_mask.any():
                y_up = torch.cat([(~pick_180[conf_mask]).float(), pick_180[conf_mask].float()])
                loss_orient = F.binary_cross_entropy_with_logits(torch.cat([o0[conf_mask], o1[conf_mask]]), y_up)
            else:
                loss_orient = torch.tensor(0.0, device=device)
            loss = loss_main + aux_w * loss_aux + 0.5 * loss_orient
            scaler_r.scale(loss).backward()
            scaler_r.unscale_(opt_r)
            torch.nn.utils.clip_grad_norm_(crnn.parameters(), 5.0)
            scaler_r.step(opt_r)
            scaler_r.update()
            nv = int(valid.sum().item())
            loss_sum += float(loss.item()) * nv
            sample_cnt += nv
        sched_r.step()

        dry_preds, _, _, _ = predict_strips(crnn, X_dry_va_s)
        dry_va_em = exact_match(y_dry_va_s, dry_preds)
        tol_va_res = score_toloka_meta(crnn, meta_tol_va)
        comb_score = 0.48 * dry_va_em + 0.47 * tol_va_res["int5_EM"] + 0.05 * tol_va_res["full8_EM"]
        mark = ""
        if comb_score > best_rec_score:
            best_rec_score, best_rec_ep = comb_score, ep
            torch.save(crnn.state_dict(), ckpt_rec)
            mark = " *best*"
        print(
            f"[RecV22 Ep {ep:02d}/{EPOCHS_REC}] loss={loss_sum/max(sample_cnt,1):.3f} | "
            f"Dryad Val EM={dry_va_em*100:.2f}% | "
            f"Toloka Val int5={tol_va_res['int5_EM']*100:.2f}% full8={tol_va_res['full8_EM']*100:.2f}% "
            f"({time.time()-t_ep:.1f}s){mark}",
            flush=True,
        )

    # =========================================================================
    # 3. EXPORT FP32 ONNX + PARITY CHECK + STATIC QDQ INT8 QUANTIZATION
    # =========================================================================
    det_onnx_fp32 = models_dir / "det_mbv2_v22_320.onnx"
    rec_onnx_fp32 = models_dir / "rec_crnn_v22_48x256.onnx"
    det_onnx_int8 = models_dir / "det_mbv2_v22_320_int8.onnx"
    rec_onnx_int8 = models_dir / "rec_crnn_v22_48x256_int8.onnx"

    det_cpu = MobileNetV2LiteUNet().cpu().eval()
    det_cpu.load_state_dict(torch.load(ckpt_det, map_location="cpu", weights_only=True))
    dummy_det = torch.randn(1, 3, DET_SIZE, DET_SIZE)
    torch.onnx.export(
        det_cpu, dummy_det, str(det_onnx_fp32),
        input_names=["image"], output_names=["mask_logits"],
        dynamic_axes={"image": {0: "batch"}, "mask_logits": {0: "batch"}},
        opset_version=17, dynamo=False,
    )

    class CRNNOnnxWrapper(nn.Module):
        def __init__(self, base: DualOrientCRNN):
            super().__init__()
            self.base = base

        def forward(self, strip: torch.Tensor):
            ml, _, ol = self.base(strip)
            return ml, ol

    rec_cpu = DualOrientCRNN(NUM_CLASSES).cpu().eval()
    rec_cpu.load_state_dict(torch.load(ckpt_rec, map_location="cpu", weights_only=True))
    dummy_rec = torch.randn(2, 3, IMG_H, IMG_W)
    torch.onnx.export(
        CRNNOnnxWrapper(rec_cpu), dummy_rec, str(rec_onnx_fp32),
        input_names=["strip"], output_names=["main_logits", "orient_logit"],
        dynamic_axes={"strip": {0: "batch"}, "main_logits": {1: "batch"}, "orient_logit": {0: "batch"}},
        opset_version=17, dynamo=False,
    )

    det_cpu.eval()
    rec_cpu.eval()
    det_sess_fp32 = ort.InferenceSession(str(det_onnx_fp32), providers=["CPUExecutionProvider"])
    rec_sess_fp32 = ort.InferenceSession(str(rec_onnx_fp32), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        det_diff = float(np.max(np.abs(det_cpu(dummy_det).numpy() - det_sess_fp32.run(None, {"image": dummy_det.numpy()})[0])))
        pt_ml, _, pt_ol = rec_cpu(dummy_rec)
        ox_ml, ox_ol = rec_sess_fp32.run(None, {"strip": dummy_rec.numpy()})
        rec_ml_diff = float(np.max(np.abs(pt_ml.numpy() - ox_ml)))
        rec_ol_diff = float(np.max(np.abs(pt_ol.numpy() - ox_ol)))
    print(f"ONNX Parity max_abs_diff -> det={det_diff:.2e}, rec_ml={rec_ml_diff:.2e}, rec_ol={rec_ol_diff:.2e}", flush=True)
    assert det_diff < 1e-3 and rec_ml_diff < 1e-3 and rec_ol_diff < 1e-3

    # Balanced calibration readers (Toloka train + Dryad + synthetic 1/2/3-dec)
    calib_tol = [m for m in meta_tol_tr if m["strip"] is not None][:60]
    calib_det_items = []
    for m in calib_tol:
        with Image.open(toloka_root / "images" / m["photo_name"]) as im:
            orig = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
        lb, _, _, _, _ = letterbox_rgb(orig, DET_SIZE, LETTERBOX_FILL)
        calib_det_items.append({"image": to_nchw_norm(lb[None])})
    for fn in dryad_det_va_files[:40]:
        with Image.open(det_tr_img / fn) as im:
            orig = np.asarray(im.convert("RGB"), dtype=np.uint8)
        lb, _, _, _, _ = letterbox_rgb(orig, DET_SIZE, LETTERBOX_FILL)
        calib_det_items.append({"image": to_nchw_norm(lb[None])})

    calib_rec_items = []
    for m in calib_tol:
        s0 = to_nchw_norm(m["strip"][None])
        calib_rec_items.append({"strip": np.ascontiguousarray(np.concatenate([s0, s0[:, :, ::-1, ::-1]], axis=0))})
    cal_rng = random.Random(SEED + 99)
    for k, (ni, nd) in enumerate([(4, 0), (5, 1), (4, 1), (5, 2), (4, 2), (5, 3)] * 7):
        if len(calib_rec_items) >= 100:
            break
        im_c, _ = compose_multidec_strip(
            dry5_only_imgs[k], dry5_only_lbls[k], dry5_only_imgs[(k + 7) % len(dry5_only_imgs)],
            dry5_only_lbls[(k + 7) % len(dry5_only_lbls)], ni, nd, cal_rng, with_dot_bar=(nd > 0 and k % 2 == 0),
        )
        s0 = to_nchw_norm(im_c[None])
        calib_rec_items.append({"strip": np.ascontiguousarray(np.concatenate([s0, s0[:, :, ::-1, ::-1]], axis=0))})

    class _ListReader(CalibrationDataReader):
        def __init__(self, items):
            self.items = items
            self.idx = 0

        def get_next(self):
            if self.idx >= len(self.items):
                return None
            it = self.items[self.idx]
            self.idx += 1
            return it

    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = Path(tmp_s)
        det_prep, rec_prep = tmp / "det_prep.onnx", tmp / "rec_prep.onnx"
        quant_pre_process(str(det_onnx_fp32), str(det_prep))
        quant_pre_process(str(rec_onnx_fp32), str(rec_prep))
        quantize_static(str(det_prep), str(det_onnx_int8), _ListReader(calib_det_items),
                        quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
        quantize_static(str(rec_prep), str(rec_onnx_int8), _ListReader(calib_rec_items),
                        quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)

    # =========================================================================
    # 4. FULL BENCHMARK: FP32 & INT8 ON TOLOKA E2E + DRYAD + MULTI-DECIMAL
    # =========================================================================
    def eval_onnx_suite(det_path: Path, rec_path: Path) -> dict[str, Any]:
        ds = ort.InferenceSession(str(det_path), providers=["CPUExecutionProvider"])
        rs = ort.InferenceSession(str(rec_path), providers=["CPUExecutionProvider"])

        det_ms, rec_ms, tot_ms = [], [], []
        int5_ok = full8_ok = dec_n = auto_n = auto_ok = 0
        rows_out = []
        for m in meta_tol_te:
            with Image.open(toloka_root / "images" / m["photo_name"]) as raw_im:
                orig = np.asarray(ImageOps.exif_transpose(raw_im).convert("RGB"), dtype=np.uint8)
            oh, ow = orig.shape[:2]
            t0 = time.perf_counter()
            lb, _, _, _, _ = letterbox_rgb(orig, DET_SIZE, LETTERBOX_FILL)
            logits = ds.run(None, {"image": to_nchw_norm(lb[None])})[0][0, 0]
            t1 = time.perf_counter()
            pm_crop = unletterbox_mask((logits >= 0.0).astype(np.uint8), oh, ow, int(logits.shape[0]))
            strip, _ = warp_meter_strip(orig, pm_crop, IMG_W, IMG_H, 1.08, 1.18)
            if strip is None:
                pred, cf, op, rt = "", 0.0, 0.0, False
            else:
                s0 = to_nchw_norm(strip[None])
                pair = np.ascontiguousarray(np.concatenate([s0, s0[:, :, ::-1, ::-1]], axis=0))
                ml, ol = rs.run(None, {"strip": pair})
                fl = bool(ol[1] > ol[0])
                op = float(1.0 / (1.0 + math.exp(-abs(float(ol[1] - ol[0])))))
                txts, _, mins = decode_ctc_12_np(ml)
                pred = txts[1 if fl else 0]
                cf = float(mins[1 if fl else 0])
                rt = fl
            t2 = time.perf_counter()
            det_ms.append((t1 - t0) * 1000.0)
            rec_ms.append((t2 - t1) * 1000.0)
            tot_ms.append((t2 - t0) * 1000.0)

            ip, _ = split_int_dec(pred)
            ok_i5 = ip == m["gt_int5"]
            ok_f8 = pred == m["gt_full"]
            if ok_i5:
                int5_ok += 1
            if m["has_dec"]:
                dec_n += 1
                if ok_f8:
                    full8_ok += 1
            auto = bool(ip.isdigit() and 4 <= len(ip) <= 6 and cf >= 0.95 and op >= 0.90)
            if auto:
                auto_n += 1
                if ok_i5:
                    auto_ok += 1
            rows_out.append({"photo_name": m["photo_name"], "gt": m["gt_full"], "pred": pred, "conf": round(cf, 4), "auto": int(auto), "ok_i5": int(ok_i5), "ok_f8": int(ok_f8)})

        # Held-out multi-decimal eval (strictly dryad_rec_te)
        mdec_em = {}
        for k, (imgs_k, lbls_k) in mdec_sets.items():
            hits = 0
            for im_k, lb_k in zip(imgs_k, lbls_k):
                s0 = to_nchw_norm(im_k[None])
                pair = np.ascontiguousarray(np.concatenate([s0, s0[:, :, ::-1, ::-1]], axis=0))
                ml, ol = rs.run(None, {"strip": pair})
                fl = bool(ol[1] > ol[0])
                pred_k = decode_ctc_12_np(ml)[0][1 if fl else 0]
                if pred_k == lb_k:
                    hits += 1
            mdec_em[k] = round(hits / len(lbls_k), 4)

        n = len(meta_tol_te)
        return {
            "det_mb": round(det_path.stat().st_size / (1024 * 1024), 2),
            "rec_mb": round(rec_path.stat().st_size / (1024 * 1024), 2),
            "bundle_mb": round((det_path.stat().st_size + rec_path.stat().st_size) / (1024 * 1024), 2),
            "cpu_det_median_ms": round(statistics.median(det_ms), 2),
            "cpu_rec_median_ms": round(statistics.median(rec_ms), 2),
            "cpu_e2e_median_ms": round(statistics.median(tot_ms), 2),
            "toloka_int5_EM": round(int5_ok / n, 4),
            "toloka_full8_EM": round(full8_ok / max(dec_n, 1), 4),
            "auto_accept_n": auto_n,
            "auto_accept_cov": round(auto_n / n, 4),
            "auto_accept_int5_EM": round(auto_ok / max(auto_n, 1), 4),
            "multidec_EM": mdec_em,
            "rows": rows_out,
        }

    # Dryad rec_test PyTorch eval
    crnn.load_state_dict(torch.load(ckpt_rec, map_location=device, weights_only=True))
    crnn.eval()
    dry_te_p, dry_te_c, _, _ = predict_strips(crnn, X_dry_te_s)
    dry_te_n = dryad_rec_te["n"].to_numpy()
    dry_ok = np.array([p == t for p, t in zip(dry_te_p, y_dry_te_s)], dtype=np.float32)
    dryad_rec_test_metrics = {
        "n": len(y_dry_te_s),
        "EM": round(float(dry_ok.mean()), 4),
        "EM_5d": round(float(dry_ok[dry_te_n == 5].mean()), 4),
        "EM_6d": round(float(dry_ok[dry_te_n == 6].mean()), 4),
        "CER": round(cer(y_dry_te_s, dry_te_p), 4),
    }
    print("Dryad rec_test v2.2:", dryad_rec_test_metrics, flush=True)

    fp32_eval = eval_onnx_suite(det_onnx_fp32, rec_onnx_fp32)
    int8_eval = eval_onnx_suite(det_onnx_int8, rec_onnx_int8)
    pd.DataFrame(int8_eval.pop("rows")).to_csv(work / "toloka_test_preds_v22_int8.csv", index=False)
    fp32_eval.pop("rows", None)

    gates = {
        "toloka_det_r50_ge_0_995": toloka_det_test_metrics["recall_0_5"] >= 0.995,
        "toloka_det_miou_ge_0_875": toloka_det_test_metrics["mIoU"] >= 0.875,
        "dryad_rec_em_ge_0_970": dryad_rec_test_metrics["EM"] >= 0.970,
        "toloka_int8_int5_ge_0_943": int8_eval["toloka_int5_EM"] >= 0.943,
        "toloka_int8_full8_ge_0_834": int8_eval["toloka_full8_EM"] >= 0.834,
        "auto_accept_int5_ge_0_990": int8_eval["auto_accept_int5_EM"] >= 0.990,
        "multidec_1_dec_ge_0_90": int8_eval["multidec_EM"]["1_dec"] >= 0.90,
        "multidec_2_dec_ge_0_90": int8_eval["multidec_EM"]["2_dec"] >= 0.90,
    }

    summary = {
        "version": "2.2.0",
        "det_params": det_params,
        "rec_params": sum(p.numel() for p in crnn.parameters()),
        "best_det_epoch": best_det_ep,
        "best_rec_epoch": best_rec_ep,
        "onnx_parity": {"det": det_diff, "rec_ml": rec_ml_diff, "rec_ol": rec_ol_diff},
        "dryad_det_test": dryad_det_test_metrics,
        "toloka_det_test": toloka_det_test_metrics,
        "dryad_rec_test": dryad_rec_test_metrics,
        "onnx_fp32": fp32_eval,
        "onnx_int8": int8_eval,
        "promotion_gates": gates,
        "promotion_gate_passed": all(gates.values()),
    }
    (work / "v22_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("=== V2.2 TRAINING & QUANT COMPLETE ===\n" + json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
