"""MeterRead-VN v2.0 multi-domain training & ONNX export script for Kaggle T4 GPU."""
from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

SEED = 42
DET_SIZE = 320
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


def letterbox_rgb(img_u8: np.ndarray, target: int = DET_SIZE, fill: int = LETTERBOX_FILL) -> tuple[np.ndarray, int, int, int, int]:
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


def unletterbox_mask(mask_320: np.ndarray, orig_h: int, orig_w: int, target: int = DET_SIZE) -> np.ndarray:
    pad_x, pad_y, new_w, new_h, _ = letterbox_params(orig_h, orig_w, target)
    crop = mask_320[pad_y : pad_y + new_h, pad_x : pad_x + new_w]
    return crop


def unletterbox_mask_fullres(mask_320: np.ndarray, orig_h: int, orig_w: int, target: int = DET_SIZE) -> np.ndarray:
    crop = unletterbox_mask(mask_320, orig_h, orig_w, target)
    return cv2.resize(crop.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)


def parse_ood_value(value_str: str | float) -> tuple[str, str, str]:
    milli = int(round(float(value_str) * 1000.0))
    int_part = milli // 1000
    dec_part = milli % 1000
    gt_int5 = f"{int_part:05d}"
    gt_dec3 = f"{dec_part:03d}"
    return gt_int5, gt_dec3, f"{gt_int5}.{gt_dec3}"


def build_toloka_split(df, seed: int = SEED):
    """Group-aware 70/10/20 split by round(value, 3) so duplicate readings never cross splits."""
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
    mg_bt = (part[:, :, -1] - part[:, :, -2]).T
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


def _run_inline_unit_checks() -> None:
    for oh, ow in [(1333, 1000), (1000, 1333), (480, 640)]:
        img = np.zeros((oh, ow, 3), dtype=np.uint8)
        msk = np.zeros((oh, ow), dtype=np.uint8)
        msk[oh // 3 : oh // 2, ow // 4 : (3 * ow) // 4] = 255
        lb_img, px, py, nw, nh = letterbox_rgb(img, DET_SIZE)
        lb_msk = letterbox_mask(msk, DET_SIZE)
        assert lb_img.shape == (DET_SIZE, DET_SIZE, 3)
        assert lb_msk.shape == (DET_SIZE, DET_SIZE)
        restored = unletterbox_mask_fullres((lb_msk > 127).astype(np.uint8), oh, ow, DET_SIZE)
        assert restored.shape == (oh, ow)
        iou = float((restored & (msk > 127)).sum()) / float((restored | (msk > 127)).sum())
        assert iou > 0.97, f"Roundtrip letterbox IoU too low: {iou}"

    assert parse_ood_value("65.475") == ("00065", "475", "00065.475")
    dummy = np.full((8, 1, NUM_CLASSES), -10.0, dtype=np.float32)
    for t, cid in enumerate([0, 1, 1, 11, 2, 0, 2, 3]):
        dummy[t, 0, cid] = 5.0
    txts, _, _ = decode_ctc_12_np(dummy)
    assert txts == ["0.112"], f"Unexpected decode: {txts}"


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
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
    from torchvision.models import ResNet18_Weights, resnet18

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
    # 0. BUILD ZERO-LEAKAGE SPLITS (DRYAD + TOLOKA)
    # =========================================================================
    toloka_raw = pd.read_csv(toloka_root / "data.csv")
    toloka_df = build_toloka_split(toloka_raw, seed=SEED)
    toloka_df[["photo_name", "value", "gt_int5", "gt_dec3", "gt_full", "role"]].to_csv(
        work / "toloka_split_v2.csv", index=False
    )
    print("Toloka split counts:", toloka_df["role"].value_counts().to_dict(), flush=True)

    # Dryad Detection split (identical to v1)
    det_dir = dd / "detection"
    det_tr_img, det_tr_msk = det_dir / "train" / "train_img", det_dir / "train" / "train_seg_label"
    det_te_img, det_te_msk = det_dir / "test" / "test_img", det_dir / "test" / "test_seg_label"
    all_det_files = sorted(p.name for p in det_tr_img.iterdir() if p.is_file())
    perm = np.random.default_rng(SEED).permutation(len(all_det_files))
    dryad_det_va_files = [all_det_files[i] for i in perm[:1000]]
    dryad_det_tr_files = [all_det_files[i] for i in perm[1000:9000]]
    dryad_det_te_files = sorted(p.name for p in det_te_img.iterdir() if p.is_file())
    assert len(set(dryad_det_tr_files) & set(dryad_det_va_files)) == 0

    # Dryad Recognition split (identical to v1)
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
    print(f"Dryad rec splits: train={len(dryad_rec_tr)}, val={len(dryad_rec_va)}, test={len(dryad_rec_te)}", flush=True)

    # =========================================================================
    # 1. STAGE 1: MULTI-DOMAIN LETTERBOX DETECTOR (ResNet18UNet 320x320)
    # =========================================================================
    class UpBlock(nn.Module):
        def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            return self.block(torch.cat([x, skip], dim=1))

    class ResNet18UNet(nn.Module):
        def __init__(self):
            super().__init__()
            bb = resnet18(weights=ResNet18_Weights.DEFAULT)
            self.enc1 = nn.Sequential(bb.conv1, bb.bn1, bb.relu)
            self.enc2 = nn.Sequential(bb.maxpool, bb.layer1)
            self.enc3 = bb.layer2
            self.enc4 = bb.layer3
            self.enc5 = bb.layer4
            self.up4 = UpBlock(512, 256, 256)
            self.up3 = UpBlock(256, 128, 128)
            self.up2 = UpBlock(128, 64, 64)
            self.up1 = UpBlock(64, 64, 32)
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
            d = F.interpolate(d, size=x.shape[-2:], mode="bilinear", align_corners=False)
            return self.head(d)

    def load_dryad_det(files: list[str], img_dir: Path, msk_dir: Path, tag: str) -> tuple[np.ndarray, np.ndarray]:
        n = len(files)
        X = np.empty((n, DET_SIZE, DET_SIZE, 3), dtype=np.uint8)
        M = np.empty((n, DET_SIZE, DET_SIZE), dtype=np.uint8)

        def _one(args: tuple[int, str]):
            i, fn = args
            with Image.open(img_dir / fn) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
            with Image.open(msk_dir / fn) as mk:
                m_arr = (np.asarray(mk.convert("L")) > 127).astype(np.uint8)
            lb_i, _, _, _, _ = letterbox_rgb(arr, DET_SIZE)
            lb_m = letterbox_mask(m_arr, DET_SIZE)
            return i, lb_i, lb_m

        t0 = time.time()
        with ThreadPoolExecutor(max_workers=12) as ex:
            for done, (i, lb_i, lb_m) in enumerate(ex.map(_one, enumerate(files)), 1):
                X[i], M[i] = lb_i, lb_m
                if done % 2000 == 0 or done == n:
                    print(f"[{tag}] {done}/{n} ({time.time()-t0:.1f}s)", flush=True)
        return X, M

    def load_toloka_det_and_strips(sub_df, tag: str) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
        names = sub_df["photo_name"].tolist()
        rows_meta = sub_df.to_dict("records")
        n = len(names)
        X = np.empty((n, DET_SIZE, DET_SIZE, 3), dtype=np.uint8)
        M = np.empty((n, DET_SIZE, DET_SIZE), dtype=np.uint8)
        extra: list[dict[str, Any]] = [{} for _ in range(n)]

        def _one(args: tuple[int, dict[str, Any]]):
            i, rec = args
            fn = rec["photo_name"]
            with Image.open(toloka_root / "images" / fn) as raw_im:
                orig = np.asarray(ImageOps.exif_transpose(raw_im).convert("RGB"), dtype=np.uint8)
            with Image.open(toloka_root / "masks" / fn) as raw_mk:
                gt = (np.asarray(ImageOps.exif_transpose(raw_mk).convert("L")) > 127).astype(np.uint8)
            assert orig.shape[:2] == gt.shape[:2], f"EXIF mismatch on {fn}"
            lb_i, _, _, _, _ = letterbox_rgb(orig, DET_SIZE)
            lb_m = letterbox_mask(gt, DET_SIZE)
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
        [np.ones(len(X_det_dry_tr), dtype=np.float64), np.full(len(X_det_tol_tr), 4.0, dtype=np.float64)]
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
        num_samples=10000,
        replacement=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    det_train_loader = DataLoader(DetDataset(X_det_mix, M_det_mix), batch_size=32, sampler=det_sampler)
    det_dry_va_loader = DataLoader(DetDataset(X_det_dry_va, M_det_dry_va), batch_size=64, shuffle=False)
    det_tol_va_loader = DataLoader(DetDataset(X_det_tol_va, M_det_tol_va), batch_size=64, shuffle=False)

    def aug_det_batch(x: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, _, H, W = x.shape
        flip = torch.rand(B, 1, 1, 1, device=x.device) < 0.5
        xf = torch.where(flip, x.flip(-1), x)
        mf = torch.where(flip, m.flip(-1), m)

        angle = torch.rand(B, device=x.device) * (2.0 * np.pi)
        scale = 0.65 + torch.rand(B, device=x.device) * 0.65
        tx = (torch.rand(B, device=x.device) - 0.5) * 0.24
        ty = (torch.rand(B, device=x.device) - 0.5) * 0.24
        ca, sa = torch.cos(angle) / scale, torch.sin(angle) / scale
        theta = torch.stack([ca, -sa * (H / W), tx, sa * (W / H), ca, ty], dim=1).view(B, 2, 3)
        grid = F.affine_grid(theta, xf.size(), align_corners=False)
        xa = F.grid_sample(xf, grid, mode="bilinear", padding_mode="border", align_corners=False)
        ma = F.grid_sample(mf, grid, mode="nearest", padding_mode="zeros", align_corners=False)

        keep = ma.sum(dim=(1, 2, 3), keepdim=True) >= 16.0
        x_out = torch.where(keep, xa, xf)
        m_out = torch.where(keep, ma, mf)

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
        dice = (2.0 * inter + eps) / (denom + eps)
        return 0.5 * bce + 0.5 * (1.0 - dice.mean())

    @torch.no_grad()
    def eval_det_loader(model: nn.Module, loader: DataLoader, thr: float = 0.5) -> tuple[float, float, float, float]:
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

    det_model = ResNet18UNet().to(device)
    EPOCHS_DET = 15
    opt_d = torch.optim.AdamW(det_model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=EPOCHS_DET, eta_min=1e-5)
    scaler_d = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_det = models_dir / "best_unet_det_v2.pt"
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
        score = 0.5 * d_iou + 0.5 * t_iou
        mark = ""
        if score > best_det_score:
            best_det_score, best_det_ep = score, ep
            torch.save(det_model.state_dict(), ckpt_det)
            mark = " *best*"
        print(
            f"[DetV2 Ep {ep:02d}/{EPOCHS_DET}] loss={loss_sum/cnt:.4f} | "
            f"Dryad mIoU={d_iou:.4f} (R50={d_r50*100:.1f}%) | "
            f"Toloka mIoU={t_iou:.4f} (R50={t_r50*100:.1f}%) ({time.time()-t_ep:.1f}s){mark}",
            flush=True,
        )

    # Free detector training arrays before recognition stage
    del X_det_dry_tr, M_det_dry_tr, X_det_mix, M_det_mix, X_det_tol_tr, M_det_tol_tr

    # Evaluate Detector on Dryad det_test (13,391) & Toloka det_test (~249, full-res after unletterbox)
    det_model.load_state_dict(torch.load(ckpt_det, map_location=device, weights_only=True))
    det_model.eval()

    def _eval_dryad_det_test() -> dict[str, float]:
        iou_s = dice_s = r50_s = r75_s = 0.0
        done_s = 0
        BS = 64

        def _load_te(fn: str):
            with Image.open(det_te_img / fn) as im:
                lb_i, _, _, _, _ = letterbox_rgb(np.asarray(im.convert("RGB"), dtype=np.uint8), DET_SIZE)
            with Image.open(det_te_msk / fn) as mk:
                lb_m = letterbox_mask((np.asarray(mk.convert("L")) > 127).astype(np.uint8), DET_SIZE)
            return lb_i, lb_m

        with ThreadPoolExecutor(max_workers=12) as ex, torch.no_grad():
            for st in range(0, len(dryad_det_te_files), BS):
                batch = dryad_det_te_files[st : st + BS]
                pairs = list(ex.map(_load_te, batch))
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
                done_s += len(batch)
        return {
            "n": done_s,
            "mIoU": round(iou_s / done_s, 4),
            "Dice": round(dice_s / done_s, 4),
            "recall_0_5": round(r50_s / done_s, 4),
            "recall_0_75": round(r75_s / done_s, 4),
        }

    dryad_det_test_metrics = _eval_dryad_det_test()
    print("Dryad det_test v2:", dryad_det_test_metrics, flush=True)

    # Toloka det_test full-res IoU + store pred masks for end-to-end eval
    tol_te_pred_masks_crop: list[np.ndarray] = []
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
                pm_320 = (prob_map >= 0.5).astype(np.uint8)
                pm_crop = unletterbox_mask(pm_320, oh, ow, DET_SIZE)
                tol_te_pred_masks_crop.append(pm_crop)
                pm_full = cv2.resize(pm_crop, (ow, oh), interpolation=cv2.INTER_NEAREST)
                inter = float(np.logical_and(pm_full > 0, gt_full > 0).sum())
                union = float(np.logical_or(pm_full > 0, gt_full > 0).sum())
                iou = (inter + 1e-6) / (union + 1e-6)
                dice = (2.0 * inter + 1e-6) / (float((pm_full > 0).sum()) + float((gt_full > 0).sum()) + 1e-6)
                tol_te_ious.append(iou)
                tol_te_dices.append(dice)
                m_info["gt_mask"] = None  # free full-res GT mask

    toloka_det_test_metrics = {
        "n": len(tol_te_ious),
        "mIoU": round(float(np.mean(tol_te_ious)), 4),
        "Dice": round(float(np.mean(tol_te_dices)), 4),
        "recall_0_5": round(float(np.mean(np.array(tol_te_ious) >= 0.5)), 4),
        "recall_0_75": round(float(np.mean(np.array(tol_te_ious) >= 0.75)), 4),
    }
    print("Toloka det_test v2 (full-res):", toloka_det_test_metrics, flush=True)
    del X_det_dry_va, M_det_dry_va, X_det_tol_va, M_det_tol_va, X_det_tol_te, M_det_tol_te

    # =========================================================================
    # 2. STAGE 2: 12-CLASS DUALORIENTCRNN (48x256, T=64)
    # =========================================================================
    def _load_strip_256(path: str) -> np.ndarray:
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB").resize((IMG_W, IMG_H), Image.BILINEAR), dtype=np.uint8)

    def build_dryad_strips(df_sub, tag: str) -> np.ndarray:
        paths = df_sub["path"].tolist()
        out = np.empty((len(paths), IMG_H, IMG_W, 3), dtype=np.uint8)
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=12) as ex:
            for i, arr in enumerate(ex.map(_load_strip_256, paths)):
                out[i] = arr
                if (i + 1) % 3000 == 0 or (i + 1) == len(paths):
                    print(f"[{tag}] {i+1}/{len(paths)} ({time.time()-t0:.1f}s)", flush=True)
        return out

    X_dry_tr_s = build_dryad_strips(dryad_rec_tr, "dry_rec_tr")
    X_dry_va_s = build_dryad_strips(dryad_rec_va, "dry_rec_va")
    X_dry_te_s = build_dryad_strips(dryad_rec_te, "dry_rec_te")
    y_dry_tr_s = dryad_rec_tr["label"].tolist()
    y_dry_va_s = dryad_rec_va["label"].tolist()
    y_dry_te_s = dryad_rec_te["label"].tolist()
    dry_5d_idx = np.where(dryad_rec_tr["n"].to_numpy() == 5)[0]

    # Clean Toloka training strips (only has_dec=True so label is exact "XXXXX.YYY")
    tol_rec_tr_items = [m for m in meta_tol_tr if m["strip"] is not None and m["has_dec"]]
    X_tol_tr_s = np.stack([m["strip"] for m in tol_rec_tr_items])
    y_tol_tr_s = [m["gt_full"] for m in tol_rec_tr_items]

    X_rec_mix = np.concatenate([X_dry_tr_s, X_tol_tr_s], axis=0)
    y_rec_mix = y_dry_tr_s + y_tol_tr_s
    is_dry5_flag = np.concatenate(
        [
            (dryad_rec_tr["n"].to_numpy() == 5),
            np.zeros(len(X_tol_tr_s), dtype=bool),
        ]
    )
    w_dry = np.where(dryad_rec_tr["n"].to_numpy() == 6, 2.5, 1.0)
    w_tol = np.full(len(X_tol_tr_s), 8.0)
    rec_weights = np.concatenate([w_dry, w_tol])

    print(
        f"Rec mix: Dryad={len(X_dry_tr_s)} (5d={(dryad_rec_tr['n']==5).sum()}, 6d={(dryad_rec_tr['n']==6).sum()}), "
        f"Toloka={len(X_tol_tr_s)} (weight=8x)",
        flush=True,
    )

    class MultiDomainStripDataset(Dataset):
        def __init__(
            self,
            arr_u8: np.ndarray,
            labels: list[str],
            is_dry5: np.ndarray | None = None,
            dry5_pool_imgs: np.ndarray | None = None,
            dry5_pool_lbls: list[str] | None = None,
            synth_prob: float = 0.0,
        ):
            self.arr = arr_u8
            self.labels = labels
            self.is_dry5 = is_dry5
            self.pool_imgs = dry5_pool_imgs
            self.pool_lbls = dry5_pool_lbls
            self.synth_prob = synth_prob

        def __len__(self) -> int:
            return len(self.labels)

        def _make_red_3digit(self, idx: int) -> tuple[np.ndarray, str]:
            # Take a 3-digit chunk (positions 2:5) from a random 5-digit strip so spacing matches wheel gauges
            im5 = self.pool_imgs[idx]
            lbl5 = self.pool_lbls[idx]
            w_crop = im5[:, int(round(IMG_W * 0.40)) :, :]  # last 3 digits
            red_patch = cv2.resize(w_crop, (96, IMG_H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            # Apply realistic red-wheel styling: either red background tint or reddish hue shift
            if random.random() < 0.7:
                # Red background with white/dark digits tint
                red_patch[:, :, 0] = np.clip(red_patch[:, :, 0] * 1.15 + 75.0, 0, 255)
                red_patch[:, :, 1] = np.clip(red_patch[:, :, 1] * 0.55, 0, 255)
                red_patch[:, :, 2] = np.clip(red_patch[:, :, 2] * 0.55, 0, 255)
            else:
                # Dark-red digits on light background
                red_patch[:, :, 0] = np.clip(red_patch[:, :, 0] * 1.25 + 30.0, 0, 255)
                red_patch[:, :, 1] = np.clip(red_patch[:, :, 1] * 0.75, 0, 255)
                red_patch[:, :, 2] = np.clip(red_patch[:, :, 2] * 0.75, 0, 255)
            return red_patch.astype(np.uint8), lbl5[2:5]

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
                j = random.randrange(len(self.pool_imgs))
                left = cv2.resize(img, (160, IMG_H), interpolation=cv2.INTER_LINEAR)
                right, dec3 = self._make_red_3digit(j)
                img = np.concatenate([left, right], axis=1)
                lbl = f"{lbl}.{dec3}"
            return img, lbl

    def collate_strips(batch):
        xs, labels = zip(*batch)
        x_t = torch.from_numpy(np.stack(xs))
        tgt_lens = torch.tensor([len(s) for s in labels], dtype=torch.long)
        targets = torch.tensor([CHAR_TO_ID[ch] for s in labels for ch in s], dtype=torch.long)
        return x_t, targets, tgt_lens, list(labels)

    rec_sampler = WeightedRandomSampler(
        weights=torch.as_tensor(rec_weights, dtype=torch.double),
        num_samples=18000,
        replacement=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    dry5_only_imgs = X_dry_tr_s[dry_5d_idx]
    dry5_only_lbls = [y_dry_tr_s[k] for k in dry_5d_idx]
    rec_train_ds = MultiDomainStripDataset(
        X_rec_mix,
        y_rec_mix,
        is_dry5=is_dry5_flag,
        dry5_pool_imgs=dry5_only_imgs,
        dry5_pool_lbls=dry5_only_lbls,
        synth_prob=0.22,
    )
    rec_train_loader = DataLoader(rec_train_ds, batch_size=64, sampler=rec_sampler, collate_fn=collate_strips)
    dry_va_loader = DataLoader(MultiDomainStripDataset(X_dry_va_s, y_dry_va_s), batch_size=128, shuffle=False, collate_fn=collate_strips)
    dry_te_loader = DataLoader(MultiDomainStripDataset(X_dry_te_s, y_dry_te_s), batch_size=128, shuffle=False, collate_fn=collate_strips)

    def aug_rec_batch(x: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape
        alpha = 1.0 + (torch.rand(B, 1, 1, 1, device=x.device) - 0.5) * 0.45
        beta = (torch.rand(B, 1, 1, 1, device=x.device) - 0.5) * 0.18
        gain = 0.90 + torch.rand(B, 3, 1, 1, device=x.device) * 0.20
        x = (x * alpha * gain + beta).clamp(0.0, 1.0)
        angle = (torch.rand(B, device=x.device) - 0.5) * (7.0 * np.pi / 180.0)
        scale = 1.0 + (torch.rand(B, device=x.device) - 0.5) * 0.10
        tx = (torch.rand(B, device=x.device) - 0.5) * 0.06
        ty = (torch.rand(B, device=x.device) - 0.5) * 0.06
        ca, sa = torch.cos(angle) / scale, torch.sin(angle) / scale
        theta = torch.stack([ca, -sa * (H / W), tx, sa * (W / H), ca, ty], dim=1).view(B, 2, 3)
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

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
    def predict_strips(model: nn.Module, strips_u8: np.ndarray, batch_size: int = 64) -> tuple[list[str], list[float], list[float], list[bool]]:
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

    def score_toloka_meta(model: nn.Module, metas: list[dict[str, Any]]) -> dict[str, Any]:
        valid_idx = [i for i, m in enumerate(metas) if m["strip"] is not None]
        strips = np.stack([metas[i]["strip"] for i in valid_idx])
        preds_v, confs_v, ops_v, rots_v = predict_strips(model, strips)
        pred_map = {idx: (p, c, op, rt) for idx, p, c, op, rt in zip(valid_idx, preds_v, confs_v, ops_v, rots_v)}
        int5_hits = 0
        full_hits = 0
        dec_n = 0
        for i, m in enumerate(metas):
            p, _, _, _ = pred_map.get(i, ("", 0.0, 0.0, False))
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

    crnn = DualOrientCRNN(NUM_CLASSES).to(device)
    with torch.no_grad():
        _m, _, _o = crnn(torch.zeros(2, 3, IMG_H, IMG_W, device=device))
    assert _m.shape == (IMG_W // 4, 2, NUM_CLASSES) and _o.shape == (2,)
    print(f"DualOrientCRNN-12: {sum(p.numel() for p in crnn.parameters()):,} params | T={_m.shape[0]}", flush=True)

    EPOCHS_REC = 25
    ctc_crit = nn.CTCLoss(blank=BLANK_ID, reduction="none", zero_infinity=False)
    opt_r = torch.optim.AdamW(crnn.parameters(), lr=1e-3, weight_decay=1e-4)
    sched_r = torch.optim.lr_scheduler.CosineAnnealingLR(opt_r, T_max=EPOCHS_REC, eta_min=1e-5)
    scaler_r = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_rec = models_dir / "best_crnn_v2_multi.pt"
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
        dry_va_cer = cer(y_dry_va_s, dry_preds)
        tol_va_res = score_toloka_meta(crnn, meta_tol_va)
        comb_score = 0.5 * dry_va_em + 0.5 * tol_va_res["int5_EM"] + 0.05 * tol_va_res["full8_EM"]
        mark = ""
        if comb_score > best_rec_score:
            best_rec_score, best_rec_ep = comb_score, ep
            torch.save(crnn.state_dict(), ckpt_rec)
            mark = " *best*"
        print(
            f"[RecV2 Ep {ep:02d}/{EPOCHS_REC}] loss={loss_sum/max(sample_cnt,1):.3f} | "
            f"Dryad Val EM={dry_va_em*100:.2f}% (CER={dry_va_cer*100:.2f}%) | "
            f"Toloka Val int5={tol_va_res['int5_EM']*100:.2f}% full8={tol_va_res['full8_EM']*100:.2f}% "
            f"({time.time()-t_ep:.1f}s){mark}",
            flush=True,
        )

    # =========================================================================
    # 3. FINAL EVALUATION, THRESHOLD CALIBRATION, ONNX EXPORT & PARITY CHECK
    # =========================================================================
    crnn.load_state_dict(torch.load(ckpt_rec, map_location=device, weights_only=True))
    crnn.eval()

    # Val threshold selection (val-only, never touching test)
    dry_va_p, dry_va_c, _, _ = predict_strips(crnn, X_dry_va_s)
    dry_va_ok = np.array([p == t for p, t in zip(dry_va_p, y_dry_va_s)])
    dry_va_c_np = np.array(dry_va_c)
    conf_thr = float(np.quantile(dry_va_c_np, 0.10))
    high_thr = float(np.quantile(dry_va_c_np, 0.25))

    # Dryad Test (2,400)
    dry_te_p, dry_te_c, dry_te_op, dry_te_rot = predict_strips(crnn, X_dry_te_s)
    dry_te_df = dryad_rec_te[["file", "n", "label"]].copy()
    dry_te_df["pred"] = dry_te_p
    dry_te_df["ok"] = (dry_te_df["label"] == dry_te_df["pred"]).astype(int)
    dry_te_df["min_conf"] = dry_te_c
    dry_te_df["orient_prob"] = dry_te_op
    dry_te_df["rot180"] = dry_te_rot
    dry_te_df.to_csv(work / "dryad_test_preds_v2.csv", index=False)

    dry5 = dry_te_df[dry_te_df["n"] == 5]
    dry6 = dry_te_df[dry_te_df["n"] == 6]
    dry_sel = dry_te_df[dry_te_df["min_conf"] >= conf_thr]
    dryad_rec_test_metrics = {
        "n": len(dry_te_df),
        "EM": round(float(dry_te_df["ok"].mean()), 4),
        "EM_5d": round(float(dry5["ok"].mean()), 4),
        "EM_6d": round(float(dry6["ok"].mean()), 4),
        "CER": round(cer(dry_te_df["label"].tolist(), dry_te_df["pred"].tolist()), 4),
        "selective_EM": round(float(dry_sel["ok"].mean()), 4),
        "selective_cov": round(len(dry_sel) / len(dry_te_df), 4),
    }
    print("Dryad rec_test v2:", dryad_rec_test_metrics, flush=True)

    # Toloka Test Oracle-Crop & End-to-End (held-out ~249)
    tol_te_oracle = score_toloka_meta(crnn, meta_tol_te)
    tol_or_strips = [m["strip"] for m in meta_tol_te]
    or_p_map: dict[int, tuple[str, float]] = {}
    valid_or_idx = [i for i, s in enumerate(tol_or_strips) if s is not None]
    if valid_or_idx:
        vp, vc, _, _ = predict_strips(crnn, np.stack([tol_or_strips[i] for i in valid_or_idx]))
        for i, p, c in zip(valid_or_idx, vp, vc):
            or_p_map[i] = (p, c)

    # End-to-end strips from predicted crop masks
    e2e_strips: list[np.ndarray | None] = []
    for m_info, pm_crop in zip(meta_tol_te, tol_te_pred_masks_crop):
        fn = m_info["photo_name"]
        with Image.open(toloka_root / "images" / fn) as raw_im:
            orig = np.asarray(ImageOps.exif_transpose(raw_im).convert("RGB"), dtype=np.uint8)
        st, _ = warp_meter_strip(orig, pm_crop, IMG_W, IMG_H, 1.08, 1.18)
        e2e_strips.append(st)

    valid_e2e_idx = [i for i, s in enumerate(e2e_strips) if s is not None]
    e2e_p_map: dict[int, tuple[str, float, float, bool]] = {}
    if valid_e2e_idx:
        ep, ec, eop, erot = predict_strips(crnn, np.stack([e2e_strips[i] for i in valid_e2e_idx]))
        for i, p, c, op, rt in zip(valid_e2e_idx, ep, ec, eop, erot):
            e2e_p_map[i] = (p, c, op, rt)

    tol_rows_out = []
    for i, m_info in enumerate(meta_tol_te):
        op_txt, op_cf = or_p_map.get(i, ("", 0.0))
        ep_txt, ep_cf, ep_op, ep_rt = e2e_p_map.get(i, ("", 0.0, 0.0, False))
        ep_int, ep_dec = split_int_dec(ep_txt)
        op_int, _ = split_int_dec(op_txt)
        auto_ok = bool(ep_int.isdigit() and len(ep_int) in (5, 6) and ep_cf >= conf_thr and ep_op >= 0.90)
        tol_rows_out.append(
            {
                "photo_name": m_info["photo_name"],
                "gt_int5": m_info["gt_int5"],
                "gt_dec3": m_info["gt_dec3"],
                "gt_full": m_info["gt_full"],
                "has_dec": int(m_info["has_dec"]),
                "det_iou": round(tol_te_ious[i], 5),
                "oracle_pred": op_txt,
                "oracle_conf": round(op_cf, 5),
                "oracle_int5_ok": int(op_int == m_info["gt_int5"]),
                "oracle_full_ok": int(op_txt == m_info["gt_full"]),
                "e2e_pred": ep_txt,
                "e2e_int_pred": ep_int,
                "e2e_dec_pred": ep_dec or "",
                "e2e_conf": round(ep_cf, 5),
                "e2e_orient_prob": round(ep_op, 5),
                "e2e_rot180": bool(ep_rt),
                "e2e_auto_accept": int(auto_ok),
                "e2e_int5_ok": int(ep_int == m_info["gt_int5"]),
                "e2e_full_ok": int(ep_txt == m_info["gt_full"]),
            }
        )
    tol_te_out_df = pd.DataFrame(tol_rows_out)
    tol_te_out_df.to_csv(work / "toloka_test_preds_v2.csv", index=False)

    has_dec_df = tol_te_out_df[tol_te_out_df["has_dec"] == 1]
    auto_df = tol_te_out_df[tol_te_out_df["e2e_auto_accept"] == 1]
    toloka_e2e_metrics = {
        "n": len(tol_te_out_df),
        "oracle_int5_EM": tol_te_oracle["int5_EM"],
        "oracle_full8_EM": tol_te_oracle["full8_EM"],
        "e2e_int5_EM": round(float(tol_te_out_df["e2e_int5_ok"].mean()), 4),
        "e2e_full8_EM": round(float(has_dec_df["e2e_full_ok"].mean()), 4) if len(has_dec_df) else 0.0,
        "auto_accept_n": int(len(auto_df)),
        "auto_accept_cov": round(len(auto_df) / len(tol_te_out_df), 4),
        "auto_accept_int5_EM": round(float(auto_df["e2e_int5_ok"].mean()), 4) if len(auto_df) else 0.0,
        "auto_accept_full8_EM": round(float(auto_df[auto_df["has_dec"] == 1]["e2e_full_ok"].mean()), 4) if len(auto_df) else 0.0,
    }
    print("Toloka test v2 E2E:", toloka_e2e_metrics, flush=True)

    # Export ONNX (opset 17, dynamo=False) + verify numerical parity
    det_onnx_path = models_dir / "det_unet_v2_320.onnx"
    rec_onnx_path = models_dir / "rec_crnn_v2_48x256.onnx"

    det_cpu = ResNet18UNet().cpu().eval()
    det_cpu.load_state_dict(torch.load(ckpt_det, map_location="cpu", weights_only=True))
    dummy_det = torch.randn(1, 3, DET_SIZE, DET_SIZE)
    torch.onnx.export(
        det_cpu,
        dummy_det,
        str(det_onnx_path),
        input_names=["image"],
        output_names=["mask_logits"],
        dynamic_axes={"image": {0: "batch"}, "mask_logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    class CRNNOnnxWrapper(nn.Module):
        def __init__(self, base: DualOrientCRNN):
            super().__init__()
            self.base = base

        def forward(self, strip: torch.Tensor):
            main_logits, _, orient_logit = self.base(strip)
            return main_logits, orient_logit

    rec_cpu = DualOrientCRNN(NUM_CLASSES).cpu().eval()
    rec_cpu.load_state_dict(torch.load(ckpt_rec, map_location="cpu", weights_only=True))
    dummy_rec = torch.randn(2, 3, IMG_H, IMG_W)
    torch.onnx.export(
        CRNNOnnxWrapper(rec_cpu),
        dummy_rec,
        str(rec_onnx_path),
        input_names=["strip"],
        output_names=["main_logits", "orient_logit"],
        dynamic_axes={"strip": {0: "batch"}, "main_logits": {1: "batch"}, "orient_logit": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    # PyTorch vs ONNX numerical parity assertions (re-assert eval() after legacy TorchScript export)
    det_cpu.eval()
    rec_cpu.eval()
    det_sess = ort.InferenceSession(str(det_onnx_path), providers=["CPUExecutionProvider"])
    rec_sess = ort.InferenceSession(str(rec_onnx_path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        pt_det = det_cpu(dummy_det).numpy()
        ox_det = det_sess.run(None, {"image": dummy_det.numpy()})[0]
        det_diff = float(np.max(np.abs(pt_det - ox_det)))

        pt_ml, _, pt_ol = rec_cpu(dummy_rec)
        ox_ml, ox_ol = rec_sess.run(None, {"strip": dummy_rec.numpy()})
        rec_ml_diff = float(np.max(np.abs(pt_ml.numpy() - ox_ml)))
        rec_ol_diff = float(np.max(np.abs(pt_ol.numpy() - ox_ol)))

    print(f"ONNX Parity max_abs_diff -> det={det_diff:.2e}, rec_ml={rec_ml_diff:.2e}, rec_ol={rec_ol_diff:.2e}", flush=True)
    assert det_diff < 1e-3 and rec_ml_diff < 1e-3 and rec_ol_diff < 1e-3, "PyTorch vs ONNX parity failed!"

    config_v2 = {
        "version": "2.0.0",
        "seed": SEED,
        "detection": {
            "arch": "ResNet18UNet",
            "ckpt": "best_unet_det_v2.pt",
            "input_size": DET_SIZE,
            "letterbox": True,
            "letterbox_fill": LETTERBOX_FILL,
            "mask_thr": 0.5,
            "pad_w": 1.08,
            "pad_h": 1.18,
            "dryad_test": dryad_det_test_metrics,
            "toloka_test": toloka_det_test_metrics,
        },
        "recognition": {
            "arch": "DualOrientCRNN",
            "ckpt": "best_crnn_v2_multi.pt",
            "img_h": IMG_H,
            "img_w": IMG_W,
            "score_metric": "min_conf",
            "conf_thr": round(conf_thr, 6),
            "orient_thr": 0.9,
            "dryad_val_em": round(float(dry_va_ok.mean()), 4),
            "dryad_test": dryad_rec_test_metrics,
            "toloka_test": toloka_e2e_metrics,
        },
        "business_rules": {
            "max_usage_abs": 200,
            "spike_factor": 3.0,
            "min_spike_abs": 10,
        },
        "normalization": {
            "mean": list(IMAGENET_MEAN_TUPLE),
            "std": list(IMAGENET_STD_TUPLE),
        },
        "ctc": {
            "blank_id": BLANK_ID,
            "chars": CTC_CHARS,
            "digits": "0123456789",
            "time_steps": IMG_W // 4,
        },
        "confidence_tiers": {
            "review_thr": round(conf_thr, 6),
            "high_thr": round(max(conf_thr, high_thr), 6),
        },
        "artifacts": {
            "det_pt": "models/best_unet_det_v2.pt",
            "rec_pt": "models/best_crnn_v2_multi.pt",
            "det_onnx": "models/det_unet_v2_320.onnx",
            "rec_onnx": "models/rec_crnn_v2_48x256.onnx",
            "inference_module": "meterread_infer.py",
        },
    }
    (work / "pipeline_config_v2.json").write_text(json.dumps(config_v2, indent=2) + "\n", encoding="utf-8")

    summary = {
        "best_det_epoch": best_det_ep,
        "best_rec_epoch": best_rec_ep,
        "dryad_det_test": dryad_det_test_metrics,
        "toloka_det_test": toloka_det_test_metrics,
        "dryad_rec_test": dryad_rec_test_metrics,
        "toloka_e2e_test": toloka_e2e_metrics,
        "onnx_parity": {"det": det_diff, "rec_ml": rec_ml_diff, "rec_ol": rec_ol_diff},
    }
    (work / "v2_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("=== V2 TRAINING & EXPORT COMPLETE ===", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
