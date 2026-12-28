from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

BLANK_ID = 0
DEFAULT_CHARS = "0123456789"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _sigmoid(val: float) -> float:
    return 1.0 / (1.0 + math.exp(-val)) if val >= 0.0 else math.exp(val) / (1.0 + math.exp(val))


def to_nchw_norm(imgs_u8: np.ndarray, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> np.ndarray:
    m = np.asarray(mean, dtype=np.float32).reshape(1, 3, 1, 1)
    s = np.asarray(std, dtype=np.float32).reshape(1, 3, 1, 1)
    arr = np.transpose(imgs_u8, (0, 3, 1, 2)).astype(np.float32) / 255.0
    return np.ascontiguousarray((arr - m) / s, dtype=np.float32)


def letterbox_params(orig_h: int, orig_w: int, target: int = 320) -> tuple[int, int, int, int, float]:
    """Compute aspect-preserving letterbox padding offsets and scaled dimensions."""
    scale = min(target / float(orig_w), target / float(orig_h))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    pad_x = (target - new_w) // 2
    pad_y = (target - new_h) // 2
    return pad_x, pad_y, new_w, new_h, scale


def letterbox_rgb(
    img_u8: np.ndarray, target: int = 320, fill: int = 114
) -> tuple[np.ndarray, int, int, int, int]:
    """Resize RGB uint8 image with preserved aspect ratio and symmetric padding."""
    oh, ow = img_u8.shape[:2]
    pad_x, pad_y, new_w, new_h, _ = letterbox_params(oh, ow, target)
    interp = cv2.INTER_AREA if (new_w < ow or new_h < oh) else cv2.INTER_LINEAR
    resized = cv2.resize(img_u8, (new_w, new_h), interpolation=interp)
    canvas = np.full((target, target, 3), fill, dtype=np.uint8)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return canvas, pad_x, pad_y, new_w, new_h


def unletterbox_mask(mask_sq: np.ndarray, orig_h: int, orig_w: int, target: int | None = None) -> np.ndarray:
    """Slice away letterbox padding from a square predicted mask (supports 160x160 or 320x320)."""
    t = int(mask_sq.shape[0]) if target is None else int(target)
    pad_x, pad_y, new_w, new_h, _ = letterbox_params(orig_h, orig_w, t)
    return mask_sq[pad_y : pad_y + new_h, pad_x : pad_x + new_w]


def warp_meter_strip(
    rgb: np.ndarray,
    mask: np.ndarray,
    out_w: int = 256,
    out_h: int = 48,
    pad_w: float = 1.08,
    pad_h: float = 1.18,
    close_ksize: int = 0,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    bw = (mask > 0).astype(np.uint8)
    if close_ksize > 1:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (close_ksize, close_ksize))
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k)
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


def greedy_ctc_stats(logits_tbc: np.ndarray, chars: str = DEFAULT_CHARS):
    """Greedy CTC decoding returning texts, mean/min peak probs, margins, and per-char confidences."""
    z = logits_tbc - np.max(logits_tbc, axis=2, keepdims=True)
    ez = np.exp(z)
    probs = ez / np.sum(ez, axis=2, keepdims=True)
    part = np.partition(probs, -2, axis=2)
    p1_bt = part[:, :, -1].T
    mg_bt = (part[:, :, -1] - part[:, :, -2]).T
    id_bt = np.argmax(probs, axis=2).T
    texts, mean_p, min_p, min_mg, per_char = [], [], [], [], []
    for ids, p1s, mgs in zip(id_bt, p1_bt, mg_bt):
        out_chars, peaks, pmgs = [], [], []
        prev, best_p, best_m = BLANK_ID, 0.0, 0.0
        for raw_i, p1, mg in zip(ids, p1s, mgs):
            cid = int(raw_i)
            if cid == BLANK_ID:
                if prev != BLANK_ID:
                    peaks.append(best_p)
                    pmgs.append(best_m)
            elif cid == prev:
                best_p = max(best_p, float(p1))
                best_m = max(best_m, float(mg))
            else:
                if prev != BLANK_ID:
                    peaks.append(best_p)
                    pmgs.append(best_m)
                if 1 <= cid <= len(chars):
                    out_chars.append(chars[cid - 1])
                best_p, best_m = float(p1), float(mg)
            prev = cid
        if prev != BLANK_ID:
            peaks.append(best_p)
            pmgs.append(best_m)
        texts.append("".join(out_chars))
        mean_p.append(float(np.mean(peaks)) if peaks else 0.0)
        min_p.append(float(np.min(peaks)) if peaks else 0.0)
        min_mg.append(float(np.min(pmgs)) if pmgs else 0.0)
        per_char.append([round(x, 4) for x in peaks])
    return texts, mean_p, min_p, min_mg, per_char


def confidence_tier(score: float, review_thr: float = 0.95, high_thr: float = 0.985) -> str:
    if score >= max(review_thr, high_thr):
        return "HIGH"
    return "MEDIUM" if score >= review_thr else "LOW"


def split_reading_parts(pred: str) -> tuple[str | None, str | None, bool]:
    """Parse 'XXXX..XXXXXX' or '<int>.<1..3 red dec>' into (int_reading, dec_reading, format_ok)."""
    if not isinstance(pred, str) or not pred:
        return None, None, False
    if "." not in pred:
        if not pred.isdigit():
            return None, None, False
        return pred, None, True
    parts = pred.split(".")
    if len(parts) != 2:
        return None, None, False
    int_p, dec_p = parts
    if not int_p.isdigit() or not dec_p.isdigit() or not (1 <= len(dec_p) <= 3):
        return None, None, False
    return int_p, dec_p, True


def validate_reading(
    pred: str,
    conf: float,
    n_digits: int | None = None,
    n_decimals: int | None = None,
    prev_reading: str | None = None,
    history_usages: list[int] | None = None,
    conf_thr: float = 0.95,
    orient_prob: float = 1.0,
    orient_thr: float = 0.90,
    max_usage_abs: int = 200,
    rollover_margin: int | None = None,
    spike_factor: float = 3.0,
    min_spike_abs: int = 10,
    detect_ok: bool = True,
    require_prev: bool = False,
) -> dict[str, Any]:
    if not detect_ok:
        return {
            "reading": None,
            "int_reading": None,
            "dec_reading": None,
            "conf": round(float(conf), 4),
            "orient_prob": round(float(orient_prob), 4),
            "usage": None,
            "status": "REVIEW",
            "flags": ["NO_METER_DETECTED"],
        }

    int_part, dec_part, fmt_ok = split_reading_parts(pred)
    if not fmt_ok or int_part is None:
        return {
            "reading": str(pred),
            "int_reading": None,
            "dec_reading": None,
            "conf": round(float(conf), 4),
            "orient_prob": round(float(orient_prob), 4),
            "usage": None,
            "status": "REVIEW",
            "flags": ["INVALID_FORMAT"],
        }

    flags: list[str] = []
    ok_len = (len(int_part) == n_digits) if n_digits is not None else (4 <= len(int_part) <= 6)
    if not ok_len:
        flags.append("WRONG_LENGTH")
    if n_decimals is not None and len(dec_part or "") != n_decimals:
        flags.append("WRONG_DECIMAL_LENGTH")
    if conf < conf_thr:
        flags.append("LOW_CONFIDENCE")
    if orient_prob < orient_thr:
        flags.append("LOW_ORIENT_CONF")

    usage: int | None = None
    if prev_reading is None:
        if require_prev:
            flags.append("NO_PREV_CONTEXT")
    elif "WRONG_LENGTH" not in flags:
        prev_int, _, prev_fmt_ok = split_reading_parts(prev_reading)
        if not prev_fmt_ok or prev_int is None or len(prev_int) != len(int_part):
            flags.append("INVALID_PREV_READING")
        else:
            cur_v, prev_v, mod = int(int_part), int(prev_int), 10 ** len(int_part)
            rm = rollover_margin if rollover_margin is not None else min(max_usage_abs, int(0.05 * mod))
            if cur_v >= prev_v:
                usage = cur_v - prev_v
                if usage == 0 and history_usages and len(history_usages) >= 3 and float(np.median(history_usages)) >= 5.0:
                    flags.append("ZERO_USAGE")
            else:
                wrap = (cur_v - prev_v) % mod
                if wrap <= rm:
                    usage = wrap
                    flags.append("ROLLOVER")
                elif prev_v - cur_v == 1:
                    usage = -1
                    flags.append("MINOR_BACKWARD_1")
                else:
                    usage = cur_v - prev_v
                    flags.append("BACKWARD_READING")

    if usage is not None and usage >= 0:
        if usage > max_usage_abs:
            flags.append("EXCEEDS_MAX_USAGE")
        elif history_usages and len(history_usages) >= 3:
            med = float(np.median(history_usages))
            if usage > max(med * spike_factor, med + min_spike_abs):
                flags.append("ABNORMAL_SPIKE")

    return {
        "reading": pred,
        "int_reading": int_part,
        "dec_reading": dec_part,
        "conf": round(float(conf), 4),
        "orient_prob": round(float(orient_prob), 4),
        "usage": usage,
        "status": "AUTO_ACCEPT" if not flags else "REVIEW",
        "flags": flags,
    }


class MeterReadONNX:
    def __init__(
        self,
        release_dir: str | Path,
        providers: list[str] | None = None,
        use_int8: bool = False,
    ):
        import onnxruntime as ort

        self.root = Path(release_dir)
        self.cfg = json.loads((self.root / "pipeline_config.json").read_text(encoding="utf-8"))
        arts = self.cfg["artifacts"]
        det_p = arts.get("det_onnx_int8") if use_int8 else arts.get("det_onnx")
        rec_p = arts.get("rec_onnx_int8") if use_int8 else arts.get("rec_onnx")
        if not det_p or not rec_p:
            raise FileNotFoundError("Missing ONNX model paths in pipeline_config.json.")
        prov = providers or ["CPUExecutionProvider"]
        self.det_sess = ort.InferenceSession(str(self.root / det_p), providers=prov)
        self.rec_sess = ort.InferenceSession(str(self.root / rec_p), providers=prov)
        self.det_key = self.det_sess.get_inputs()[0].name
        self.rec_key = self.rec_sess.get_inputs()[0].name
        self.mean = tuple(self.cfg["normalization"]["mean"])
        self.std = tuple(self.cfg["normalization"]["std"])
        ctc_cfg = self.cfg.get("ctc", {})
        self.ctc_chars = str(ctc_cfg.get("chars") or ctc_cfg.get("digits") or DEFAULT_CHARS)

    def predict(
        self,
        image: str | Path | Image.Image,
        n_digits: int | None = None,
        n_decimals: int | None = None,
        prev_reading: str | None = None,
        history_usages: list[int] | None = None,
        close_ksize: int = 0,
        fix_exif: bool = True,
        return_strip: bool = False,
        require_prev: bool = False,
    ) -> dict[str, Any]:
        if isinstance(image, Image.Image):
            im = ImageOps.exif_transpose(image) if fix_exif else image
            rgb_img = im.convert("RGB")
        else:
            with Image.open(image) as raw:
                im = ImageOps.exif_transpose(raw) if fix_exif else raw
                rgb_img = im.convert("RGB")

        orig = np.asarray(rgb_img, dtype=np.uint8).copy()
        oh, ow = orig.shape[:2]
        dc, rc, bc = self.cfg["detection"], self.cfg["recognition"], self.cfg["business_rules"]
        tiers = self.cfg.get("confidence_tiers", {"review_thr": rc["conf_thr"], "high_thr": 0.985})
        sz = int(dc["input_size"])
        thr = float(dc["mask_thr"])
        thr_logit = math.log(thr / (1.0 - thr))

        if dc.get("letterbox", False):
            det_in, _, _, _, _ = letterbox_rgb(orig, sz, int(dc.get("letterbox_fill", 114)))
        else:
            det_in = np.asarray(rgb_img.resize((sz, sz), Image.BILINEAR), dtype=np.uint8).copy()

        logits_d = self.det_sess.run(None, {self.det_key: to_nchw_norm(det_in[None], self.mean, self.std)})[0]
        pred_mask = (logits_d[0, 0] >= thr_logit).astype(np.uint8)
        if dc.get("letterbox", False):
            pred_mask = unletterbox_mask(pred_mask, oh, ow, int(pred_mask.shape[0]))

        strip, box = warp_meter_strip(
            orig,
            pred_mask,
            int(rc["img_w"]),
            int(rc["img_h"]),
            float(dc["pad_w"]),
            float(dc["pad_h"]),
            close_ksize,
        )
        if strip is None or box is None:
            out = validate_reading(
                "",
                0.0,
                conf_thr=float(rc["conf_thr"]),
                detect_ok=False,
                require_prev=require_prev,
            )
            out.update(
                {
                    "confidence_tier": "LOW",
                    "mean_span_conf": 0.0,
                    "min_margin": 0.0,
                    "char_confs": [],
                    "rot180": False,
                    "box": None,
                }
            )
            if return_strip:
                out["strip_rgb"] = None
            return out

        s0 = to_nchw_norm(strip[None], self.mean, self.std)
        pair = np.ascontiguousarray(np.concatenate([s0, s0[:, :, ::-1, ::-1]], axis=0), dtype=np.float32)
        ml, ol = self.rec_sess.run(None, {self.rec_key: pair})
        o0, o1 = float(ol[0]), float(ol[1])
        flip180 = o1 > o0
        chosen = ml[:, 1:2, :] if flip180 else ml[:, 0:1, :]
        txts, mns, mis, mgs, ccs = greedy_ctc_stats(chosen, chars=self.ctc_chars)
        out = validate_reading(
            txts[0],
            mis[0],
            n_digits=n_digits,
            n_decimals=n_decimals,
            prev_reading=prev_reading,
            history_usages=history_usages,
            conf_thr=float(rc["conf_thr"]),
            orient_prob=_sigmoid(abs(o1 - o0)),
            orient_thr=float(rc["orient_thr"]),
            max_usage_abs=int(bc["max_usage_abs"]),
            spike_factor=float(bc["spike_factor"]),
            min_spike_abs=int(bc["min_spike_abs"]),
            detect_ok=True,
            require_prev=require_prev,
        )
        out.update(
            {
                "confidence_tier": confidence_tier(mis[0], float(tiers["review_thr"]), float(tiers["high_thr"])),
                "mean_span_conf": round(mns[0], 4),
                "min_margin": round(mgs[0], 4),
                "char_confs": ccs[0],
                "rot180": flip180,
                "box": box.tolist(),
            }
        )
        if return_strip:
            out["strip_rgb"] = strip[::-1, ::-1].copy() if flip180 else strip
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run MeterRead-VN ONNX on a single image.")
    ap.add_argument("image")
    ap.add_argument("--release-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--n-digits", type=int, choices=[4, 5, 6], default=None)
    ap.add_argument("--n-decimals", type=int, choices=[0, 1, 2, 3], default=None)
    ap.add_argument("--prev", default=None)
    ap.add_argument("--require-prev", action="store_true")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--close-ksize", type=int, default=0)
    args = ap.parse_args()
    print(
        json.dumps(
            MeterReadONNX(args.release_dir, use_int8=args.int8).predict(
                args.image,
                n_digits=args.n_digits,
                n_decimals=args.n_decimals,
                prev_reading=args.prev,
                close_ksize=args.close_ksize,
                require_prev=args.require_prev,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )
