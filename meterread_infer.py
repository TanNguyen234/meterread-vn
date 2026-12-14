from __future__ import annotations
import argparse, json, math
from pathlib import Path
from typing import Any
import cv2
import numpy as np
from PIL import Image, ImageOps

BLANK_ID = 0
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def _sigmoid(val: float) -> float:
    return 1.0 / (1.0 + math.exp(-val)) if val >= 0.0 else math.exp(val) / (1.0 + math.exp(val))

def to_nchw_norm(imgs_u8: np.ndarray, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> np.ndarray:
    m = np.asarray(mean, dtype=np.float32).reshape(1, 3, 1, 1)
    s = np.asarray(std, dtype=np.float32).reshape(1, 3, 1, 1)
    arr = np.transpose(imgs_u8, (0, 3, 1, 2)).astype(np.float32) / 255.0
    return np.ascontiguousarray((arr - m) / s, dtype=np.float32)

def warp_meter_strip(
    rgb: np.ndarray, mask: np.ndarray, out_w: int = 192, out_h: int = 48,
    pad_w: float = 1.08, pad_h: float = 1.18, close_ksize: int = 0,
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
    src = np.stack([
        center - hw * u - hh * v, center + hw * u - hh * v,
        center + hw * u + hh * v, center - hw * u + hh * v,
    ], axis=0).astype(np.float32)
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    mat = cv2.getPerspectiveTransform(src, dst)
    strip = cv2.warpPerspective(rgb, mat, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return strip, src.astype(np.int32)

def greedy_ctc_stats(logits_tbc: np.ndarray):
    z = logits_tbc - np.max(logits_tbc, axis=2, keepdims=True)
    ez = np.exp(z)
    probs = ez / np.sum(ez, axis=2, keepdims=True)
    part = np.partition(probs, -2, axis=2)
    p1_bt = part[:, :, -1].T
    mg_bt = (part[:, :, -1] - part[:, :, -2]).T
    id_bt = np.argmax(probs, axis=2).T
    texts, mean_p, min_p, min_mg, per_char = [], [], [], [], []
    for ids, p1s, mgs in zip(id_bt, p1_bt, mg_bt):
        chars, peaks, pmgs = [], [], []
        prev, best_p, best_m = BLANK_ID, 0.0, 0.0
        for raw_i, p1, mg in zip(ids, p1s, mgs):
            cid = int(raw_i)
            if cid == BLANK_ID:
                if prev != BLANK_ID:
                    peaks.append(best_p); pmgs.append(best_m)
            elif cid == prev:
                best_p = max(best_p, float(p1))
                best_m = max(best_m, float(mg))
            else:
                if prev != BLANK_ID:
                    peaks.append(best_p); pmgs.append(best_m)
                chars.append(str(cid - 1))
                best_p, best_m = float(p1), float(mg)
            prev = cid
        if prev != BLANK_ID:
            peaks.append(best_p); pmgs.append(best_m)
        texts.append("".join(chars))
        mean_p.append(float(np.mean(peaks)) if peaks else 0.0)
        min_p.append(float(np.min(peaks)) if peaks else 0.0)
        min_mg.append(float(np.min(pmgs)) if pmgs else 0.0)
        per_char.append([round(x, 4) for x in peaks])
    return texts, mean_p, min_p, min_mg, per_char

def confidence_tier(score: float, review_thr: float = 0.9847, high_thr: float = 0.9938) -> str:
    if score >= max(review_thr, high_thr):
        return "HIGH"
    return "MEDIUM" if score >= review_thr else "LOW"

def validate_reading(
    pred: str, conf: float, n_digits: int | None = None, prev_reading: str | None = None,
    history_usages: list[int] | None = None, conf_thr: float = 0.9847,
    orient_prob: float = 1.0, orient_thr: float = 0.90, max_usage_abs: int = 200,
    rollover_margin: int | None = None, spike_factor: float = 3.0,
    min_spike_abs: int = 10, detect_ok: bool = True,
) -> dict[str, Any]:
    if not detect_ok:
        return {"reading": None, "conf": round(float(conf), 4), "orient_prob": round(float(orient_prob), 4),
                "usage": None, "status": "REVIEW", "flags": ["NO_METER_DETECTED"]}
    if not isinstance(pred, str) or not pred or not pred.isdigit():
        return {"reading": str(pred), "conf": round(float(conf), 4), "orient_prob": round(float(orient_prob), 4),
                "usage": None, "status": "REVIEW", "flags": ["INVALID_FORMAT"]}
    flags: list[str] = []
    ok_len = (len(pred) == n_digits) if n_digits is not None else (len(pred) in (5, 6))
    if not ok_len:
        flags.append("WRONG_LENGTH")
    if conf < conf_thr:
        flags.append("LOW_CONFIDENCE")
    if orient_prob < orient_thr:
        flags.append("LOW_ORIENT_CONF")
    usage: int | None = None
    if "WRONG_LENGTH" not in flags and prev_reading is not None:
        if not isinstance(prev_reading, str) or not prev_reading.isdigit() or len(prev_reading) != len(pred):
            flags.append("INVALID_PREV_READING")
        else:
            cur_v, prev_v, mod = int(pred), int(prev_reading), 10 ** len(pred)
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
        "reading": pred, "conf": round(float(conf), 4),
        "orient_prob": round(float(orient_prob), 4), "usage": usage,
        "status": "AUTO_ACCEPT" if not flags else "REVIEW", "flags": flags,
    }

class MeterReadONNX:
    def __init__(self, release_dir: str | Path, providers: list[str] | None = None):
        import onnxruntime as ort
        self.root = Path(release_dir)
        self.cfg = json.loads((self.root / "pipeline_config.json").read_text(encoding="utf-8"))
        det_p, rec_p = self.cfg["artifacts"].get("det_onnx"), self.cfg["artifacts"].get("rec_onnx")
        if not det_p or not rec_p:
            raise FileNotFoundError("Thieu duong dan model ONNX trong pipeline_config.json.")
        prov = providers or ["CPUExecutionProvider"]
        self.det_sess = ort.InferenceSession(str(self.root / det_p), providers=prov)
        self.rec_sess = ort.InferenceSession(str(self.root / rec_p), providers=prov)
        self.det_key = self.det_sess.get_inputs()[0].name
        self.rec_key = self.rec_sess.get_inputs()[0].name
        self.mean = tuple(self.cfg["normalization"]["mean"])
        self.std = tuple(self.cfg["normalization"]["std"])

    def predict(
        self, image: str | Path | Image.Image, n_digits: int | None = None,
        prev_reading: str | None = None, history_usages: list[int] | None = None,
        close_ksize: int = 0, fix_exif: bool = True, return_strip: bool = False,
    ) -> dict[str, Any]:
        if isinstance(image, Image.Image):
            im = ImageOps.exif_transpose(image) if fix_exif else image
            rgb_img = im.convert("RGB")
        else:
            with Image.open(image) as raw:
                im = ImageOps.exif_transpose(raw) if fix_exif else raw
                rgb_img = im.convert("RGB")
        orig = np.asarray(rgb_img, dtype=np.uint8).copy()
        dc, rc, bc = self.cfg["detection"], self.cfg["recognition"], self.cfg["business_rules"]
        tiers = self.cfg.get("confidence_tiers", {"review_thr": rc["conf_thr"], "high_thr": 0.9938})
        sz = int(dc["input_size"])
        thr = float(dc["mask_thr"])
        thr_logit = math.log(thr / (1.0 - thr))
        resized = np.asarray(rgb_img.resize((sz, sz), Image.BILINEAR), dtype=np.uint8).copy()
        logits_d = self.det_sess.run(None, {self.det_key: to_nchw_norm(resized[None], self.mean, self.std)})[0]
        strip, box = warp_meter_strip(
            orig, (logits_d[0, 0] >= thr_logit).astype(np.uint8),
            int(rc["img_w"]), int(rc["img_h"]), float(dc["pad_w"]), float(dc["pad_h"]), close_ksize,
        )
        if strip is None or box is None:
            out = validate_reading("", 0.0, conf_thr=float(rc["conf_thr"]), detect_ok=False)
            out.update({"confidence_tier": "LOW", "mean_span_conf": 0.0, "min_margin": 0.0,
                        "char_confs": [], "rot180": False, "box": None})
            if return_strip:
                out["strip_rgb"] = None
            return out
        s0 = to_nchw_norm(strip[None], self.mean, self.std)
        pair = np.ascontiguousarray(np.concatenate([s0, s0[:, :, ::-1, ::-1]], axis=0), dtype=np.float32)
        ml, ol = self.rec_sess.run(None, {self.rec_key: pair})
        o0, o1 = float(ol[0]), float(ol[1])
        flip180 = o1 > o0
        chosen = ml[:, 1:2, :] if flip180 else ml[:, 0:1, :]
        txts, mns, mis, mgs, ccs = greedy_ctc_stats(chosen)
        out = validate_reading(
            txts[0], mis[0], n_digits=n_digits, prev_reading=prev_reading,
            history_usages=history_usages, conf_thr=float(rc["conf_thr"]),
            orient_prob=_sigmoid(abs(o1 - o0)), orient_thr=float(rc["orient_thr"]),
            max_usage_abs=int(bc["max_usage_abs"]), spike_factor=float(bc["spike_factor"]),
            min_spike_abs=int(bc["min_spike_abs"]), detect_ok=True,
        )
        out.update({
            "confidence_tier": confidence_tier(mis[0], float(tiers["review_thr"]), float(tiers["high_thr"])),
            "mean_span_conf": round(mns[0], 4), "min_margin": round(mgs[0], 4),
            "char_confs": ccs[0], "rot180": flip180, "box": box.tolist(),
        })
        if return_strip:
            out["strip_rgb"] = strip[::-1, ::-1].copy() if flip180 else strip
        return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Chay MeterRead-VN ONNX tren 1 anh.")
    ap.add_argument("image")
    ap.add_argument("--release-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--n-digits", type=int, choices=[5, 6], default=None)
    ap.add_argument("--prev", default=None)
    ap.add_argument("--close-ksize", type=int, default=0)
    args = ap.parse_args()
    print(json.dumps(MeterReadONNX(args.release_dir).predict(
        args.image, n_digits=args.n_digits, prev_reading=args.prev, close_ksize=args.close_ksize,
    ), ensure_ascii=False, indent=2))
