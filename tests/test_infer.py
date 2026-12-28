"""Unit and ONNX integration smoke tests for meterread_infer (v1 + v2)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from meterread_infer import (
    MeterReadONNX,
    confidence_tier,
    greedy_ctc_stats,
    letterbox_rgb,
    split_reading_parts,
    unletterbox_mask,
    validate_reading,
    warp_meter_strip,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DET_ONNX = REPO_ROOT / "models" / "det_unet_v2_320.onnx"
REC_ONNX = REPO_ROOT / "models" / "rec_crnn_v2_48x256.onnx"
MODELS_PRESENT = DET_ONNX.is_file() and REC_ONNX.is_file()


def test_confidence_tier():
    assert confidence_tier(0.990, 0.95, 0.985) == "HIGH"
    assert confidence_tier(0.985, 0.95, 0.985) == "HIGH"
    assert confidence_tier(0.960, 0.95, 0.985) == "MEDIUM"
    assert confidence_tier(0.950, 0.95, 0.985) == "MEDIUM"
    assert confidence_tier(0.949, 0.95, 0.985) == "LOW"


def test_letterbox_roundtrip_portrait_and_landscape():
    for oh, ow in [(1333, 1000), (1000, 1333)]:
        img = np.zeros((oh, ow, 3), dtype=np.uint8)
        lb, px, py, nw, nh = letterbox_rgb(img, target=320)
        assert lb.shape == (320, 320, 3)
        mask_sq = np.zeros((320, 320), dtype=np.uint8)
        mask_sq[py : py + nh, px : px + nw] = 1
        cropped = unletterbox_mask(mask_sq, oh, ow, target=320)
        assert cropped.shape == (nh, nw)
        assert cropped.min() == 1


def test_greedy_ctc_stats_collapses_repeats_and_blanks():
    logits = np.full((6, 1, 11), -10.0, dtype=np.float32)
    logits[0, 0, 2] = 6.0
    logits[1, 0, 2] = 8.0
    logits[2, 0, 0] = 7.0
    logits[3, 0, 2] = 5.0
    logits[4, 0, 3] = 7.0
    logits[5, 0, 0] = 7.0

    texts, mean_p, min_p, min_mg, per_char = greedy_ctc_stats(logits)
    assert texts == ["112"]
    assert len(per_char[0]) == 3
    assert min_p[0] > 0.99
    assert mean_p[0] >= min_p[0]
    assert min_mg[0] > 0.98


def test_greedy_ctc_stats_12_class_decimal():
    logits = np.full((8, 1, 12), -10.0, dtype=np.float32)
    for t, cid in enumerate([0, 1, 1, 11, 2, 0, 2, 3]):
        logits[t, 0, cid] = 6.0
    texts, _, min_p, _, _ = greedy_ctc_stats(logits, chars="0123456789.")
    assert texts == ["0.112"]
    assert min_p[0] > 0.95


def test_greedy_ctc_stats_all_blank():
    logits = np.full((5, 1, 12), -10.0, dtype=np.float32)
    logits[:, 0, 0] = 5.0
    texts, mean_p, min_p, min_mg, per_char = greedy_ctc_stats(logits, chars="0123456789.")
    assert texts == [""]
    assert mean_p == [0.0]
    assert min_p == [0.0]
    assert min_mg == [0.0]
    assert per_char == [[]]


def test_split_reading_parts():
    assert split_reading_parts("00123") == ("00123", None, True)
    assert split_reading_parts("1234") == ("1234", None, True)
    assert split_reading_parts("00595.8") == ("00595", "8", True)
    assert split_reading_parts("00595.82") == ("00595", "82", True)
    assert split_reading_parts("00595.825") == ("00595", "825", True)
    assert split_reading_parts("00595.8254") == (None, None, False)
    assert split_reading_parts("00595..825") == (None, None, False)
    assert split_reading_parts("") == (None, None, False)


def test_letterbox_unletterbox_160_output():
    oh, ow = 1280, 720
    mask_160 = np.ones((160, 160), dtype=np.uint8)
    cropped = unletterbox_mask(mask_160, oh, ow)
    assert cropped.shape == (160, 90)
    assert cropped.min() == 1


def test_validate_reading_auto_accept_and_decimal():
    res = validate_reading("00135", 0.995, prev_reading="00120", history_usages=[12, 14, 15])
    assert res["status"] == "AUTO_ACCEPT"
    assert res["int_reading"] == "00135"
    assert res["dec_reading"] is None
    assert res["usage"] == 15

    res_dec = validate_reading("00595.825", 0.995, prev_reading="00580.100", history_usages=[14, 15, 16])
    assert res_dec["status"] == "AUTO_ACCEPT"
    assert res_dec["reading"] == "00595.825"
    assert res_dec["int_reading"] == "00595"
    assert res_dec["dec_reading"] == "825"
    assert res_dec["usage"] == 15

    # Variable 1-2 decimal wheels & 4-digit integer meters
    res_1dec = validate_reading("0412.7", 0.995, prev_reading="0400.2", history_usages=[10, 12, 13])
    assert res_1dec["status"] == "AUTO_ACCEPT"
    assert res_1dec["int_reading"] == "0412"
    assert res_1dec["dec_reading"] == "7"
    assert res_1dec["usage"] == 12

    res_2dec = validate_reading("00412.75", 0.995, n_digits=5, n_decimals=2, prev_reading="00400.10")
    assert res_2dec["status"] == "AUTO_ACCEPT"
    assert res_2dec["usage"] == 12

    res_bad_dec_len = validate_reading("00412.7", 0.995, n_digits=5, n_decimals=2, prev_reading="00400.10")
    assert res_bad_dec_len["status"] == "REVIEW"
    assert "WRONG_DECIMAL_LENGTH" in res_bad_dec_len["flags"]


def test_validate_reading_detection_format_and_require_prev():
    no_det = validate_reading("", 0.0, detect_ok=False)
    assert no_det["status"] == "REVIEW"
    assert no_det["reading"] is None
    assert no_det["flags"] == ["NO_METER_DETECTED"]

    bad_fmt = validate_reading("12a45", 0.999)
    assert bad_fmt["status"] == "REVIEW"
    assert bad_fmt["flags"] == ["INVALID_FORMAT"]

    bad_dec = validate_reading("00123.4567", 0.999)
    assert bad_dec["status"] == "REVIEW"
    assert bad_dec["flags"] == ["INVALID_FORMAT"]

    wrong_len = validate_reading("123", 0.999)
    assert "WRONG_LENGTH" in wrong_len["flags"]

    req_prev = validate_reading("00135.120", 0.999, require_prev=True)
    assert req_prev["status"] == "REVIEW"
    assert "NO_PREV_CONTEXT" in req_prev["flags"]


def test_validate_reading_confidence_and_orientation_flags():
    res = validate_reading("00120", 0.90, conf_thr=0.95, orient_prob=0.80)
    assert res["status"] == "REVIEW"
    assert "LOW_CONFIDENCE" in res["flags"]
    assert "LOW_ORIENT_CONF" in res["flags"]


def test_validate_reading_business_rules():
    inv_prev = validate_reading("00120", 0.999, prev_reading="0012")
    assert "INVALID_PREV_READING" in inv_prev["flags"]

    zero_flag = validate_reading("00120", 0.999, prev_reading="00120", history_usages=[10, 12, 11])
    assert zero_flag["usage"] == 0
    assert "ZERO_USAGE" in zero_flag["flags"]

    zero_ok = validate_reading("00120", 0.999, prev_reading="00120", history_usages=[1, 2, 3])
    assert zero_ok["status"] == "AUTO_ACCEPT"

    roll = validate_reading("00005", 0.999, prev_reading="99990")
    assert roll["usage"] == 15
    assert "ROLLOVER" in roll["flags"]

    minor_back = validate_reading("00119", 0.999, prev_reading="00120")
    assert minor_back["usage"] == -1
    assert "MINOR_BACKWARD_1" in minor_back["flags"]

    back = validate_reading("00100", 0.999, prev_reading="00120")
    assert back["usage"] == -20
    assert "BACKWARD_READING" in back["flags"]

    exceeds = validate_reading("00400", 0.999, prev_reading="00100", max_usage_abs=200)
    assert exceeds["usage"] == 300
    assert "EXCEEDS_MAX_USAGE" in exceeds["flags"]

    spike = validate_reading("00170", 0.999, prev_reading="00120", history_usages=[10, 12, 11])
    assert spike["usage"] == 50
    assert "ABNORMAL_SPIKE" in spike["flags"]


def test_warp_meter_strip():
    rgb = np.zeros((240, 320, 3), dtype=np.uint8)
    empty_mask = np.zeros((80, 80), dtype=np.uint8)
    assert warp_meter_strip(rgb, empty_mask) == (None, None)

    tiny_mask = np.zeros((320, 320), dtype=np.uint8)
    tiny_mask[10:12, 10:12] = 1
    assert warp_meter_strip(rgb, tiny_mask) == (None, None)

    valid_mask = np.zeros((320, 320), dtype=np.uint8)
    valid_mask[100:140, 60:260] = 1
    strip, box = warp_meter_strip(rgb, valid_mask, out_w=256, out_h=48)
    assert strip is not None and box is not None
    assert strip.shape == (48, 256, 3)
    assert box.shape == (4, 2)
    assert box.dtype == np.int32


@pytest.mark.skipif(not MODELS_PRESENT, reason="ONNX v2 weights not present locally")
def test_meterread_onnx_smoke():
    engine = MeterReadONNX(REPO_ROOT)
    assert len(engine.det_sess.get_inputs()) == 1
    assert len(engine.rec_sess.get_inputs()) == 1

    rng = np.random.default_rng(42)
    synth = rng.integers(0, 255, size=(480, 360, 3), dtype=np.uint8)
    res = engine.predict(Image.fromarray(synth), return_strip=True, require_prev=True)

    expected_keys = {
        "reading",
        "int_reading",
        "dec_reading",
        "conf",
        "orient_prob",
        "usage",
        "status",
        "flags",
        "confidence_tier",
        "mean_span_conf",
        "min_margin",
        "char_confs",
        "rot180",
        "box",
        "strip_rgb",
    }
    assert expected_keys.issubset(res.keys())
    assert res["status"] == "REVIEW"
    assert res["confidence_tier"] in {"HIGH", "MEDIUM", "LOW"}
    assert isinstance(res["flags"], list)
    assert isinstance(res["rot180"], bool)


@pytest.mark.skipif(
    not (
        (REPO_ROOT / "models" / "det_unet_v2_320_int8.onnx").is_file()
        and (REPO_ROOT / "models" / "rec_crnn_v2_48x256_int8.onnx").is_file()
    ),
    reason="INT8 ONNX weights not present locally",
)
def test_meterread_onnx_int8_smoke():
    engine = MeterReadONNX(REPO_ROOT, use_int8=True)
    rng = np.random.default_rng(7)
    synth = rng.integers(0, 255, size=(360, 480, 3), dtype=np.uint8)
    res = engine.predict(Image.fromarray(synth), return_strip=False)
    assert res["status"] == "REVIEW"
    assert isinstance(res["flags"], list)
