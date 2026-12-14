"""Unit and ONNX integration smoke tests for meterread_infer."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from meterread_infer import (
    MeterReadONNX,
    confidence_tier,
    greedy_ctc_stats,
    validate_reading,
    warp_meter_strip,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DET_ONNX = REPO_ROOT / "models" / "det_unet_320.onnx"
REC_ONNX = REPO_ROOT / "models" / "rec_crnn_orient_48x192.onnx"
MODELS_PRESENT = DET_ONNX.is_file() and REC_ONNX.is_file()


def test_confidence_tier():
    assert confidence_tier(0.9950) == "HIGH"
    assert confidence_tier(0.9938) == "HIGH"
    assert confidence_tier(0.9900) == "MEDIUM"
    assert confidence_tier(0.9847) == "MEDIUM"
    assert confidence_tier(0.9800) == "LOW"


def test_greedy_ctc_stats_collapses_repeats_and_blanks():
    # T=6, B=1, C=11 (0=blank, 1='0', 2='1', 3='2')
    logits = np.full((6, 1, 11), -10.0, dtype=np.float32)
    # t=0: '1' (id 2), t=1: '1' (id 2), t=2: blank (0), t=3: '1' (id 2), t=4: '2' (id 3), t=5: blank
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


def test_greedy_ctc_stats_all_blank():
    logits = np.full((5, 1, 11), -10.0, dtype=np.float32)
    logits[:, 0, 0] = 5.0
    texts, mean_p, min_p, min_mg, per_char = greedy_ctc_stats(logits)
    assert texts == [""]
    assert mean_p == [0.0]
    assert min_p == [0.0]
    assert min_mg == [0.0]
    assert per_char == [[]]


def test_validate_reading_auto_accept():
    res = validate_reading("00135", 0.995, prev_reading="00120", history_usages=[12, 14, 15])
    assert res["status"] == "AUTO_ACCEPT"
    assert res["usage"] == 15
    assert res["flags"] == []


def test_validate_reading_detection_and_format_failures():
    no_det = validate_reading("", 0.0, detect_ok=False)
    assert no_det["status"] == "REVIEW"
    assert no_det["reading"] is None
    assert no_det["flags"] == ["NO_METER_DETECTED"]

    bad_fmt = validate_reading("12a45", 0.999)
    assert bad_fmt["status"] == "REVIEW"
    assert bad_fmt["flags"] == ["INVALID_FORMAT"]

    wrong_len = validate_reading("1234", 0.999)
    assert wrong_len["status"] == "REVIEW"
    assert "WRONG_LENGTH" in wrong_len["flags"]

    wrong_explicit = validate_reading("001234", 0.999, n_digits=5)
    assert "WRONG_LENGTH" in wrong_explicit["flags"]


def test_validate_reading_confidence_and_orientation_flags():
    res = validate_reading("00120", 0.95, orient_prob=0.80)
    assert res["status"] == "REVIEW"
    assert "LOW_CONFIDENCE" in res["flags"]
    assert "LOW_ORIENT_CONF" in res["flags"]


def test_validate_reading_business_rules():
    # Invalid prev reading length
    inv_prev = validate_reading("00120", 0.999, prev_reading="0012")
    assert "INVALID_PREV_READING" in inv_prev["flags"]

    # Zero usage when median >= 5.0 and >= 3 history items
    zero_flag = validate_reading("00120", 0.999, prev_reading="00120", history_usages=[10, 12, 11])
    assert zero_flag["usage"] == 0
    assert "ZERO_USAGE" in zero_flag["flags"]

    # Zero usage allowed if median < 5.0
    zero_ok = validate_reading("00120", 0.999, prev_reading="00120", history_usages=[1, 2, 3])
    assert zero_ok["status"] == "AUTO_ACCEPT"

    # Rollover within margin
    roll = validate_reading("00005", 0.999, prev_reading="99990")
    assert roll["usage"] == 15
    assert "ROLLOVER" in roll["flags"]

    # Minor backward by 1
    minor_back = validate_reading("00119", 0.999, prev_reading="00120")
    assert minor_back["usage"] == -1
    assert "MINOR_BACKWARD_1" in minor_back["flags"]

    # Larger backward reading
    back = validate_reading("00100", 0.999, prev_reading="00120")
    assert back["usage"] == -20
    assert "BACKWARD_READING" in back["flags"]

    # Exceeds max usage
    exceeds = validate_reading("00400", 0.999, prev_reading="00100", max_usage_abs=200)
    assert exceeds["usage"] == 300
    assert "EXCEEDS_MAX_USAGE" in exceeds["flags"]

    # Abnormal spike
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
    strip, box = warp_meter_strip(rgb, valid_mask, out_w=192, out_h=48)
    assert strip is not None and box is not None
    assert strip.shape == (48, 192, 3)
    assert box.shape == (4, 2)
    assert box.dtype == np.int32


@pytest.mark.skipif(not MODELS_PRESENT, reason="ONNX weights not present locally")
def test_meterread_onnx_smoke():
    engine = MeterReadONNX(REPO_ROOT)
    assert len(engine.det_sess.get_inputs()) == 1
    assert len(engine.rec_sess.get_inputs()) == 1

    rng = np.random.default_rng(42)
    synth = rng.integers(0, 255, size=(320, 320, 3), dtype=np.uint8)
    res = engine.predict(Image.fromarray(synth), return_strip=True)

    expected_keys = {
        "reading",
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
    assert res["status"] in {"AUTO_ACCEPT", "REVIEW"}
    assert res["confidence_tier"] in {"HIGH", "MEDIUM", "LOW"}
    assert isinstance(res["flags"], list)
    assert isinstance(res["rot180"], bool)
