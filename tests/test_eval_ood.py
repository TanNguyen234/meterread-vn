"""Unit tests for Kaggle OOD evaluation helpers."""
from __future__ import annotations

import numpy as np

from scripts.eval_ood import compute_mask_metrics, edit_distance, parse_ood_value


def test_parse_ood_value():
    assert parse_ood_value("65.475") == ("00065", "475", "00065475")
    assert parse_ood_value("0.0") == ("00000", "000", "00000000")
    assert parse_ood_value("21.86") == ("00021", "860", "00021860")
    assert parse_ood_value("99999.539") == ("99999", "539", "99999539")
    assert parse_ood_value("305.16200000000003") == ("00305", "162", "00305162")


def test_edit_distance():
    assert edit_distance("00065", "00065") == 0
    assert edit_distance("00065", "0006") == 1
    assert edit_distance("", "12345") == 5


def test_compute_mask_metrics():
    a = np.zeros((10, 10), dtype=np.uint8)
    b = np.zeros((10, 10), dtype=np.uint8)
    a[2:6, 2:6] = 1
    b[2:6, 2:6] = 1
    iou, dice = compute_mask_metrics(a, b)
    assert abs(iou - 1.0) < 1e-6
    assert abs(dice - 1.0) < 1e-6

    c = np.zeros((10, 10), dtype=np.uint8)
    c[0:4, 0:4] = 1
    iou0, dice0 = compute_mask_metrics(a, c)
    # overlap is [2:4, 2:4] -> 4 pixels; each 16 -> union 28 -> iou=4/28, dice=8/32=0.25
    assert abs(iou0 - (4.0 / 28.0)) < 1e-5
    assert abs(dice0 - 0.25) < 1e-5
