"""Seed realistic Vietnam water-meter field routes for immediate demo & testing."""
from __future__ import annotations

import json
from backend.db import MeterDatabase, utc_now_iso

DEMO_ROUTES = [
    {
        "code": "R-Q1-NT45",
        "name": "Tuyến 01 — Hẻm 45 Nguyễn Trãi",
        "area": "Quận 1, TP.HCM",
        "meters": [
            {
                "code": "WM-0101",
                "customer_name": "Nguyễn Văn Minh",
                "address": "45/12 Nguyễn Trãi",
                "n_digits": 5,
                "prev_reading": "00405",
                "history_usages": [16, 18, 17, 19],
            },
            {
                "code": "WM-0102",
                "customer_name": "Trần Thị Lan",
                "address": "45/14 Nguyễn Trãi",
                "n_digits": 5,
                "prev_reading": "00295",
                "history_usages": [14, 15, 13, 14],
            },
            {
                "code": "WM-0103",
                "customer_name": "Hộ Kinh Doanh Quán Phở 45",
                "address": "45/18 Nguyễn Trãi (Ca kiểm tra Rollover)",
                "n_digits": 5,
                "prev_reading": "99990",
                "history_usages": [22, 24, 21, 23],
            },
            {
                "code": "WM-0104",
                "customer_name": "Lê Hoàng Phúc",
                "address": "45/22 Nguyễn Trãi (Ca kiểm tra Spike)",
                "n_digits": 5,
                "prev_reading": "00110",
                "history_usages": [8, 9, 10, 9],
            },
            {
                "code": "WM-0105",
                "customer_name": "Nhà Trọ Cô Ba",
                "address": "45/30 Nguyễn Trãi (6 chữ số)",
                "n_digits": 6,
                "prev_reading": "000180",
                "history_usages": [32, 35, 34, 31],
            },
        ],
    },
    {
        "code": "R-AB-B1",
        "name": "Tuyến 02 — Chung cư An Bình (Hầm B1)",
        "area": "Bình Thạnh, TP.HCM",
        "meters": [
            {
                "code": "WM-0201",
                "customer_name": "Căn hộ A1.04",
                "address": "Hộp kỹ thuật B1-01",
                "n_digits": 5,
                "prev_reading": "00105",
                "history_usages": [12, 11, 13, 12],
            },
            {
                "code": "WM-0202",
                "customer_name": "Căn hộ A1.08",
                "address": "Hộp kỹ thuật B1-02 (Ca kiểm tra kẹt số)",
                "n_digits": 5,
                "prev_reading": "00370",
                "history_usages": [14, 15, 16, 15],
            },
            {
                "code": "WM-0203",
                "customer_name": "Căn hộ B2.12",
                "address": "Hộp kỹ thuật B1-03",
                "n_digits": 5,
                "prev_reading": "00438",
                "history_usages": [15, 14, 16, 15],
            },
        ],
    },
]


def seed_if_empty(db: MeterDatabase) -> None:
    if db.list_routes():
        return
    now = utc_now_iso()
    with db._connect() as conn:
        for route in DEMO_ROUTES:
            cur = conn.execute(
                "INSERT INTO routes (code, name, area, created_at) VALUES (?, ?, ?, ?)",
                (route["code"], route["name"], route["area"], now),
            )
            rid = cur.lastrowid
            for m in route["meters"]:
                conn.execute(
                    """
                    INSERT INTO meters (
                        route_id, code, customer_name, address, n_digits,
                        prev_reading, history_usages_json, last_status, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)
                    """,
                    (
                        rid,
                        m["code"],
                        m["customer_name"],
                        m["address"],
                        m["n_digits"],
                        m["prev_reading"],
                        json.dumps(m["history_usages"]),
                        now,
                    ),
                )
