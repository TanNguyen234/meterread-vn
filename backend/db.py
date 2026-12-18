"""SQLite persistence layer for MeterRead-VN field routes, readings, and active learning."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class MeterDatabase:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS routes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    code TEXT NOT NULL UNIQUE,
                    name TEXT NOT NULL,
                    area TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS meters (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    route_id INTEGER NOT NULL REFERENCES routes(id) ON DELETE CASCADE,
                    code TEXT NOT NULL UNIQUE,
                    customer_name TEXT NOT NULL,
                    address TEXT NOT NULL,
                    n_digits INTEGER NOT NULL DEFAULT 5,
                    prev_reading TEXT,
                    history_usages_json TEXT NOT NULL DEFAULT '[]',
                    last_status TEXT NOT NULL DEFAULT 'PENDING',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS readings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    meter_id INTEGER REFERENCES meters(id) ON DELETE SET NULL,
                    route_id INTEGER REFERENCES routes(id) ON DELETE SET NULL,
                    meter_code TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'server_predict',
                    ai_reading TEXT,
                    ai_int_reading TEXT,
                    ai_dec_reading TEXT,
                    human_label TEXT,
                    conf REAL NOT NULL DEFAULT 0.0,
                    orient_prob REAL NOT NULL DEFAULT 0.0,
                    rot180 INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    flags_json TEXT NOT NULL DEFAULT '[]',
                    confidence_tier TEXT NOT NULL DEFAULT 'LOW',
                    char_confs_json TEXT NOT NULL DEFAULT '[]',
                    box_json TEXT,
                    usage INTEGER,
                    image_file TEXT,
                    strip_file TEXT,
                    reviewed INTEGER NOT NULL DEFAULT 0,
                    reviewer_note TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    reviewed_at TEXT
                );
                """
            )

    def list_routes(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT r.id, r.code, r.name, r.area, r.created_at,
                       COUNT(m.id) AS total_meters,
                       SUM(CASE WHEN m.last_status != 'PENDING' THEN 1 ELSE 0 END) AS completed_meters,
                       SUM(CASE WHEN m.last_status = 'REVIEW' THEN 1 ELSE 0 END) AS review_meters
                FROM routes r
                LEFT JOIN meters m ON m.route_id = r.id
                GROUP BY r.id
                ORDER BY r.id
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def list_route_meters(self, route_id: int) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT m.*,
                       (SELECT id FROM readings rd WHERE rd.meter_id = m.id ORDER BY rd.id DESC LIMIT 1) AS latest_reading_id,
                       (SELECT COALESCE(rd.human_label, rd.ai_reading) FROM readings rd WHERE rd.meter_id = m.id ORDER BY rd.id DESC LIMIT 1) AS latest_reading
                FROM meters m
                WHERE m.route_id = ?
                ORDER BY m.id
                """,
                (route_id,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["history_usages"] = json.loads(d.pop("history_usages_json"))
            out.append(d)
        return out

    def get_meter(self, meter_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            r = conn.execute("SELECT * FROM meters WHERE id = ?", (meter_id,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["history_usages"] = json.loads(d.pop("history_usages_json"))
        return d

    def insert_reading(self, payload: dict[str, Any]) -> dict[str, Any]:
        now = utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO readings (
                    meter_id, route_id, meter_code, source, ai_reading, ai_int_reading, ai_dec_reading,
                    human_label, conf, orient_prob, rot180, status, flags_json, confidence_tier,
                    char_confs_json, box_json, usage, image_file, strip_file, reviewed, reviewer_note,
                    created_at, reviewed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload.get("meter_id"),
                    payload.get("route_id"),
                    payload["meter_code"],
                    payload.get("source", "server_predict"),
                    payload.get("ai_reading"),
                    payload.get("ai_int_reading"),
                    payload.get("ai_dec_reading"),
                    payload.get("human_label"),
                    float(payload.get("conf", 0.0)),
                    float(payload.get("orient_prob", 0.0)),
                    int(bool(payload.get("rot180", False))),
                    payload["status"],
                    json.dumps(payload.get("flags", [])),
                    payload.get("confidence_tier", "LOW"),
                    json.dumps(payload.get("char_confs", [])),
                    json.dumps(payload["box"]) if payload.get("box") is not None else None,
                    payload.get("usage"),
                    payload.get("image_file"),
                    payload.get("strip_file"),
                    int(bool(payload.get("reviewed", False))),
                    payload.get("reviewer_note", ""),
                    now,
                    now if payload.get("reviewed") else None,
                ),
            )
            rid = cur.lastrowid
            if payload.get("meter_id") is not None:
                conn.execute(
                    "UPDATE meters SET last_status = ?, updated_at = ? WHERE id = ?",
                    (payload["status"], now, payload["meter_id"]),
                )
        rec = self.get_reading(rid)
        assert rec is not None
        return rec

    def get_reading(self, reading_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            r = conn.execute(
                """
                SELECT rd.*, m.customer_name, m.address, m.prev_reading, m.history_usages_json
                FROM readings rd
                LEFT JOIN meters m ON m.id = rd.meter_id
                WHERE rd.id = ?
                """,
                (reading_id,),
            ).fetchone()
        return self._hydrate_reading(r) if r else None

    def list_readings(
        self,
        status: str | None = None,
        reviewed: bool | None = None,
        route_id: int | None = None,
        source: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        clauses = ["1=1"]
        params: list[Any] = []
        if status:
            clauses.append("rd.status = ?")
            params.append(status)
        if reviewed is not None:
            clauses.append("rd.reviewed = ?")
            params.append(int(reviewed))
        if route_id is not None:
            clauses.append("rd.route_id = ?")
            params.append(route_id)
        if source:
            clauses.append("rd.source = ?")
            params.append(source)
        params.append(limit)
        sql = f"""
            SELECT rd.*, m.customer_name, m.address, m.prev_reading, m.history_usages_json
            FROM readings rd
            LEFT JOIN meters m ON m.id = rd.meter_id
            WHERE {' AND '.join(clauses)}
            ORDER BY rd.id DESC
            LIMIT ?
        """
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._hydrate_reading(r) for r in rows]

    def review_reading(
        self,
        reading_id: int,
        human_label: str | None,
        action: str,
        reviewer_note: str = "",
    ) -> dict[str, Any] | None:
        rec = self.get_reading(reading_id)
        if rec is None:
            return None
        now = utc_now_iso()
        final_label = human_label.strip() if human_label else rec["ai_reading"]
        new_status = "CONFIRMED" if action in ("confirm", "correct") else "FLAGGED"
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE readings
                SET human_label = ?, status = ?, reviewed = 1, reviewer_note = ?, reviewed_at = ?
                WHERE id = ?
                """,
                (final_label, new_status, reviewer_note, now, reading_id),
            )
            if rec.get("meter_id") is not None:
                conn.execute(
                    "UPDATE meters SET last_status = ?, updated_at = ? WHERE id = ?",
                    (new_status, now, rec["meter_id"]),
                )
        return self.get_reading(reading_id)

    def telemetry(self) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM readings").fetchall()
        total = len(rows)
        if total == 0:
            return {
                "total_readings": 0,
                "auto_accept_count": 0,
                "auto_accept_rate": 0.0,
                "pending_review_count": 0,
                "corrected_count": 0,
                "correction_rate": 0.0,
                "anomaly_count": 0,
                "anomaly_rate": 0.0,
                "ondevice_count": 0,
                "flag_counts": {},
            }
        auto_cnt = 0
        pending_rev = 0
        corrected = 0
        anomaly_cnt = 0
        ondevice = 0
        flag_counts: dict[str, int] = {}
        anomaly_flags = {"ABNORMAL_SPIKE", "EXCEEDS_MAX_USAGE", "ZERO_USAGE", "ROLLOVER", "BACKWARD_READING", "MINOR_BACKWARD_1"}

        for r in rows:
            flags = json.loads(r["flags_json"])
            for fl in flags:
                flag_counts[fl] = flag_counts.get(fl, 0) + 1
            if not flags and r["status"] in ("AUTO_ACCEPT", "CONFIRMED"):
                auto_cnt += 1
            if r["status"] == "REVIEW" and not r["reviewed"]:
                pending_rev += 1
            if r["human_label"] and r["ai_reading"] and r["human_label"] != r["ai_reading"]:
                corrected += 1
            if any(fl in anomaly_flags for fl in flags):
                anomaly_cnt += 1
            if r["source"] == "mobile_ondevice":
                ondevice += 1

        return {
            "total_readings": total,
            "auto_accept_count": auto_cnt,
            "auto_accept_rate": round(auto_cnt / total, 4),
            "pending_review_count": pending_rev,
            "corrected_count": corrected,
            "correction_rate": round(corrected / total, 4),
            "anomaly_count": anomaly_cnt,
            "anomaly_rate": round(anomaly_cnt / total, 4),
            "ondevice_count": ondevice,
            "flag_counts": flag_counts,
        }

    def export_rows(self) -> list[dict[str, Any]]:
        return self.list_readings(limit=10000)

    def _hydrate_reading(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["rot180"] = bool(d["rot180"])
        d["reviewed"] = bool(d["reviewed"])
        d["flags"] = json.loads(d.pop("flags_json"))
        d["char_confs"] = json.loads(d.pop("char_confs_json"))
        box_raw = d.pop("box_json")
        d["box"] = json.loads(box_raw) if box_raw else None
        hist_raw = d.pop("history_usages_json", None)
        d["history_usages"] = json.loads(hist_raw) if hist_raw else []
        d["image_url"] = f"/captures/{d['image_file']}" if d.get("image_file") else None
        d["strip_url"] = f"/captures/{d['strip_file']}" if d.get("strip_file") else None
        return d
