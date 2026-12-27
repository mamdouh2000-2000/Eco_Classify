"""Eco Classify AI — Persistent SQLite Database (Detections, Telemetry, Leaderboard, Voice & Events)."""
from __future__ import annotations

import json
import logging
import shutil
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import config as cfg

logger = logging.getLogger("eco_classify.db")
_DB_LOCK = threading.RLock()


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(cfg.DB_PATH), timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def _recover_corrupt_db() -> None:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for suf in ("", "-wal", "-shm", "-journal"):
        p = Path(str(cfg.DB_PATH) + suf)
        if p.exists():
            bak = Path(f"{p}.corrupt_{stamp}")
            try:
                shutil.move(str(p), str(bak))
                logger.warning("Moved corrupt SQLite file %s -> %s", p, bak)
            except Exception as exc:
                logger.error("Failed moving corrupt DB %s: %s", p, exc)


def init_db() -> None:
    with _DB_LOCK:
        for attempt in range(2):
            try:
                conn = _connect()
                cur = conn.cursor()
                cur.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS detections (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        source TEXT NOT NULL,
                        engine TEXT NOT NULL,
                        raw_label TEXT,
                        final_category TEXT NOT NULL,
                        confidence REAL NOT NULL,
                        response_ms REAL NOT NULL,
                        decision TEXT NOT NULL,
                        route_action TEXT,
                        servo_id INTEGER,
                        executed INTEGER DEFAULT 0,
                        execution_status TEXT,
                        user_name TEXT DEFAULT 'Eco Guest',
                        points_awarded INTEGER DEFAULT 0,
                        is_simulated INTEGER DEFAULT 0,
                        notes TEXT
                    );

                    CREATE TABLE IF NOT EXISTS sensor_telemetry (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        mode TEXT NOT NULL,
                        ir_triggered INTEGER,
                        inductive_metal INTEGER,
                        us1_cm REAL,
                        us2_cm REAL,
                        us3_cm REAL,
                        us4_cm REAL,
                        motor_state TEXT,
                        motor_speed INTEGER,
                        ai_state_id INTEGER,
                        ai_state_name TEXT,
                        ai_confidence REAL
                    );

                    CREATE TABLE IF NOT EXISTS hardware_commands (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        command TEXT NOT NULL,
                        value TEXT,
                        source TEXT NOT NULL,
                        status TEXT NOT NULL,
                        message TEXT
                    );

                    CREATE TABLE IF NOT EXISTS leaderboard_users (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT UNIQUE NOT NULL,
                        total_points INTEGER DEFAULT 0,
                        items_count INTEGER DEFAULT 0,
                        metal_count INTEGER DEFAULT 0,
                        glass_count INTEGER DEFAULT 0,
                        plastic_count INTEGER DEFAULT 0,
                        paper_count INTEGER DEFAULT 0,
                        created_at TEXT NOT NULL,
                        last_active TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS point_transactions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        user_name TEXT NOT NULL,
                        material TEXT NOT NULL,
                        points INTEGER NOT NULL,
                        reason TEXT
                    );

                    CREATE TABLE IF NOT EXISTS voice_messages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        role TEXT NOT NULL,
                        text TEXT NOT NULL,
                        lang TEXT DEFAULT 'en'
                    );

                    CREATE TABLE IF NOT EXISTS system_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        event_type TEXT NOT NULL,
                        category_or_device TEXT,
                        confidence REAL,
                        response_ms REAL,
                        result TEXT,
                        details TEXT
                    );
                    """
                )
                now = _now_iso()
                cur.execute(
                    "INSERT OR IGNORE INTO leaderboard_users (name, total_points, items_count, created_at, last_active) VALUES ('Eco Guest', 0, 0, ?, ?)",
                    (now, now),
                )
                conn.commit()
                conn.close()
                return
            except sqlite3.DatabaseError as exc:
                logger.error("SQLite init error (attempt %d): %s", attempt + 1, exc)
                if attempt == 0:
                    _recover_corrupt_db()
                else:
                    raise


def log_system_event(event_type: str, category_or_device: str = "", confidence: float | None = None, response_ms: float | None = None, result: str = "OK", details: str = "") -> None:
    with _DB_LOCK:
        try:
            conn = _connect()
            conn.execute(
                "INSERT INTO system_events (timestamp, event_type, category_or_device, confidence, response_ms, result, details) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (_now_iso(), event_type, category_or_device, confidence, response_ms, result, details),
            )
            conn.commit()
            conn.close()
        except sqlite3.DatabaseError:
            _recover_corrupt_db()
            init_db()


def log_detection(source: str, engine: str, raw_label: str, final_category: str, confidence: float, response_ms: float, decision: str, route_action: str = "NO_SORT", servo_id: int | None = None, executed: bool = False, execution_status: str = "REVIEW_ONLY", user_name: str = "Eco Guest", points_awarded: int = 0, is_simulated: bool = False, notes: str = "") -> int:
    with _DB_LOCK:
        conn = _connect()
        cur = conn.cursor()
        ts = _now_iso()
        cur.execute(
            """INSERT INTO detections (
                timestamp, source, engine, raw_label, final_category, confidence,
                response_ms, decision, route_action, servo_id, executed,
                execution_status, user_name, points_awarded, is_simulated, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (ts, source, engine, raw_label, final_category, float(confidence), float(response_ms), decision, route_action, servo_id, int(executed), execution_status, user_name, int(points_awarded), int(is_simulated), notes),
        )
        det_id = int(cur.lastrowid)
        cur.execute(
            "INSERT INTO system_events (timestamp, event_type, category_or_device, confidence, response_ms, result, details) VALUES (?, 'detection_completed', ?, ?, ?, ?, ?)",
            (ts, final_category, float(confidence), float(response_ms), f"{decision} ({execution_status})", notes),
        )
        conn.commit()
        conn.close()
        return det_id


def log_telemetry(snap: dict[str, Any]) -> None:
    with _DB_LOCK:
        try:
            conn = _connect()
            conn.execute(
                """INSERT INTO sensor_telemetry (
                    timestamp, mode, ir_triggered, inductive_metal,
                    us1_cm, us2_cm, us3_cm, us4_cm,
                    motor_state, motor_speed, ai_state_id, ai_state_name, ai_confidence
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    _now_iso(), snap.get("mode", "REAL_HARDWARE"),
                    int(bool(snap.get("ir", {}).get("triggered"))),
                    int(bool(snap.get("inductive", {}).get("metal_detected"))),
                    snap.get("ultrasonics", {}).get("us1", {}).get("distance_cm"),
                    snap.get("ultrasonics", {}).get("us2", {}).get("distance_cm"),
                    snap.get("ultrasonics", {}).get("us3", {}).get("distance_cm"),
                    snap.get("ultrasonics", {}).get("us4", {}).get("distance_cm"),
                    snap.get("motor", {}).get("state", "STOPPED"),
                    int(snap.get("motor", {}).get("speed_percent", 0)),
                    int(snap.get("sensor_ai", {}).get("state_id", 0)),
                    snap.get("sensor_ai", {}).get("state_name", "IDLE_STANDBY"),
                    float(snap.get("sensor_ai", {}).get("confidence", 0.0)),
                ),
            )
            conn.commit()
            conn.close()
        except Exception as exc:
            logger.debug("Telemetry log skipped: %s", exc)


def log_hardware_command(command: str, value: Any, source: str, status: str, message: str) -> None:
    with _DB_LOCK:
        conn = _connect()
        ts = _now_iso()
        conn.execute(
            "INSERT INTO hardware_commands (timestamp, command, value, source, status, message) VALUES (?, ?, ?, ?, ?, ?)",
            (ts, command, json.dumps(value) if not isinstance(value, str) else value, source, status, message),
        )
        conn.execute(
            "INSERT INTO system_events (timestamp, event_type, category_or_device, confidence, response_ms, result, details) VALUES (?, 'hardware_command', ?, NULL, NULL, ?, ?)",
            (ts, command, status, message),
        )
        conn.commit()
        conn.close()


def ensure_user(name: str) -> dict[str, Any]:
    clean = " ".join(str(name or "").split()).strip()[:48] or "Eco Guest"
    now = _now_iso()
    with _DB_LOCK:
        conn = _connect()
        conn.execute("INSERT OR IGNORE INTO leaderboard_users (name, total_points, items_count, created_at, last_active) VALUES (?, 0, 0, ?, ?)", (clean, now, now))
        conn.execute("UPDATE leaderboard_users SET last_active = ? WHERE name = ?", (now, clean))
        row = conn.execute("SELECT * FROM leaderboard_users WHERE name = ?", (clean,)).fetchone()
        conn.commit()
        conn.close()
        return dict(row)


def award_points(user_name: str, material: str, points: int, reason: str = "Recycled item") -> dict[str, Any]:
    clean = " ".join(str(user_name or "").split()).strip()[:48] or "Eco Guest"
    col_map = {"Metal": "metal_count", "Glass": "glass_count", "Plastic": "plastic_count", "Paper": "paper_count"}
    col = col_map.get(material)
    now = _now_iso()
    with _DB_LOCK:
        conn = _connect()
        conn.execute("INSERT OR IGNORE INTO leaderboard_users (name, total_points, items_count, created_at, last_active) VALUES (?, 0, 0, ?, ?)", (clean, now, now))
        if col:
            conn.execute(f"UPDATE leaderboard_users SET total_points = total_points + ?, items_count = items_count + 1, {col} = {col} + 1, last_active = ? WHERE name = ?", (int(points), now, clean))
        else:
            conn.execute("UPDATE leaderboard_users SET total_points = total_points + ?, items_count = items_count + 1, last_active = ? WHERE name = ?", (int(points), now, clean))
        conn.execute("INSERT INTO point_transactions (timestamp, user_name, material, points, reason) VALUES (?, ?, ?, ?, ?)", (now, clean, material, int(points), reason))
        row = conn.execute("SELECT * FROM leaderboard_users WHERE name = ?", (clean,)).fetchone()
        rank_row = conn.execute("SELECT COUNT(*) + 1 AS rk FROM leaderboard_users WHERE total_points > ?", (row["total_points"],)).fetchone()
        conn.commit()
        conn.close()
        out = dict(row)
        out["rank"] = int(rank_row["rk"])
        return out


def get_leaderboard(limit: int = 25) -> dict[str, Any]:
    with _DB_LOCK:
        conn = _connect()
        users = [dict(r) for r in conn.execute("SELECT * FROM leaderboard_users ORDER BY total_points DESC, items_count DESC, name ASC LIMIT ?", (limit,)).fetchall()]
        for idx, u in enumerate(users, 1):
            u["rank"] = idx
            pts = int(u["total_points"])
            u["badge"] = "Platinum Eco Champion" if pts >= 250 else ("Gold Recycler" if pts >= 120 else ("Silver Guardian" if pts >= 50 else "Green Starter"))
        recent_tx = [dict(r) for r in conn.execute("SELECT * FROM point_transactions ORDER BY id DESC LIMIT 20").fetchall()]
        conn.close()
        return {"users": users, "recent_transactions": recent_tx, "point_rules": {k: v["points"] for k, v in cfg.ROUTING_TABLE.items()}}


def log_voice_message(role: str, text: str, lang: str = "en") -> None:
    with _DB_LOCK:
        conn = _connect()
        conn.execute("INSERT INTO voice_messages (timestamp, role, text, lang) VALUES (?, ?, ?, ?)", (_now_iso(), role, str(text or ""), lang))
        conn.commit()
        conn.close()


def get_recent_voice_messages(limit: int = 30) -> list[dict[str, Any]]:
    with _DB_LOCK:
        conn = _connect()
        rows = [dict(r) for r in conn.execute("SELECT * FROM voice_messages ORDER BY id DESC LIMIT ?", (limit,)).fetchall()]
        conn.close()
        rows.reverse()
        return rows


def get_metrics() -> dict[str, Any]:
    with _DB_LOCK:
        conn = _connect()
        tot_det = int(conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0])
        tot_sorted = int(conn.execute("SELECT COUNT(*) FROM detections WHERE executed = 1").fetchone()[0])
        tot_uncertain = int(conn.execute("SELECT COUNT(*) FROM detections WHERE decision = 'UNCERTAIN'").fetchone()[0])
        tot_cmds = int(conn.execute("SELECT COUNT(*) FROM hardware_commands").fetchone()[0])
        tot_tel = int(conn.execute("SELECT COUNT(*) FROM sensor_telemetry").fetchone()[0])
        avg_ms_row = conn.execute("SELECT AVG(response_ms) FROM detections").fetchone()[0]
        by_cat = {c: 0 for c in cfg.FINAL_CATEGORIES}
        by_cat["Unknown"] = 0
        for r in conn.execute("SELECT final_category, COUNT(*) AS c FROM detections GROUP BY final_category").fetchall():
            by_cat[r["final_category"]] = int(r["c"])
        tot_pts = int(conn.execute("SELECT COALESCE(SUM(total_points), 0) FROM leaderboard_users").fetchone()[0])
        conn.close()
        return {
            "total_detections": tot_det, "total_sorted": tot_sorted, "total_uncertain": tot_uncertain,
            "hardware_commands": tot_cmds, "telemetry_samples": tot_tel,
            "avg_response_ms": round(float(avg_ms_row), 1) if avg_ms_row is not None else None,
            "by_category": by_cat, "total_points_awarded": tot_pts,
        }


def get_events(limit: int = 120, event_type: str = "") -> list[dict[str, Any]]:
    with _DB_LOCK:
        conn = _connect()
        if event_type:
            rows = conn.execute("SELECT * FROM system_events WHERE event_type = ? ORDER BY id DESC LIMIT ?", (event_type, limit)).fetchall()
        else:
            rows = conn.execute("SELECT * FROM system_events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        conn.close()
        return [dict(r) for r in rows]


def get_detections(limit: int = 200) -> list[dict[str, Any]]:
    with _DB_LOCK:
        conn = _connect()
        rows = conn.execute("SELECT * FROM detections ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        conn.close()
        return [dict(r) for r in rows]


def get_telemetry_history(limit: int = 120) -> list[dict[str, Any]]:
    with _DB_LOCK:
        conn = _connect()
        rows = conn.execute("SELECT * FROM sensor_telemetry ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        conn.close()
        res = [dict(r) for r in rows]
        res.reverse()
        return res
