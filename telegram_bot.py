"""Eco Classify AI — Telegram Bot Notifier (Recycling Points, Bin-Full Alerts & Report Uploads)."""
from __future__ import annotations

import json
import threading
import urllib.parse
import urllib.request
import uuid
from typing import Any

import config as cfg
import database as db


class TelegramBot:
    def get_status(self) -> dict[str, Any]:
        tok, cid = cfg.load_telegram_credentials()
        return {"configured": bool(tok and cid), "chat_id": cid, "send_all_detections": cfg.get_bool("TELEGRAM_SEND_ALL_DETECTIONS", True)}

    def send_message_sync(self, html_text: str, event_type: str = "telegram_alert") -> dict[str, Any]:
        tok, cid = cfg.load_telegram_credentials()
        if not tok or not cid:
            return {"ok": False, "message": "Telegram Bot Token or Chat ID not configured."}
        url = f"https://api.telegram.org/bot{tok}/sendMessage"
        payload = urllib.parse.urlencode({"chat_id": cid, "text": html_text, "parse_mode": "HTML", "disable_web_page_preview": "true"}).encode("utf-8")
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=payload, method="POST"), timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                ok = bool(data.get("ok"))
                db.log_system_event(event_type, "TELEGRAM", result="SENT" if ok else "FAILED", details=html_text[:120])
                return {"ok": ok, "message": "Telegram notification sent!" if ok else str(data)}
        except Exception as exc:
            db.log_system_event(event_type, "TELEGRAM", result="ERROR", details=str(exc))
            return {"ok": False, "message": f"Telegram error: {exc}"}

    def send_message_async(self, html_text: str, event_type: str = "telegram_alert") -> None:
        threading.Thread(target=self.send_message_sync, args=(html_text, event_type), daemon=True).start()

    def send_document_sync(self, filename: str, file_bytes: bytes, caption: str = "") -> dict[str, Any]:
        tok, cid = cfg.load_telegram_credentials()
        if not tok or not cid:
            return {"ok": False, "message": "Telegram Bot Token or Chat ID not configured."}
        boundary = f"----EcoClassifyBoundary{uuid.uuid4().hex}"
        parts = [
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"chat_id\"\r\n\r\n{cid}\r\n".encode("utf-8"),
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"caption\"\r\n\r\n{caption}\r\n".encode("utf-8"),
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"document\"; filename=\"{filename}\"\r\nContent-Type: application/octet-stream\r\n\r\n".encode("utf-8") + file_bytes + b"\r\n",
            f"--{boundary}--\r\n".encode("utf-8"),
        ]
        req = urllib.request.Request(f"https://api.telegram.org/bot{tok}/sendDocument", data=b"".join(parts), headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                ok = bool(data.get("ok"))
                db.log_system_event("telegram_report", filename, result="SENT" if ok else "FAILED", details=caption)
                return {"ok": ok, "message": f"Report {filename} sent to Telegram!" if ok else str(data)}
        except Exception as exc:
            return {"ok": False, "message": f"Telegram upload error: {exc}"}

    def notify_detection_points(self, det: dict[str, Any], user_info: dict[str, Any] | None) -> None:
        st = self.get_status()
        if not st["configured"] or not st["send_all_detections"]: return
        cat = det.get("final_category", "Unknown")
        conf = float(det.get("confidence", 0.0)) * 100.0
        pts = int(det.get("points", 0))
        u_line = f"\n🏆 <b>+{pts} Points</b> -> <b>{user_info['name']}</b> (Total: <b>{user_info['total_points']} pts</b>, Rank #{user_info.get('rank', '-')})" if (user_info and pts > 0) else ""
        msg = f"♻️ <b>ECO CLASSIFY AI — WASTE SORTED</b>\nMaterial: <b>{cat}</b> ({conf:.1f}% via {det.get('engine', 'AI')})\nDecision: <b>{det.get('decision')}</b> -> {det.get('route_action')}{u_line}"
        self.send_message_async(msg, event_type="telegram_points")

    def notify_bin_full(self, bin_key: str, uinfo: dict[str, Any]) -> None:
        if not self.get_status()["configured"]: return
        msg = f"🚨 <b>ECO CLASSIFY AI — BIN CAPACITY ALERT</b>\nBin: <b>{uinfo.get('bin', bin_key)}</b>\nDistance: <b>{uinfo.get('distance_cm')} cm</b> (Fill: <b>{uinfo.get('fill_pct')}%</b>)\nMode: {'SIMULATED DATA' if uinfo.get('is_simulated') else 'LIVE HARDWARE'}"
        self.send_message_async(msg, event_type="telegram_bin_full")
