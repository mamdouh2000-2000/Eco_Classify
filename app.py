"""Eco Classify AI — Unified Raspberry Pi 4 FastAPI + WebSocket Industrial AI Platform."""
from __future__ import annotations

import asyncio
import csv
import json
import logging
import socket
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

import config as cfg
import database as db
import reports_exporter
from camera_manager import PiCameraManager
from hardware_controller import HardwareController
from telegram_bot import TelegramBot
from vision_engine import HybridVisionEngine
from voice_assistant import EcoVoiceAssistant

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("eco_classify.app")


def get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80)); ip = s.getsockname()[0]; s.close(); return ip
    except Exception:
        return "127.0.0.1"


def _read_csv_matrix(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"headers": [], "rows": []}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    return {"headers": rows[0], "rows": rows[1:]} if rows else {"headers": [], "rows": []}


def load_all_ai_reports() -> dict[str, Any]:
    s_dir = cfg.SENSOR_REPORTS_DIR
    s_sum = json.loads((s_dir / "metrics_summary.json").read_text(encoding="utf-8")) if (s_dir / "metrics_summary.json").exists() else {}
    s_imgs = [{"name": p.name, "url": f"./reports/sensors/{p.name}", "title": p.stem.replace("_", " ").title()} for p in sorted(s_dir.glob("*.png"))]

    v_dir = cfg.VISION_REPORTS_DIR
    v_sum = json.loads((v_dir / "vision_metrics.json").read_text(encoding="utf-8")) if (v_dir / "vision_metrics.json").exists() else {}
    v_cm = _read_csv_matrix(v_dir / "confusion_matrix_vision.csv")
    v_imgs = [{"name": p.name, "url": f"./reports/vision/{p.name}", "title": p.stem.replace("_", " ").title()} for p in sorted(v_dir.glob("*.png"))]
    v_files = [{"name": p.name, "url": f"./reports/vision/{p.name}"} for p in sorted(list(v_dir.glob("*.csv")) + list(v_dir.glob("*.xlsx")))]

    return {
        "sensors": {"summary": s_sum, "cm": _read_csv_matrix(s_dir / "confusion_matrix_sensors.csv"), "cr": _read_csv_matrix(s_dir / "classification_report_sensors.csv"), "images": s_imgs},
        "vision": {"summary": v_sum, "cm": v_cm, "images": v_imgs, "files": v_files, "baseline_reported": cfg.REPORTED_BASELINE_METRICS},
    }


class EcoPlatformContext:
    def __init__(self):
        db.init_db()
        self.hw = HardwareController()
        self.camera = PiCameraManager()
        self.vision = HybridVisionEngine()
        self.telegram = TelegramBot()
        self.voice = EcoVoiceAssistant(self)
        self.active_user = "Eco Guest"
        self.last_ui_action = {"seq": 0, "action": ""}
        self.ws_clients: set[WebSocket] = set()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.stop_event = asyncio.Event()
        self._bg_tasks: list[asyncio.Task] = []
        self.hw.on_bin_full_alert = self._on_bin_full
        self.hw.on_ir_trigger = self._on_ir_object_detected

    def emit_ui_action(self, action: str) -> dict[str, Any]:
        self.last_ui_action = {"seq": int(self.last_ui_action["seq"]) + 1, "action": action}
        self.broadcast_threadsafe({"type": "ui_action", **self.last_ui_action})
        return self.last_ui_action

    def broadcast_threadsafe(self, payload: dict[str, Any]) -> None:
        if not self.loop or self.loop.is_closed() or not self.ws_clients: return
        asyncio.run_coroutine_threadsafe(self.broadcast(payload), self.loop)

    async def broadcast(self, payload: dict[str, Any]) -> None:
        dead = []; txt = json.dumps(payload, ensure_ascii=False)
        for ws in list(self.ws_clients):
            try: await ws.send_text(txt)
            except Exception: dead.append(ws)
        for ws in dead: self.ws_clients.discard(ws)

    def _on_bin_full(self, bin_key: str, uinfo: dict[str, Any]) -> None:
        db.log_system_event("bin_full_alert", uinfo.get("bin", bin_key), result="FULL", details=f"{uinfo.get('distance_cm')} cm ({uinfo.get('fill_pct')}%)")
        self.telegram.notify_bin_full(bin_key, uinfo)
        self.voice.announce_event(
            f"Attention! {uinfo.get('bin')} reached {uinfo.get('fill_pct')}% ({uinfo.get('distance_cm')} cm). Please empty soon.",
            f"تنبيه! سلة {uinfo.get('bin')} وصلت لـ {uinfo.get('fill_pct')}% ({uinfo.get('distance_cm')} سم) ومحتاجة تتفضى.",
        )
        self.broadcast_threadsafe({"type": "toast", "message": f"🚨 {uinfo.get('bin')} FULL ({uinfo.get('distance_cm')} cm)!"})

    def _on_ir_object_detected(self) -> None:
        db.log_system_event("ir_triggered", "IR_GPIO23", result="DETECTED", details="Object detected on conveyor belt")
        if self.hw.auto_sort_enabled and self.hw.motor_state != "RUNNING":
            self.hw.start_conveyor(source="ir_auto")

    def process_detection_result(self, res: dict[str, Any], user_name: str | None = None) -> dict[str, Any]:
        uname = (user_name or self.active_user or "Eco Guest").strip()
        self.active_user = uname
        cat, decision = res["final_category"], res["decision"]
        self.hw.set_latest_vision_signal(cat, res["confidence"])

        executed, exec_status, exec_msg = False, "REVIEW_ONLY", "Recorded for review (AUTO_SORT_ENABLED=false)."
        if decision == "APPROVED_FOR_SORT":
            if self.hw.auto_sort_enabled:
                ex = self.hw.execute_sort_route(cat, source="auto_vision")
                executed, exec_status, exec_msg = bool(ex.get("ok")), ex.get("status", "UNKNOWN"), ex.get("message", "")
            else:
                exec_status = "APPROVED_AWAITING_AUTO_SORT"
        elif decision == "EMPTY_BELT":
            exec_status = "BELT_EMPTY_STANDBY"
            if self.hw.motor_state == "RUNNING":
                self.hw.stop_conveyor(paused=False, source="vision_empty_belt")
                exec_msg = "Belt confirmed empty by Gemini Vision — conveyor entered power-saving standby."
        else:
            exec_status = decision

        pts = int(res.get("points", 0))
        user_info = db.award_points(uname, cat, pts, reason=f"Sorted {cat} ({res['confidence']*100:.1f}%)") if (pts > 0 and cat in cfg.FINAL_CATEGORIES) else None
        det_id = db.log_detection(res["source"], res["engine"], res["raw_label"], cat, res["confidence"], res["response_ms"], decision, res["route_action"], res["servo_id"], executed, exec_status, uname, pts, self.hw.simulation_mode, f"{res.get('notes', '')} {exec_msg}".strip())
        res.update({"detection_id": det_id, "executed": executed, "execution_status": exec_status, "execution_message": exec_msg, "user_info": user_info})

        if decision == "APPROVED_FOR_SORT":
            self.telegram.notify_detection_points(res, user_info)
            if user_info:
                self.voice.announce_event(
                    f"Great job {uname}! {cat} verified ({res['confidence']*100:.0f}%). Added {pts} pts — total {user_info['total_points']} pts!",
                    f"برافو يا {uname}! تم رصد {cat} بنسبة {res['confidence']*100:.0f}% وإضافة {pts} نقطة، رصيدك الآن {user_info['total_points']} نقطة!",
                )
        elif decision == "EMPTY_BELT":
            self.voice.announce_event("Conveyor belt is empty. Power-saving standby activated.", "السير فاضي دلوقتي، دخلنا وضع توفير الطاقة.")

        self.broadcast_threadsafe({"type": "detection", "detection": res, "metrics": db.get_metrics(), "leaderboard": db.get_leaderboard(15)})
        return res

    def get_full_state(self) -> dict[str, Any]:
        return {
            "project": {"name": cfg.PROJECT_NAME, "tagline": cfg.PROJECT_TAGLINE, "version": cfg.APP_VERSION},
            "network": {"ip": get_lan_ip(), "http_port": cfg.HTTP_PORT},
            "hardware": self.hw.get_snapshot(),
            "camera": self.camera.get_status(),
            "model": self.vision.get_model_status(),
            "voice": self.voice.get_status(),
            "telegram": self.telegram.get_status(),
            "metrics": db.get_metrics(),
            "leaderboard": db.get_leaderboard(20),
            "active_user": self.active_user, "last_ui_action": self.last_ui_action,
            "latest_detection": self.vision.latest_result,
            "reported_baseline": cfg.REPORTED_BASELINE_METRICS,
            "routing_table": cfg.ROUTING_TABLE,
            "chat_history": db.get_recent_voice_messages(25),
            "reports": load_all_ai_reports(),
        }

    async def start(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.hw.start(); self.camera.start(); self.vision.load_local_yolo(); self.vision.check_colab_health()
        self._bg_tasks.append(asyncio.create_task(self.voice.run_loop(self.stop_event)))
        self._bg_tasks.append(asyncio.create_task(self._ws_broadcaster()))
        logger.info("Eco Classify AI Ready -> http://%s:%d/", get_lan_ip(), cfg.HTTP_PORT)

    async def _ws_broadcaster(self) -> None:
        while not self.stop_event.is_set():
            if self.ws_clients:
                await self.broadcast({"type": "tick", "hardware": self.hw.get_snapshot(), "camera": self.camera.get_status(), "voice": self.voice.get_status(), "metrics": db.get_metrics()})
            await asyncio.sleep(1.0)

    async def shutdown(self) -> None:
        self.stop_event.set()
        for t in self._bg_tasks: t.cancel()
        await asyncio.gather(*self._bg_tasks, return_exceptions=True)
        self.camera.close(); self.hw.stop()


ctx = EcoPlatformContext()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await ctx.start()
    yield
    await ctx.shutdown()


app = FastAPI(title="Eco Classify AI — Raspberry Pi 4 Smart Waste Sorting", version=cfg.APP_VERSION, lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False, allow_methods=["*"], allow_headers=["*"])
app.mount("/web", StaticFiles(directory=str(cfg.WEB_DIR)), name="web")
app.mount("/assets", StaticFiles(directory=str(cfg.WEB_DIR)), name="assets")
app.mount("/reports", StaticFiles(directory=str(cfg.REPORTS_DIR)), name="reports")


@app.get("/", include_in_schema=False)
async def serve_index():
    return FileResponse(cfg.BASE_DIR / "index.html")


@app.get("/favicon.ico", include_in_schema=False)
async def serve_favicon():
    return FileResponse(cfg.WEB_DIR / "favicon.svg", media_type="image/svg+xml")


@app.get("/api/health")
async def api_health():
    return {"ok": True, "project": cfg.PROJECT_NAME, "version": cfg.APP_VERSION, "uptime_s": ctx.hw.get_snapshot()["uptime_seconds"]}


@app.get("/api/state")
async def api_state():
    return ctx.get_full_state()


@app.get("/api/reports")
async def api_reports():
    return load_all_ai_reports()


@app.get("/api/events")
async def api_events(limit: int = 120, event_type: str = ""):
    return {"events": db.get_events(limit=limit, event_type=event_type), "detections": db.get_detections(limit=100)}


@app.get("/api/leaderboard")
async def api_leaderboard():
    return {"active_user": ctx.active_user, **db.get_leaderboard(25)}


@app.post("/api/leaderboard/user")
async def api_leaderboard_user(body: dict[str, Any]):
    name = str(body.get("name") or "").strip()
    if not name: raise HTTPException(400, "User name is required")
    user = db.ensure_user(name); ctx.active_user = user["name"]
    if body.get("welcome", True):
        ctx.voice.announce_event(f"Welcome {user['name']}! You have {user['total_points']} points.", f"أهلاً يا {user['name']}! رصيدك {user['total_points']} نقطة.")
    return {"ok": True, "active_user": ctx.active_user, "user": user, "leaderboard": db.get_leaderboard(25)}


@app.get("/api/camera/stream.mjpg")
async def api_camera_stream():
    def _gen():
        while ctx.camera.running:
            jpg = ctx.camera.get_latest_jpeg()
            if jpg:
                yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n"
            time.sleep(1.0 / max(5, cfg.STREAM_FPS))
    return StreamingResponse(_gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.post("/api/detect")
async def api_detect(frame: UploadFile = File(...), source: str = Form("browser_or_upload"), mode: str = Form("classify"), user_name: str = Form("")):
    data = await frame.read()
    if not data: raise HTTPException(400, "Empty image frame received")
    res = await asyncio.to_thread(ctx.vision.analyze_image, data, frame.content_type or "image/jpeg", source, bool(ctx.hw.inductive_detected), mode)
    return ctx.process_detection_result(res, user_name=user_name or ctx.active_user)


@app.post("/api/camera/analyze")
async def api_camera_analyze(body: dict[str, Any] | None = None):
    body = body or {}
    jpg = ctx.camera.get_latest_jpeg()
    if not jpg: raise HTTPException(503, "Raspberry Pi camera has no live frame right now. Use Mobile/Browser Camera or Image Upload!")
    res = await asyncio.to_thread(ctx.vision.analyze_image, jpg, "image/jpeg", "pi_camera", bool(ctx.hw.inductive_detected), str(body.get("mode") or "classify"))
    return ctx.process_detection_result(res, user_name=str(body.get("user_name") or ctx.active_user))


@app.post("/api/command")
async def api_command(body: dict[str, Any]):
    cmd, val = str(body.get("command") or "").strip(), body.get("value")
    if cmd == "motor_start": return ctx.hw.start_conveyor(speed=int(val) if val is not None else None, source="dashboard")
    if cmd == "motor_stop": return ctx.hw.stop_conveyor(paused=False, source="dashboard")
    if cmd == "motor_pause": return ctx.hw.stop_conveyor(paused=True, source="dashboard")
    if cmd == "sorter_home": return ctx.hw.home_all_servos(source="dashboard")
    if cmd == "system_stop": return ctx.hw.emergency_stop(source="dashboard")
    if cmd.startswith("servo_") and cmd.endswith("_set"): return ctx.hw.set_servo_angle(int(cmd.split("_")[1]), float(val if val is not None else 90), source="dashboard")
    if cmd.startswith("servo_") and cmd.endswith("_home"): return ctx.hw.set_servo_angle(int(cmd.split("_")[1]), cfg.SERVO_HOME_ANGLE, source="dashboard")
    if cmd == "sort_route": return ctx.hw.execute_sort_route(str(val or "Plastic"), source="dashboard_manual")
    raise HTTPException(400, f"Unknown command: {cmd}")


@app.post("/api/manual_lab")
async def api_manual_lab(body: dict[str, Any]):
    return {"ok": True, "hardware": ctx.hw.apply_manual_lab(body)}


@app.post("/api/simulate")
async def api_simulate(body: dict[str, Any]):
    return {"ok": True, "hardware": ctx.hw.trigger_simulation_scenario(int(body.get("state_id", 0)))}


@app.post("/api/settings")
async def api_settings(body: dict[str, Any]):
    patch = {k: body[k] for k in ("gemini_api_key", "codecraft_api_key", "codecraft_vision_model", "colab_yolo_url", "telegram_bot_token", "telegram_chat_id", "telegram_send_all_detections", "ai_confidence", "sort_min_confidence", "bin_full_threshold_cm", "bin_empty_distance_cm", "lcd_i2c_addr") if k in body and body[k] is not None}
    if patch: cfg.save_runtime_config(patch)
    if "ai_confidence" in body: ctx.vision.ai_confidence = max(0.05, min(0.95, float(body["ai_confidence"])))
    if "sort_min_confidence" in body: ctx.vision.sort_min_confidence = max(0.30, min(0.99, float(body["sort_min_confidence"])))
    if "colab_yolo_url" in body: await asyncio.to_thread(ctx.vision.check_colab_health)
    hw_keys = {k: body[k] for k in ("simulation_mode", "hardware_outputs_enabled", "auto_sort_enabled", "bin_full_threshold_cm", "bin_empty_distance_cm", "servo_3_inverted") if k in body}
    if hw_keys: ctx.hw.apply_manual_lab(hw_keys)
    return {"ok": True, "model": ctx.vision.get_model_status(), "hardware": ctx.hw.get_snapshot(), "telegram": ctx.telegram.get_status()}


@app.post("/api/colab/ping")
async def api_colab_ping():
    info = await asyncio.to_thread(ctx.vision.check_colab_health)
    return {"ok": bool(info.get("online")), "colab": info}


@app.post("/api/voice/chat")
async def api_voice_chat(body: dict[str, Any]):
    text = str(body.get("text") or "").strip()
    if not text: raise HTTPException(400, "Message text is required")
    return await asyncio.to_thread(ctx.voice.chat_text_sync, text)


@app.post("/api/voice/control")
async def api_voice_control(body: dict[str, Any]):
    action = str(body.get("action") or "").lower()
    if action == "wake": ctx.voice.wake()
    elif action == "announcer": ctx.voice.start_announcer()
    elif action == "standby": ctx.voice.standby()
    elif action == "mute": ctx.voice.toggle_mute()
    elif action == "lang": ctx.voice.set_language(str(body.get("lang") or "en"))
    return {"ok": True, "voice": ctx.voice.get_status()}


@app.post("/api/telegram/test")
async def api_telegram_test():
    return await asyncio.to_thread(ctx.telegram.send_message_sync, "✅ <b>Eco Classify AI Connected!</b>\nRaspberry Pi 4 Smart Waste Sorting, Bin Alerts & Leaderboard linked.", "telegram_test")


@app.post("/api/telegram/send_report")
async def api_telegram_send_report(body: dict[str, Any]):
    fmt = str(body.get("format") or "pdf").lower()
    snap = ctx.hw.get_snapshot()
    fname, data = await asyncio.to_thread(reports_exporter.build_excel_bytes if fmt == "excel" else reports_exporter.build_pdf_bytes, snap)
    return await asyncio.to_thread(ctx.telegram.send_document_sync, fname, data, f"Eco Classify AI {fmt.upper()} Report")


@app.get("/api/export/excel")
async def api_export_excel():
    fname, data = await asyncio.to_thread(reports_exporter.build_excel_bytes, ctx.hw.get_snapshot())
    return Response(content=data, media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", headers={"Content-Disposition": f'attachment; filename="{fname}"'})


@app.get("/api/export/pdf")
async def api_export_pdf():
    fname, data = await asyncio.to_thread(reports_exporter.build_pdf_bytes, ctx.hw.get_snapshot())
    return Response(content=data, media_type="application/pdf", headers={"Content-Disposition": f'attachment; filename="{fname}"'})


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    ctx.ws_clients.add(ws)
    try:
        await ws.send_text(json.dumps({"type": "init", "state": ctx.get_full_state()}, ensure_ascii=False))
        while True:
            _ = await ws.receive_text()
    except (WebSocketDisconnect, Exception):
        pass
    finally:
        ctx.ws_clients.discard(ws)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=cfg.HTTP_PORT, reload=False, log_level="info")
