"""Eco Classify AI — Gemini 3.8 Live (Aoede) with PipeWire MT Output, Anti-Echo & Boot Intro."""
from __future__ import annotations

import asyncio, base64, json, queue, random, re, shutil, subprocess, threading, time
from datetime import datetime
from typing import Any
import numpy as np
import config as cfg
import database as db

try:
    import sounddevice as sd
except Exception:
    sd = None

try:
    from google import genai
    from google.genai import types
except Exception:
    genai = types = None

INTRO_STYLES = [
    "an energetic international robotics competition host",
    "a warm futuristic sustainability guide welcoming visitors",
    "a crisp high-tech industrial AI engineer giving a live briefing",
    "an upbeat eco-innovation storyteller inspiring recycling for points",
    "a confident smart-city automation announcer launching a live shift",
    "a friendly presenter greeting judges at STEM Menofia Group 20311",
]


def _resample_pcm16(pcm_bytes: bytes, old_rate: int, new_rate: int) -> bytes:
    if not pcm_bytes or old_rate == new_rate:
        return pcm_bytes
    src = np.frombuffer(pcm_bytes, dtype="<i2")
    if src.size == 0:
        return pcm_bytes
    n = max(1, round(src.size * new_rate / old_rate))
    out = np.interp(np.linspace(0, src.size - 1, n, dtype=np.float32), np.arange(src.size, dtype=np.float32), src.astype(np.float32))
    np.clip(out, -32768, 32767, out=out)
    return out.astype("<i2").tobytes()


def choose_device(kind: str, requested=None):
    if sd is None:
        return None, None
    try:
        devs = sd.query_devices()
        if requested is not None:
            try:
                idx = int(requested) if str(requested).isdigit() else requested
                return idx, sd.query_devices(idx, kind=kind)
            except Exception:
                pass
        ck = "max_input_channels" if kind == "input" else "max_output_channels"
        prefs = ("usb", "web camera", "pipewire", "pulse", "default") if kind == "input" else ("pipewire", "pulse", "default")
        for p in prefs:
            for idx, d in enumerate(devs):
                if int(d[ck]) > 0 and p in d["name"].lower():
                    return idx, d
        idx = sd.default.device[0 if kind == "input" else 1]
        if idx is not None and int(idx) >= 0:
            info = sd.query_devices(int(idx))
            if int(info[ck]) > 0:
                return int(idx), info
    except Exception:
        pass
    return None, None


class PipeWireAudioPlayer:
    def __init__(self, rate: int = cfg.AUDIO_OUT_RATE):
        self.rate = rate
        self.proc: subprocess.Popen | None = None
        self.backend = "none"
        self.q: queue.Queue[bytes | None] = queue.Queue(maxsize=300)
        self.running = False
        self.thread: threading.Thread | None = None
        self.busy_until = 0.0

    def start(self) -> bool:
        cmd = None
        if shutil.which("pw-cat"):
            cmd = ["pw-cat", "--playback", "--raw", "--rate", str(self.rate), "--channels", "1", "--format", "s16", "-"]
            self.backend = "pw-cat (PipeWire -> MT)"
        elif shutil.which("paplay"):
            cmd = ["paplay", "--raw", f"--rate={self.rate}", "--channels=1", "--format=s16le"]
            self.backend = "paplay (PipeWire)"
        if not cmd:
            return False
        try:
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.running = True
            self.thread = threading.Thread(target=self._writer_loop, name="EcoPipeWireSpk", daemon=True)
            self.thread.start()
            return True
        except Exception as exc:
            print(f"[AUDIO WARN] PipeWire failed: {exc}", flush=True)
            self.proc = None
            return False

    def write(self, pcm_bytes: bytes) -> None:
        if not self.running or not pcm_bytes:
            return
        self.busy_until = max(self.busy_until, time.monotonic()) + len(pcm_bytes) / float(self.rate * 2)
        try: self.q.put_nowait(pcm_bytes)
        except queue.Full:
            try: self.q.get_nowait(); self.q.put_nowait(pcm_bytes)
            except Exception: pass

    def flush(self) -> None:
        while not self.q.empty():
            try: self.q.get_nowait()
            except queue.Empty: break
        self.busy_until = 0.0

    def is_speaking(self, tail_s: float = 0.55) -> bool:
        return time.monotonic() < (self.busy_until + tail_s)

    def _writer_loop(self) -> None:
        while self.running:
            try: chunk = self.q.get(timeout=0.25)
            except queue.Empty: continue
            if chunk is None: break
            if self.proc and self.proc.stdin and self.proc.poll() is None:
                try: self.proc.stdin.write(chunk); self.proc.stdin.flush()
                except Exception: break

    def stop(self) -> None:
        self.running = False; self.flush()
        try: self.q.put_nowait(None)
        except Exception: pass
        if self.proc:
            try:
                if self.proc.stdin: self.proc.stdin.close()
                self.proc.terminate(); self.proc.wait(timeout=1.0)
            except Exception: pass
            self.proc = None

class EcoVoiceAssistant:
    def __init__(self, app_ctx: Any):
        self.ctx = app_ctx
        self.mode = "announcer"
        self.status = "STARTING"
        self.lang = "en"
        self.mic_muted = True
        self.sleep_requested = False
        self._intro_played = False
        self.speaker_backend = "PipeWire"
        self.loop: asyncio.AbstractEventLoop | None = None
        self.prompt_queue: asyncio.Queue | None = None
        self.wake_event: asyncio.Event | None = None
        self.done_evt: asyncio.Event | None = None

    def get_status(self) -> dict[str, Any]:
        return {
            "status": self.status, "mode": self.mode, "lang": self.lang,
            "mic_muted": self.mic_muted, "has_api_key": bool(cfg.load_api_key()),
            "voice_name": cfg.GEMINI_VOICE_NAME, "model": cfg.GEMINI_LIVE_MODELS[0],
            "speaker_backend": self.speaker_backend,
        }

    def set_language(self, lang: str) -> None:
        self.lang = "ar" if lang == "ar" else "en"
        if self.status == "LIVE":
            self.push_live_prompt("[LANG] تم التبديل للعربية المصرية. عرّف نفسك بجملة سريعة." if self.lang == "ar" else "[LANG] Switched to English. Briefly greet the user.")
        self.ctx.broadcast_threadsafe({"type": "voice_status", "voice": self.get_status()})

    def start_announcer(self) -> None:
        self.mode = "announcer"; self.sleep_requested = False; self.mic_muted = True
        if self.loop and self.wake_event: self.loop.call_soon_threadsafe(self.wake_event.set)
        self.ctx.broadcast_threadsafe({"type": "voice_status", "voice": self.get_status()})

    def wake(self) -> None:
        self.mode = "live"; self.sleep_requested = False; self.mic_muted = False
        if self.loop and self.wake_event: self.loop.call_soon_threadsafe(self.wake_event.set)
        self.ctx.broadcast_threadsafe({"type": "voice_status", "voice": self.get_status()})

    def standby(self) -> None:
        self.mode = "standby"; self.sleep_requested = True; self.mic_muted = True
        if self.loop and self.done_evt: self.loop.call_soon_threadsafe(self.done_evt.set)
        self.ctx.broadcast_threadsafe({"type": "voice_status", "voice": self.get_status()})

    def toggle_mute(self) -> bool:
        self.mic_muted = not self.mic_muted
        self.mode = "announcer" if self.mic_muted else "live"
        if self.sleep_requested:
            self.sleep_requested = False
            if self.loop and self.wake_event: self.loop.call_soon_threadsafe(self.wake_event.set)
        self.ctx.broadcast_threadsafe({"type": "voice_status", "voice": self.get_status()})
        return self.mic_muted

    def push_live_prompt(self, prompt_text: str) -> None:
        if self.loop and self.prompt_queue and self.status == "LIVE":
            self.loop.call_soon_threadsafe(self.prompt_queue.put_nowait, prompt_text)

    def announce_event(self, text_en: str, text_ar: str) -> None:
        msg = text_ar if self.lang == "ar" else text_en
        if self.status == "LIVE":
            self.push_live_prompt(f"[SYSTEM_EVENT] Announce concisely out loud: {msg}")
        else:
            db.log_voice_message("assistant", msg, self.lang)
            self.ctx.broadcast_threadsafe({"type": "chat_message", "role": "assistant", "text": msg, "timestamp": datetime.now().strftime("%H:%M:%S")})

    def _build_system_prompt(self) -> str:
        lang_desc = "warm, natural Egyptian Arabic" if self.lang == "ar" else "warm, clear, natural English"
        return (
            f"You are Eco Classify AI Voice Assistant (STEM Menofia Group 20311 — Haneen Hossam, Jana Salama, Salma Mohammed). "
            f"Speak in {lang_desc}. You control a Raspberry Pi 4 waste sorting conveyor (DC Gear Motor 0-100%, default 60%) with 4 streams: "
            "Metal (pass-through Bin 04, +25 pts), Glass (Servo 2 CH1, +15 pts), Plastic (Servo 3 CH2 inverted, +10 pts), Paper (Servo 1 CH0, +8 pts). "
            "After verified detection, wait 2s, lock servo gate, run belt. You monitor IR, Inductive, 4 ultrasonic bins (<15cm alert), 10 Edge-AI states, camera, Telegram & Leaderboard. "
            "Never invent metrics; cite live data or 2026 baseline (86.67% AI 26/30, 1.48s avg, 93.33% sort 14/15, 96.67% IoT 29/30)."
        )

    def _execute_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        hw = self.ctx.hw
        if name == "get_system_status":
            return {"hardware": hw.get_snapshot(), "metrics": db.get_metrics(), "active_user": self.ctx.active_user}
        if name == "control_conveyor":
            action = str(args.get("action") or "stop").lower(); speed = args.get("speed")
            if action in ("start", "run", "speed"):
                return hw.start_conveyor(speed=int(speed) if speed is not None else None, source="voice_ai")
            return hw.stop_conveyor(paused=(action == "pause"), source="voice_ai")
        if name == "trigger_sort_route":
            return hw.execute_sort_route(str(args.get("category") or "Plastic").title(), source="voice_ai")
        if name == "set_simulation_state":
            snap = hw.trigger_simulation_scenario(int(args.get("state_id", 0)))
            return {"ok": True, "sensor_ai": snap["sensor_ai"]}
        if name == "get_leaderboard":
            return db.get_leaderboard(limit=10)
        if name == "switch_or_welcome_user":
            uname = str(args.get("name") or "Eco Guest").strip(); self.ctx.active_user = uname
            return {"ok": True, "active_user": db.ensure_user(uname)}
        if name == "notify_telegram":
            return self.ctx.telegram.send_message_sync(f"🤖 <b>Eco Classify AI Voice:</b>\n{args.get('message', '')}", "voice_telegram")
        if name == "control_camera":
            act = str(args.get("action") or "open_mobile").lower(); res = self.ctx.emit_ui_action(act)
            return {"ok": True, "camera_action": act, "seq": res["seq"]}
        if name == "explain_project":
            return {"project": "Eco Classify AI (STEM Menofia Group 20311)", "team": ["Haneen Hossam", "Jana Salama", "Salma Mohammed"], "reported_baseline": cfg.REPORTED_BASELINE_METRICS}
        return {"ok": False, "error": f"Unknown tool {name}"}

    def chat_text_sync(self, user_text: str) -> dict[str, Any]:
        text = str(user_text or "").strip()
        if not text: return {"ok": False, "reply": ""}
        db.log_voice_message("user", text, self.lang)
        print(f"[YOU (CHAT)] {text}", flush=True)
        self.ctx.broadcast_threadsafe({"type": "chat_message", "role": "user", "text": text, "timestamp": datetime.now().strftime("%H:%M:%S")})
        if self.status == "LIVE":
            self.push_live_prompt(text)
            return {"ok": True, "routed_to": "gemini_live", "reply": ""}

        low = text.lower(); tool_notes = []
        if any(k in low for k in ("stop conveyor", "stop motor", "وقف السير", "وقف الموتور", "power saving", "توفير الطاقة")):
            tool_notes.append(self._execute_tool("control_conveyor", {"action": "stop"}).get("message", ""))
        elif any(k in low for k in ("open mobile", "mobile cam", "كاميرا الموبايل", "افتح الموبايل", "صور بالموبايل")):
            self._execute_tool("control_camera", {"action": "open_mobile"}); tool_notes.append("Opened Mobile Camera")
        elif any(k in low for k in ("open camera", "pi cam", "افتح الكاميرا", "شغل الكاميرا")):
            self._execute_tool("control_camera", {"action": "open_pi"}); tool_notes.append("Opened Pi Camera")
        elif any(k in low for k in ("scan now", "analyze", "صور وحلل", "افحص الآن")):
            self._execute_tool("control_camera", {"action": "scan"}); tool_notes.append("Triggered Vision Scan")
        elif any(k in low for k in ("start conveyor", "run conveyor", "شغل السير", "شغل السيستم")):
            m = re.search(r"(\d{1,3})", low)
            tool_notes.append(self._execute_tool("control_conveyor", {"action": "start", "speed": int(m.group(1)) if m else None}).get("message", ""))

        api_key = cfg.load_api_key()
        if api_key and genai is not None:
            try:
                client = genai.Client(api_key=api_key); snap = self.ctx.hw.get_snapshot()
                ctx_json = json.dumps({"mode": snap["mode"], "motor": snap["motor"], "ir": snap["ir"]["state"], "bins": {k: {"bin": v["bin"], "cm": v["distance_cm"], "fill_pct": v["fill_pct"], "full": v["full"]} for k, v in snap["ultrasonics"].items()}, "sensor_ai": snap["sensor_ai"]["display_name"], "metrics": db.get_metrics(), "active_user": self.ctx.active_user, "top_recyclers": db.get_leaderboard(3)["users"], "actions": tool_notes}, ensure_ascii=False)
                prompt_txt = f"{self._build_system_prompt()}\n\nLive Context: {ctx_json}\n\nUser: {text}\nRespond concisely and warmly."
                reply, last_exc = "", None
                for _m in dict.fromkeys(getattr(cfg, "GEMINI_TEXT_MODELS", [cfg.GEMINI_VISION_MODEL, "gemini-3.5-flash-lite"])):
                    try:
                        resp = client.models.generate_content(model=_m, contents=prompt_txt)
                        reply = (getattr(resp, "text", "") or "").strip()
                        if reply: cfg.GEMINI_VISION_MODEL = _m; break
                    except Exception as _e: last_exc = _e
                if not reply and last_exc: raise last_exc
            except Exception as exc:
                reply = f"Status ready. {'; '.join(tool_notes)} (Gemini note: {exc})".strip()
        else:
            snap = self.ctx.hw.get_snapshot()
            reply = f"Eco Classify AI ({snap['mode']}) | Motor: {snap['motor']['state']} ({snap['motor']['speed_percent']}%). Save GEMINI_API_KEY in Settings."

        db.log_voice_message("assistant", reply, self.lang)
        print(f"[ECO AI] {reply}", flush=True)
        self.ctx.broadcast_threadsafe({"type": "chat_message", "role": "assistant", "text": reply, "timestamp": datetime.now().strftime("%H:%M:%S")})
        return {"ok": True, "routed_to": "text_chat", "reply": reply}

    async def run_loop(self, stop_event: asyncio.Event) -> None:
        self.loop = asyncio.get_running_loop(); self.prompt_queue = asyncio.Queue(); self.wake_event = asyncio.Event()
        while not stop_event.is_set():
            api_key = cfg.load_api_key()
            if not api_key or genai is None:
                self.status = "WAITING_API_KEY"; await asyncio.sleep(4.0); continue
            if self.sleep_requested:
                self.status = "STANDBY"; self.wake_event.clear(); await self.wake_event.wait()
                if stop_event.is_set(): break
            await self._run_live_session(api_key)
            if not self.sleep_requested and not stop_event.is_set(): await asyncio.sleep(3.5)

    async def _run_live_session(self, api_key: str) -> None:
        in_id, in_info = choose_device("input")
        in_rate = int(in_info["default_samplerate"]) if in_info else cfg.AUDIO_IN_RATE
        client = genai.Client(api_key=api_key, http_options={"api_version": cfg.GOOGLE_GENAI_API_VERSION})
        tools = [types.Tool(function_declarations=[
            types.FunctionDeclaration(name="get_system_status", description="Get live conveyor, sensors, bins, user and metrics.", parameters=types.Schema(type="OBJECT", properties={})),
            types.FunctionDeclaration(name="control_conveyor", description="Start, stop, pause, or set conveyor speed (0-100%).", parameters=types.Schema(type="OBJECT", properties={"action": types.Schema(type="STRING"), "speed": types.Schema(type="INTEGER")}, required=["action"])),
            types.FunctionDeclaration(name="trigger_sort_route", description="Route Plastic/Glass/Paper/Metal.", parameters=types.Schema(type="OBJECT", properties={"category": types.Schema(type="STRING")}, required=["category"])),
            types.FunctionDeclaration(name="set_simulation_state", description="Trigger 10-state simulation (0-9).", parameters=types.Schema(type="OBJECT", properties={"state_id": types.Schema(type="INTEGER")}, required=["state_id"])),
            types.FunctionDeclaration(name="get_leaderboard", description="Get recycling points leaderboard.", parameters=types.Schema(type="OBJECT", properties={})),
            types.FunctionDeclaration(name="switch_or_welcome_user", description="Welcome or switch active recycler.", parameters=types.Schema(type="OBJECT", properties={"name": types.Schema(type="STRING")}, required=["name"])),
            types.FunctionDeclaration(name="notify_telegram", description="Send operator alert on Telegram.", parameters=types.Schema(type="OBJECT", properties={"message": types.Schema(type="STRING")}, required=["message"])),
            types.FunctionDeclaration(name="control_camera", description="Control camera: open_pi, open_mobile, scan, check_belt, toggle_auto, or close.", parameters=types.Schema(type="OBJECT", properties={"action": types.Schema(type="STRING")}, required=["action"])),
            types.FunctionDeclaration(name="explain_project", description="Get project stages & verified baseline metrics.", parameters=types.Schema(type="OBJECT", properties={})),
        ])]
        live_cfg = {"response_modalities": ["AUDIO"], "input_audio_transcription": {}, "output_audio_transcription": {}, "speech_config": {"voice_config": {"prebuilt_voice_config": {"voice_name": cfg.GEMINI_VOICE_NAME}}}, "system_instruction": self._build_system_prompt(), "tools": tools}

        for model_name in cfg.GEMINI_LIVE_MODELS:
            try:
                self.status = "CONNECTING"; self.ctx.broadcast_threadsafe({"type": "voice_status", "voice": self.get_status()})
                async with client.aio.live.connect(model=model_name, config=live_cfg) as session:
                    self.status = "LIVE"; done_evt = asyncio.Event(); self.done_evt = done_evt
                    mic_q: asyncio.Queue = asyncio.Queue(maxsize=120)
                    pw_player = PipeWireAudioPlayer(rate=cfg.AUDIO_OUT_RATE); use_pw = pw_player.start()
                    out_s = None; spk_q: queue.Queue = queue.Queue(maxsize=260); flush_spk = threading.Event(); spk_state = {"audio": None, "pos": 0, "busy_until": 0.0}
                    if use_pw:
                        self.speaker_backend = pw_player.backend
                    else:
                        out_id, out_info = choose_device("output"); self.speaker_backend = (out_info or {}).get("name", "No Speaker")
                        if sd is not None and out_id is not None:
                            def spk_cb(outdata, frames, ti, st):
                                outdata.fill(0); out = outdata[:, 0]; wr = 0
                                if flush_spk.is_set():
                                    spk_state["audio"] = None; spk_state["pos"] = 0
                                    while not spk_q.empty():
                                        try: spk_q.get_nowait()
                                        except queue.Empty: break
                                    flush_spk.clear()
                                while wr < frames:
                                    cur = spk_state["audio"]; pos = spk_state["pos"]
                                    if cur is None or pos >= len(cur):
                                        try: cur = spk_q.get_nowait()
                                        except queue.Empty: break
                                        spk_state["audio"] = cur; spk_state["pos"] = 0; pos = 0
                                    c = min(frames - wr, len(cur) - pos); out[wr:wr + c] = cur[pos:pos + c]; wr += c; spk_state["pos"] += c
                            out_s = sd.OutputStream(device=out_id, samplerate=cfg.AUDIO_OUT_RATE, channels=1, dtype="int16", blocksize=960, callback=spk_cb); out_s.start()

                    print(f"[VOICE LIVE] Connected -> {model_name} | Speaker={self.speaker_backend} | Mic={'MUTED (Announcer)' if self.mic_muted else 'LIVE'}", flush=True)
                    self.ctx.broadcast_threadsafe({"type": "voice_status", "voice": self.get_status()})
                    if not self._intro_played:
                        self._intro_played = True
                        self.push_live_prompt(f"[STARTUP_INTRO #{random.randint(100,999)}] Introduce Eco Classify AI out loud in 3-4 engaging sentences as {random.choice(INTRO_STYLES)}. Make it completely fresh! Mention hybrid AI vision, 4 sorting streams (Metal pass-through, Plastic, Glass, Paper), conveyor speed, 10-state Edge-AI bin alerts, and points. End by noting the mic is muted in Announcer Mode until Live Talk is unmuted.")

                    def is_speaker_busy() -> bool:
                        return pw_player.is_speaking(tail_s=0.55) if use_pw else (time.monotonic() < spk_state["busy_until"] + 0.55)

                    def mic_cb(indata, frames, ti, st):
                        if self.mic_muted or is_speaker_busy() or self.loop is None or self.loop.is_closed(): return
                        raw = indata[:, 0].copy().astype("<i2", copy=False).tobytes()
                        def _push():
                            if mic_q.full():
                                try: mic_q.get_nowait()
                                except Exception: pass
                            try: mic_q.put_nowait(raw)
                            except Exception: pass
                        try: self.loop.call_soon_threadsafe(_push)
                        except Exception: pass

                    async def send_mic():
                        while not done_evt.is_set():
                            try: raw = await asyncio.wait_for(mic_q.get(), timeout=0.25)
                            except asyncio.TimeoutError: continue
                            if self.mic_muted or is_speaker_busy(): continue
                            try: await session.send_realtime_input(audio=types.Blob(data=_resample_pcm16(raw, in_rate, cfg.AUDIO_IN_RATE), mime_type="audio/pcm;rate=16000"))
                            except Exception: done_evt.set(); break

                    async def send_prompts():
                        while not done_evt.is_set():
                            try: txt = await asyncio.wait_for(self.prompt_queue.get(), timeout=0.35)
                            except asyncio.TimeoutError: continue
                            try: await session.send_realtime_input(text=txt)
                            except Exception: done_evt.set(); break

                    async def recv_loop():
                        try:
                            while not done_evt.is_set():
                                u_buf, a_buf = [], []
                                async for resp in session.receive():
                                    sc = getattr(resp, "server_content", None)
                                    if sc:
                                        if getattr(sc, "interrupted", False):
                                            if use_pw: pw_player.flush()
                                            else: flush_spk.set()
                                        it = getattr(sc, "input_transcription", None)
                                        if it and getattr(it, "text", None):
                                            t = it.text.strip(); u_buf.append(t); print(f"[YOU (MIC)] {t}", flush=True)
                                            self.ctx.broadcast_threadsafe({"type": "chat_message", "role": "user", "text": t, "timestamp": datetime.now().strftime("%H:%M:%S")})
                                        ot = getattr(sc, "output_transcription", None)
                                        if ot and getattr(ot, "text", None):
                                            t = ot.text.strip(); a_buf.append(t); print(f"[ECO AI] {t}", flush=True)
                                            self.ctx.broadcast_threadsafe({"type": "chat_message", "role": "assistant", "text": t, "timestamp": datetime.now().strftime("%H:%M:%S")})
                                        mt = getattr(sc, "model_turn", None)
                                        if mt:
                                            for pt in mt.parts:
                                                inl = getattr(pt, "inline_data", None)
                                                if inl and getattr(inl, "data", None):
                                                    ab = base64.b64decode(inl.data) if isinstance(inl.data, str) else inl.data
                                                    ab = ab[:len(ab) - (len(ab) % 2)]
                                                    if ab:
                                                        if use_pw: pw_player.write(ab)
                                                        else:
                                                            spk_state["busy_until"] = max(spk_state["busy_until"], time.monotonic()) + len(ab) / float(cfg.AUDIO_OUT_RATE * 2)
                                                            try: spk_q.put_nowait(np.frombuffer(ab, dtype="<i2").copy())
                                                            except queue.Full: pass
                                        if getattr(sc, "turn_complete", False):
                                            if u_buf: db.log_voice_message("user", " ".join(u_buf), self.lang)
                                            if a_buf: db.log_voice_message("assistant", " ".join(a_buf), self.lang)
                                            break
                                    tc = getattr(resp, "tool_call", None)
                                    if tc and getattr(tc, "function_calls", None):
                                        await session.send_tool_response(function_responses=[types.FunctionResponse(id=fc.id, name=fc.name, response=self._execute_tool(fc.name, fc.args or {})) for fc in tc.function_calls])
                        except asyncio.CancelledError: raise
                        except Exception: done_evt.set()

                    in_s = None; tasks = [asyncio.create_task(send_prompts()), asyncio.create_task(recv_loop())]
                    try:
                        if sd is not None and in_id is not None:
                            in_s = sd.InputStream(device=in_id, samplerate=in_rate, channels=1, dtype="int16", blocksize=max(1, round(in_rate * (cfg.AUDIO_CHUNK_MS / 1000.0))), callback=mic_cb); in_s.start(); tasks.append(asyncio.create_task(send_mic()))
                        _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                        done_evt.set()
                        for t in pending: t.cancel()
                        await asyncio.gather(*pending, return_exceptions=True)
                    finally:
                        for s in (in_s, out_s):
                            if s:
                                try: s.stop(); s.close()
                                except Exception: pass
                        if use_pw: pw_player.stop()
                    self.done_evt = None
                    try: client.close()
                    except Exception: pass
                    return
            except Exception as exc:
                print(f"[VOICE WARN] {model_name}: {exc}", flush=True)
        try: client.close()
        except Exception: pass
