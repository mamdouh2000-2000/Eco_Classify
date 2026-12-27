"""Eco Classify AI — 3-Tier Hybrid Computer Vision & Sorting Decision Engine."""
from __future__ import annotations

import base64
import json
import logging
import re
import threading
import time
import urllib.request
from typing import Any

import config as cfg

logger = logging.getLogger("eco_classify.vision")

try:
    from google import genai
    from google.genai import types as genai_types
except Exception:
    genai = genai_types = None

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None


class HybridVisionEngine:
    def __init__(self):
        self.lock = threading.RLock()
        self.local_model = None
        self.local_loaded = False
        self.local_error = ""
        self.colab_online = False
        self.colab_info: dict[str, Any] = {}
        self.ai_confidence = cfg.AI_CONFIDENCE
        self.sort_min_confidence = cfg.SORT_MIN_CONFIDENCE
        self._last_sorted_cat = ""
        self._last_sorted_ts = 0.0
        self.latest_result: dict[str, Any] | None = None

    def load_local_yolo(self) -> bool:
        if self.local_loaded and self.local_model is not None:
            return True
        if not cfg.YOLO_WEIGHTS_PATH.exists():
            self.local_error = f"No local weights at {cfg.YOLO_WEIGHTS_PATH.name} (Colab GPU & Gemini Vision ready!)"
            return False
        if YOLO is None:
            self.local_error = "ultralytics not installed on Pi (use Colab GPU YOLO or Gemini Vision)"
            return False
        try:
            self.local_model = YOLO(str(cfg.YOLO_WEIGHTS_PATH))
            self.local_loaded = True; self.local_error = ""
            return True
        except Exception as exc:
            self.local_error = str(exc); return False

    def check_colab_health(self) -> dict[str, Any]:
        url = cfg.load_colab_url()
        if not url:
            self.colab_online = False
            self.colab_info = {"configured": False, "online": False, "url": ""}
            return self.colab_info
        try:
            req = urllib.request.Request(f"{url}/health", headers={"User-Agent": "EcoClassifyPi4/3.0"})
            with urllib.request.urlopen(req, timeout=4) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                self.colab_online = True
                self.colab_info = {"configured": True, "online": True, "url": url, **data}
                return self.colab_info
        except Exception as exc:
            self.colab_online = False
            self.colab_info = {"configured": True, "online": False, "url": url, "error": str(exc)}
            return self.colab_info

    def get_model_status(self) -> dict[str, Any]:
        cc_key, cc_mod = cfg.load_codecraft_config()
        return {
            "local_weights_found": cfg.YOLO_WEIGHTS_PATH.exists(),
            "local_loaded": self.local_loaded,
            "local_error": self.local_error,
            "colab_url": cfg.load_colab_url(),
            "colab_online": self.colab_online,
            "colab_info": self.colab_info,
            "gemini_vision_ready": bool(cfg.load_api_key()),
            "gemini_vision_model": cfg.GEMINI_VISION_MODEL,
            "codecraft_vision_ready": bool(cc_key and cc_mod),
            "ai_confidence": self.ai_confidence,
            "sort_min_confidence": self.sort_min_confidence,
            "raw_to_final_mapping": cfg.RAW_TO_FINAL_CATEGORY,
            "routing_table": cfg.ROUTING_TABLE,
        }

    def map_label(self, raw_label: str) -> str:
        clean = str(raw_label or "").strip().lower()
        if clean in cfg.RAW_TO_FINAL_CATEGORY:
            return cfg.RAW_TO_FINAL_CATEGORY[clean]
        for key, final_cat in cfg.RAW_TO_FINAL_CATEGORY.items():
            if key in clean:
                return final_cat
        return "Unknown"

    def _call_colab_yolo(self, image_bytes: bytes) -> dict[str, Any] | None:
        url = cfg.load_colab_url()
        if not url:
            return None
        b64 = base64.b64encode(image_bytes).decode("ascii")
        payload = json.dumps({"image_b64": b64, "conf": self.ai_confidence}).encode("utf-8")
        req = urllib.request.Request(f"{url}/detect", data=payload, headers={"Content-Type": "application/json", "User-Agent": "EcoClassifyPi4/3.0"}, method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self.colab_online = True
                norm = []
                for d in (data.get("detections") or []):
                    raw_l = str(d.get("class_name") or d.get("label") or "unknown")
                    norm.append({"class_name": raw_l, "category": self.map_label(raw_l), "confidence": round(float(d.get("confidence", 0.0)), 4), "bbox": d.get("bbox")})
                return {"engine": f"Colab GPU YOLO ({data.get('model', 'YOLO')})", "detections": norm, "response_ms": round(dt_ms, 1)}
        except Exception as exc:
            self.colab_online = False; logger.warning("Colab YOLO failed: %s", exc); return None

    def _call_local_yolo(self, image_bytes: bytes) -> dict[str, Any] | None:
        if not self.load_local_yolo():
            return None
        t0 = time.perf_counter()
        try:
            import numpy as np, cv2
            img = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None: return None
            results = self.local_model.predict(img, conf=self.ai_confidence, verbose=False)
            norm = []
            for r in results:
                for box in r.boxes:
                    raw_l = str(r.names.get(int(box.cls[0]), int(box.cls[0])))
                    norm.append({"class_name": raw_l, "category": self.map_label(raw_l), "confidence": round(float(box.conf[0]), 4), "bbox": [round(float(v), 1) for v in box.xyxy[0].tolist()]})
            return {"engine": "Local Pi Edge YOLO", "detections": norm, "response_ms": round((time.perf_counter() - t0) * 1000.0, 1)}
        except Exception as exc:
            logger.warning("Local YOLO error: %s", exc); return None

    def _parse_vlm_json(self, text: str) -> dict[str, Any]:
        m = re.search(r"\{[\s\S]*\}", text or "")
        if m:
            try: return json.loads(m.group(0))
            except Exception: pass
        return {}

    def _call_gemini_vision(self, image_bytes: bytes, mime: str = "image/jpeg", mode: str = "classify") -> dict[str, Any] | None:
        api_key = cfg.load_api_key()
        if not api_key or genai is None:
            return None
        t0 = time.perf_counter()
        prompt = (
            'Inspect this conveyor belt camera frame. Is there a waste/recyclable item on the conveyor belt right now? Reply ONLY strict JSON: {"belt_has_item": true/false, "category": "Plastic"|"Glass"|"Paper"|"Metal"|"Unknown"|"Empty", "raw_label": "short item name", "confidence": 0.0-1.0, "note": "brief explanation"}'
            if mode == "belt_check" else
            'You are Eco Classify AI industrial waste vision verifier. Classify the primary waste item strictly into Plastic, Glass, Paper (includes cardboard), Metal, or Unknown. Reply ONLY strict JSON: {"belt_has_item": true/false, "category": "Plastic"|"Glass"|"Paper"|"Metal"|"Unknown", "raw_label": "specific object name", "confidence": 0.0-1.0, "note": "brief material reasoning"}'
        )
        try:
            client = genai.Client(api_key=api_key)
            resp = client.models.generate_content(model=cfg.GEMINI_VISION_MODEL, contents=[prompt, genai_types.Part.from_bytes(data=image_bytes, mime_type=mime)])
            dt_ms = (time.perf_counter() - t0) * 1000.0
            parsed = self._parse_vlm_json(getattr(resp, "text", "") or "")
            cat = parsed.get("category", "Unknown")
            if cat not in ("Plastic", "Glass", "Paper", "Metal", "Unknown", "Empty"):
                cat = self.map_label(cat)
            conf = float(parsed.get("confidence", 0.0))
            raw_l = str(parsed.get("raw_label") or cat)
            has_item = bool(parsed.get("belt_has_item", cat not in ("Unknown", "Empty")))
            dets = [] if (not has_item or cat == "Empty") else [{"class_name": raw_l, "category": "Unknown" if cat == "Empty" else cat, "confidence": round(max(0.0, min(1.0, conf)), 4)}]
            return {"engine": f"Gemini Vision ({cfg.GEMINI_VISION_MODEL})", "detections": dets, "belt_has_item": has_item, "note": str(parsed.get("note") or ""), "response_ms": round(dt_ms, 1)}
        except Exception as exc:
            logger.warning("Gemini Vision failed: %s", exc); return None

    def _call_codecraft_vision(self, image_bytes: bytes, mime: str = "image/jpeg") -> dict[str, Any] | None:
        key, model = cfg.load_codecraft_config()
        if not key or not model: return None
        t0 = time.perf_counter()
        data_url = f"data:{mime};base64,{base64.b64encode(image_bytes).decode('ascii')}"
        payload = {"model": model, "messages": [{"role": "user", "content": [{"type": "text", "text": 'Classify waste into Plastic, Glass, Paper, Metal, or Unknown. Reply ONLY JSON: {"belt_has_item":true,"category":"Plastic","raw_label":"bottle","confidence":0.9,"note":"reason"}'}, {"type": "image_url", "image_url": {"url": data_url}}]}], "max_tokens": 120, "temperature": 0.1}
        for base in cfg.CODECRAFT_BASE_URLS:
            try:
                req = urllib.request.Request(f"{base}/chat/completions", data=json.dumps(payload).encode("utf-8"), headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "EcoClassifyPi4/3.0"}, method="POST")
                with urllib.request.urlopen(req, timeout=20) as resp:
                    body = json.loads(resp.read().decode("utf-8", errors="replace"))
                    txt = ((body.get("choices") or [{}])[0].get("message") or {}).get("content", "")
                    parsed = self._parse_vlm_json(str(txt))
                    cat = parsed.get("category", "Unknown")
                    if cat not in cfg.FINAL_CATEGORIES: cat = self.map_label(cat)
                    return {"engine": f"CodeCraft Vision ({model})", "detections": [{"class_name": str(parsed.get("raw_label") or cat), "category": cat, "confidence": round(float(parsed.get("confidence", 0.0)), 4)}], "belt_has_item": bool(parsed.get("belt_has_item", True)), "note": str(parsed.get("note") or ""), "response_ms": round((time.perf_counter() - t0) * 1000.0, 1)}
            except Exception as exc:
                logger.warning("CodeCraft Vision (%s) failed: %s", base, exc)
        return None

    def analyze_image(self, image_bytes: bytes, mime: str = "image/jpeg", source: str = "camera", inductive_metal: bool = False, mode: str = "classify") -> dict[str, Any]:
        t_total = time.perf_counter()
        primary_res = None
        verified_by_gemini = False
        notes: list[str] = []

        if mode != "belt_check":
            primary_res = self._call_colab_yolo(image_bytes)
            if primary_res is None:
                primary_res = self._call_local_yolo(image_bytes)

        best = None
        if primary_res and primary_res.get("detections"):
            best = sorted(primary_res["detections"], key=lambda d: d["confidence"], reverse=True)[0]

        need_vlm = (mode == "belt_check") or (best is None) or (best["confidence"] < self.sort_min_confidence) or (best["category"] == "Unknown")
        if need_vlm:
            vlm_res = self._call_gemini_vision(image_bytes, mime=mime, mode=mode) or self._call_codecraft_vision(image_bytes, mime=mime)
            if vlm_res is not None:
                verified_by_gemini = True
                if vlm_res.get("note"): notes.append(vlm_res["note"])
                if vlm_res.get("detections"):
                    v_best = vlm_res["detections"][0]
                    if best is None or v_best["confidence"] >= best["confidence"]:
                        best = v_best; primary_res = vlm_res
                elif mode == "belt_check":
                    primary_res = vlm_res

        total_ms = round((time.perf_counter() - t_total) * 1000.0, 1)
        engine_used = (primary_res or {}).get("engine", "No Vision Engine Configured")
        if verified_by_gemini and primary_res and "Gemini" not in engine_used:
            engine_used += " + Gemini Vision Verified"

        if best is None:
            decision = "EMPTY_BELT" if mode == "belt_check" else "NO_DETECTION"
            final_cat, raw_label, conf, route_action, servo_id, belt_has_item = "Unknown", "None", 0.0, "NO_SORT", None, False
            notes.append("No recyclable item detected — conveyor can enter power-saving standby.")
        else:
            belt_has_item = True
            final_cat, raw_label, conf = best["category"], best["class_name"], float(best["confidence"])
            if inductive_metal and final_cat != "Metal":
                notes.append("Inductive sensor triggered metal presence — cross-verifying with Vision.")
                if conf < self.sort_min_confidence:
                    final_cat = "Metal"; conf = max(conf, 0.86)
            elif final_cat == "Metal" and not inductive_metal:
                notes.append("Vision verified Metal; virtual inductive fusion active (physical inductive range ~4mm).")

            now_m = time.monotonic()
            is_dup = (final_cat == self._last_sorted_cat) and ((now_m - self._last_sorted_ts) < cfg.DUPLICATE_SORT_COOLDOWN_S)
            if final_cat not in cfg.ROUTING_TABLE:
                decision, route_action, servo_id = "UNCERTAIN", "NO_SORT", None
                notes.append(f"Class '{raw_label}' outside 4 approved streams.")
            elif conf < self.sort_min_confidence:
                decision, route_action, servo_id = "UNCERTAIN", "NO_SORT", None
                notes.append(f"Confidence {conf*100:.1f}% < SORT_MIN_CONFIDENCE ({self.sort_min_confidence*100:.0f}%) — mechanical sort locked.")
            elif is_dup:
                decision, route_action, servo_id = "DUPLICATE_DEBOUNCED", "NO_SORT", None
                notes.append("Duplicate item in frame — anti-repeat cooldown prevented double sort.")
            else:
                route = cfg.ROUTING_TABLE[final_cat]
                decision, route_action, servo_id = "APPROVED_FOR_SORT", route["action"], route["servo_id"]
                self._last_sorted_cat = final_cat; self._last_sorted_ts = now_m

        out = {
            "ok": True, "source": source, "engine": engine_used, "verified_by_gemini": verified_by_gemini,
            "belt_has_item": belt_has_item, "raw_label": raw_label, "final_category": final_cat,
            "confidence": round(conf, 4), "response_ms": total_ms, "response_time_seconds": round(total_ms / 1000.0, 3),
            "decision": decision, "route_action": route_action, "servo_id": servo_id,
            "points": cfg.ROUTING_TABLE[final_cat]["points"] if decision == "APPROVED_FOR_SORT" and final_cat in cfg.ROUTING_TABLE else 0,
            "detections": (primary_res or {}).get("detections", []), "notes": " ".join(notes).strip(),
        }
        with self.lock:
            self.latest_result = out
        return out
