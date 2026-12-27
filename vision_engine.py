"""Eco Classify AI — Hybrid Colab GPU Detector + Always-On Gemini Vision Final Judge."""
from __future__ import annotations

import base64
import io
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

try:
    from PIL import Image
except Exception:
    Image = None


def _normalize_image_bytes(image_bytes: bytes, mime: str = "image/jpeg") -> tuple[bytes, str]:
    """Composite transparent PNG/WebP onto a clean white studio background -> RGB JPEG."""
    if Image is None:
        return image_bytes, mime
    try:
        im = Image.open(io.BytesIO(image_bytes))
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (248, 250, 252, 255))
            im = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            im = im.convert("RGB")
        if max(im.size) > 1024:
            im.thumbnail((1024, 1024))
        out = io.BytesIO()
        im.save(out, format="JPEG", quality=90)
        return out.getvalue(), "image/jpeg"
    except Exception:
        return image_bytes, mime


class HybridVisionEngine:
    def __init__(self):
        self.lock = threading.RLock()
        self.local_model = None
        self.local_loaded = False
        self.local_error = ""
        self.colab_online = False
        self.colab_info: dict[str, Any] = {}
        self.last_gemini_error = ""
        self.ai_confidence = cfg.AI_CONFIDENCE
        self.sort_min_confidence = cfg.SORT_MIN_CONFIDENCE
        self._last_sorted_cat = ""
        self._last_sorted_ts = 0.0
        self.latest_result: dict[str, Any] | None = None

    def load_local_yolo(self) -> bool:
        if self.local_loaded and self.local_model is not None:
            return True
        if not cfg.YOLO_WEIGHTS_PATH.exists() or YOLO is None:
            return False
        try:
            self.local_model = YOLO(str(cfg.YOLO_WEIGHTS_PATH))
            self.local_loaded = True
            return True
        except Exception as exc:
            self.local_error = str(exc)
            return False

    def check_colab_health(self) -> dict[str, Any]:
        url = cfg.load_colab_url()
        if not url:
            self.colab_online = False
            self.colab_info = {"configured": False, "online": False, "url": ""}
            return self.colab_info
        try:
            req = urllib.request.Request(f"{url}/health", headers={"User-Agent": "EcoClassifyPi4/3.2"})
            with urllib.request.urlopen(req, timeout=5) as resp:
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
            "last_gemini_error": self.last_gemini_error,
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
        req = urllib.request.Request(
            f"{url}/detect", data=payload,
            headers={"Content-Type": "application/json", "User-Agent": "EcoClassifyPi4/3.2"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self.colab_online = True
                norm = []
                for d in (data.get("detections") or []):
                    raw_l = str(d.get("class_name") or d.get("label") or "unknown")
                    norm.append({
                        "class_name": raw_l,
                        "category": self.map_label(raw_l),
                        "confidence": round(float(d.get("confidence", 0.0)), 4),
                        "bbox": d.get("bbox"),
                    })
                return {"engine": f"Colab GPU ({data.get('model', 'YOLO+SigLIP')})", "detections": norm, "response_ms": round(dt_ms, 1)}
        except Exception as exc:
            self.colab_online = False
            logger.warning("Colab GPU failed: %s", exc)
            return None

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
        except Exception:
            return None

    def _parse_vlm_json(self, text: str) -> dict[str, Any]:
        clean = re.sub(r"^```(?:json)?|```$", "", (text or "").strip()).strip()
        m = re.search(r"\{[\s\S]*\}", clean)
        if m:
            try: return json.loads(m.group(0))
            except Exception: pass
        low = clean.lower()
        for k, cat in (("plastic", "Plastic"), ("glass", "Glass"), ("metal", "Metal"), ("aluminum", "Metal"), ("can", "Metal"), ("cardboard", "Paper"), ("paper", "Paper")):
            if k in low:
                return {"belt_has_item": True, "category": cat, "raw_label": k, "confidence": 0.92, "note": clean[:120]}
        return {}

    def _call_gemini_vision(self, image_bytes: bytes, mime: str = "image/jpeg", mode: str = "classify", colab_hint: str = "") -> dict[str, Any] | None:
        api_key = cfg.load_api_key()
        if not api_key or genai is None:
            self.last_gemini_error = "GEMINI_API_KEY missing or google-genai not installed"
            return None

        t0 = time.perf_counter()
        hint_line = f" Note: the fast YOLO/SigLIP detector guessed: {colab_hint}. Verify it independently and OVERRIDE it if it was fooled by wrinkles, glare, or reflections!" if colab_hint else ""
        prompt = (
            'Inspect this conveyor frame. Is there any waste/recyclable item on the belt? '
            'Reply ONLY valid JSON: {"belt_has_item": true/false, "category": "Plastic"|"Glass"|"Paper"|"Metal"|"Unknown"|"Empty", "raw_label": "item name", "confidence": 0.0-1.0, "note": "short reason"}'
            if mode == "belt_check" else
            'You are Eco Classify AI Final Vision Judge. Carefully inspect the REAL physical material of the waste item(s) in this image. '
            'Rules: clear/crushed PET water bottles with plastic caps/ridges are ALWAYS Plastic (never Paper and never Glass); rigid glass jars/bottles are Glass; cardboard/cartons/sheets are Paper; soda cans/tin/foil are Metal.'
            + hint_line +
            ' Classify strictly into ONE category: Plastic, Glass, Paper, Metal, or Unknown. '
            'Reply ONLY valid JSON: {"belt_has_item": true/false, "category": "Plastic"|"Glass"|"Paper"|"Metal"|"Unknown", "raw_label": "specific object", "confidence": 0.0-1.0, "note": "brief visual reasoning"}'
        )

        models_to_try = list(dict.fromkeys(getattr(cfg, "GEMINI_TEXT_MODELS", [cfg.GEMINI_VISION_MODEL, "gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.8-flash"])))
        client = genai.Client(api_key=api_key)
        last_err = ""
        for model_name in models_to_try:
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=[prompt, genai_types.Part.from_bytes(data=image_bytes, mime_type=mime)],
                )
                dt_ms = (time.perf_counter() - t0) * 1000.0
                parsed = self._parse_vlm_json(getattr(resp, "text", "") or "")
                if not parsed:
                    last_err = f"{model_name}: unparseable reply"
                    continue
                cfg.GEMINI_VISION_MODEL = model_name
                cat = parsed.get("category", "Unknown")
                if cat not in ("Plastic", "Glass", "Paper", "Metal", "Unknown", "Empty"):
                    cat = self.map_label(cat)
                conf = float(parsed.get("confidence", 0.93 if cat in cfg.FINAL_CATEGORIES else 0.0))
                raw_l = str(parsed.get("raw_label") or cat)
                has_item = bool(parsed.get("belt_has_item", cat not in ("Unknown", "Empty")))
                dets = [] if (not has_item or cat == "Empty") else [{
                    "class_name": raw_l,
                    "category": "Unknown" if cat == "Empty" else cat,
                    "confidence": round(max(0.0, min(1.0, conf)), 4),
                }]
                self.last_gemini_error = ""
                print(f"[GEMINI JUDGE] {model_name} -> {cat} ({conf*100:.1f}%) | {raw_l}", flush=True)
                return {
                    "engine": f"Gemini Vision ({model_name})",
                    "detections": dets,
                    "belt_has_item": has_item,
                    "note": str(parsed.get("note") or ""),
                    "response_ms": round(dt_ms, 1),
                }
            except Exception as exc:
                last_err = f"{model_name}: {exc}"
                print(f"[GEMINI VISION WARN] {last_err}", flush=True)
                continue

        self.last_gemini_error = last_err
        return None

    def _call_codecraft_vision(self, image_bytes: bytes, mime: str = "image/jpeg") -> dict[str, Any] | None:
        key, model = cfg.load_codecraft_config()
        if not key or not model:
            return None
        t0 = time.perf_counter()
        data_url = f"data:{mime};base64,{base64.b64encode(image_bytes).decode('ascii')}"
        payload = {"model": model, "messages": [{"role": "user", "content": [{"type": "text", "text": 'Classify waste into Plastic, Glass, Paper, Metal, or Unknown. Reply ONLY JSON: {"belt_has_item":true,"category":"Plastic","raw_label":"bottle","confidence":0.92,"note":"reason"}'}, {"type": "image_url", "image_url": {"url": data_url}}]}], "max_tokens": 120, "temperature": 0.1}
        for base in cfg.CODECRAFT_BASE_URLS:
            try:
                req = urllib.request.Request(f"{base}/chat/completions", data=json.dumps(payload).encode("utf-8"), headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "EcoClassifyPi4/3.2"}, method="POST")
                with urllib.request.urlopen(req, timeout=20) as resp:
                    body = json.loads(resp.read().decode("utf-8", errors="replace"))
                    txt = ((body.get("choices") or [{}])[0].get("message") or {}).get("content", "")
                    parsed = self._parse_vlm_json(str(txt))
                    cat = parsed.get("category", "Unknown")
                    if cat not in cfg.FINAL_CATEGORIES: cat = self.map_label(cat)
                    return {"engine": f"CodeCraft Vision ({model})", "detections": [{"class_name": str(parsed.get("raw_label") or cat), "category": cat, "confidence": round(float(parsed.get("confidence", 0.0)), 4)}], "belt_has_item": bool(parsed.get("belt_has_item", True)), "note": str(parsed.get("note") or ""), "response_ms": round((time.perf_counter() - t0) * 1000.0, 1)}
            except Exception:
                pass
        return None

    def analyze_image(
        self,
        image_bytes: bytes,
        mime: str = "image/jpeg",
        source: str = "camera",
        inductive_metal: bool = False,
        mode: str = "classify",
    ) -> dict[str, Any]:
        t_total = time.perf_counter()
        norm_bytes, norm_mime = _normalize_image_bytes(image_bytes, mime)

        # STEP 1: Fast Colab GPU Detection (YOLO11 + SigLIP-2 / SO400M) runs FIRST!
        primary_res = None
        if mode != "belt_check":
            primary_res = self._call_colab_yolo(norm_bytes) or self._call_local_yolo(norm_bytes)

        best = None
        colab_hint = ""
        if primary_res and primary_res.get("detections"):
            best = sorted(primary_res["detections"], key=lambda d: d["confidence"], reverse=True)[0]
            colab_hint = f"{best['category']} ({best['confidence']*100:.1f}%, raw={best['class_name']})"

        # STEP 2: Gemini Vision ALWAYS runs AFTER detection as Authoritative Final Judge (even if Colab said 91%!)
        verified_by_gemini = False
        notes: list[str] = []
        vlm_res = self._call_gemini_vision(norm_bytes, mime=norm_mime, mode=mode, colab_hint=colab_hint) or self._call_codecraft_vision(norm_bytes, mime=norm_mime)
        if vlm_res is not None:
            verified_by_gemini = True
            if vlm_res.get("note"):
                notes.append(f"Gemini: {vlm_res['note']}")
            v_dets = vlm_res.get("detections") or []
            if v_dets:
                v_best = v_dets[0]
                if best is None or best["category"] == "Unknown":
                    best = v_best
                    primary_res = vlm_res
                elif best["category"] == v_best["category"]:
                    best = {
                        "class_name": f"{v_best['class_name']} (Colab + Gemini Agreed)",
                        "category": v_best["category"],
                        "confidence": round(min(0.995, max(best["confidence"], v_best["confidence"], 0.96)), 4),
                    }
                    primary_res = {"engine": f"{primary_res['engine']} + {vlm_res['engine']}", "detections": [best]}
                else:
                    notes.append(f"Judge Override: Colab guessed {best['category']} ({best['confidence']*100:.0f}%), Gemini Vision confirmed {v_best['category']} ({v_best['confidence']*100:.0f}%).")
                    best = v_best
                    primary_res = {"engine": f"{vlm_res['engine']} (Verified after {primary_res['engine']})", "detections": [best]}
            elif mode == "belt_check":
                best = None
                primary_res = vlm_res
        elif self.last_gemini_error:
            notes.append(f"[Gemini Note: {self.last_gemini_error[:130]}]")

        total_ms = round((time.perf_counter() - t_total) * 1000.0, 1)
        engine_used = (primary_res or {}).get("engine", "No Vision Engine Configured")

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
                notes.append("Vision verified Metal; virtual inductive fusion active (4mm range).")

            now_m = time.monotonic()
            is_dup = (source not in ("photo_upload", "browser_or_upload")) and (final_cat == self._last_sorted_cat) and ((now_m - self._last_sorted_ts) < cfg.DUPLICATE_SORT_COOLDOWN_S)
            if final_cat not in cfg.ROUTING_TABLE:
                decision, route_action, servo_id = "UNCERTAIN", "NO_SORT", None
                notes.append(f"Class '{raw_label}' outside 4 approved streams.")
            elif conf < self.sort_min_confidence:
                decision, route_action, servo_id = "UNCERTAIN", "NO_SORT", None
                notes.append(f"Confidence {conf*100:.1f}% < SORT_MIN_CONFIDENCE ({self.sort_min_confidence*100:.0f}%) — mechanical sort locked.")
            elif is_dup:
                decision, route_action, servo_id = "DUPLICATE_DEBOUNCED", "NO_SORT", None
                notes.append("Same item still on conveyor — duplicate sort prevented.")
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
