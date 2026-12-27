"""Eco Classify AI — Raspberry Pi Camera Manager (USB Webcam / CSI MJPEG Stream)."""
from __future__ import annotations

import logging
import threading
import time
from typing import Any

import config as cfg

logger = logging.getLogger("eco_classify.camera")

try:
    import cv2
    HAS_CV2 = True
except Exception:
    cv2 = None
    HAS_CV2 = False


class PiCameraManager:
    def __init__(self, index: int = cfg.CAMERA_INDEX):
        self.index = index
        self.cap = None
        self.lock = threading.RLock()
        self.running = False
        self.online = False
        self.error = "Camera standing by"
        self.latest_jpeg: bytes | None = None
        self.latest_ts = 0.0
        self.resolution = "NO SIGNAL"
        self._thread: threading.Thread | None = None

    def start(self) -> bool:
        if not HAS_CV2:
            self.error = "opencv-python not installed"
            return False
        if self.running and self.online:
            return True
        self.running = True
        self._thread = threading.Thread(target=self._capture_loop, name="EcoPiCamera", daemon=True)
        self._thread.start()
        return True

    def _capture_loop(self) -> None:
        while self.running:
            if self.cap is None or not self.cap.isOpened():
                try:
                    self.cap = cv2.VideoCapture(self.index)
                    self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.CAM_WIDTH)
                    self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.CAM_HEIGHT)
                    if not self.cap.isOpened():
                        self.online = False
                        self.error = f"No physical Pi camera at index {self.index} (Mobile/Browser camera & Upload still work!)"
                        time.sleep(3.0)
                        continue
                    self.online = True
                    self.error = ""
                except Exception as exc:
                    self.online = False; self.error = str(exc); time.sleep(3.0); continue
            ok, frame = self.cap.read()
            if not ok or frame is None:
                self.online = False; self.error = "Camera frame read failed"
                try: self.cap.release()
                except Exception: pass
                self.cap = None; time.sleep(1.5); continue
            h, w = frame.shape[:2]
            ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), cfg.STREAM_JPEG_QUALITY])
            if ok_enc:
                with self.lock:
                    self.latest_jpeg = buf.tobytes(); self.latest_ts = time.time(); self.resolution = f"{w} x {h}"; self.online = True
            time.sleep(1.0 / max(5, cfg.STREAM_FPS))

    def get_latest_jpeg(self) -> bytes | None:
        with self.lock:
            return self.latest_jpeg

    def get_status(self) -> dict[str, Any]:
        with self.lock:
            return {"online": self.online, "resolution": self.resolution, "error": self.error, "index": self.index}

    def close(self) -> None:
        self.running = False
        if self._thread: self._thread.join(timeout=1.5)
        if self.cap is not None:
            try: self.cap.release()
            except Exception: pass
            self.cap = None
        self.online = False
