"""Eco Classify AI — Centralized Configuration, Verified GPIO Map & Waste Routing Rules."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"
MODELS_DIR = BASE_DIR / "models"
WASTE_MODELS_DIR = MODELS_DIR / "waste"
REPORTS_DIR = BASE_DIR / "reports"
SENSOR_REPORTS_DIR = REPORTS_DIR / "sensors"
VISION_REPORTS_DIR = REPORTS_DIR / "vision"
TEAM_IMAGES_DIR = WEB_DIR / "images" / "team"

for _d in (DATA_DIR, LOGS_DIR, MODELS_DIR, WASTE_MODELS_DIR, SENSOR_REPORTS_DIR, VISION_REPORTS_DIR, TEAM_IMAGES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

ENV_FILE = BASE_DIR / ".env"
RUNTIME_CONFIG_PATH = DATA_DIR / "runtime_config.json"
DB_PATH = DATA_DIR / "eco_classify.sqlite3"
YOLO_WEIGHTS_PATH = WASTE_MODELS_DIR / "best.pt"
SENSOR_DATASET_CSV = DATA_DIR / "sensor_300k_dataset.csv"
SENSOR_META_PATH = DATA_DIR / "sensor_states_metadata.json"
SENSOR_MODEL_JOBLIB = MODELS_DIR / "sensor_rf_model.joblib"
FAST_FOREST_PY = MODELS_DIR / "fast_forest_eco.py"
LIVE_URL_JSON = BASE_DIR / "live_url.json"

PROJECT_NAME = "Eco Classify AI"
PROJECT_TAGLINE = "STEM MENOFIA · GROUP 20311 · 2026/2027"
APP_VERSION = "3.0.0"


def _load_dotenv() -> dict[str, str]:
    vals: dict[str, str] = {}
    if ENV_FILE.exists():
        for raw in ENV_FILE.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            vals[k.strip()] = v.strip().strip('"').strip("'")
    return vals


def load_saved_config() -> dict[str, Any]:
    if RUNTIME_CONFIG_PATH.exists():
        try:
            return json.loads(RUNTIME_CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_runtime_config(patch: dict[str, Any]) -> dict[str, Any]:
    cur = load_saved_config()
    cur.update(patch)
    RUNTIME_CONFIG_PATH.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")
    return cur


def get_setting(name: str, default: Any = "") -> Any:
    saved = load_saved_config()
    for key in (name.lower(), name):
        if key in saved and saved[key] not in (None, ""):
            return saved[key]
    env_v = os.getenv(name)
    if env_v not in (None, ""):
        return env_v
    dotenv = _load_dotenv()
    if name in dotenv and dotenv[name] != "":
        return dotenv[name]
    return default


def get_bool(name: str, default: bool = False) -> bool:
    val = get_setting(name, default)
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("1", "true", "yes", "on")


def get_float(name: str, default: float) -> float:
    try:
        return float(get_setting(name, default))
    except Exception:
        return float(default)


def get_int(name: str, default: int | None) -> int | None:
    v = get_setting(name, default)
    if v in (None, ""):
        return default
    try:
        return int(v)
    except Exception:
        return default


# VERIFIED RASPBERRY PI 4 BCM GPIO PINOUT (CENTRALIZED)
GPIO_PINS = {
    "MOTOR_IN1": 17,
    "MOTOR_IN2": 27,
    "MOTOR_ENA": 18,
    "IR_SENSOR": 23,
    "US1_TRIG": 5,
    "US1_ECHO": 6,
    "US2_TRIG": 13,
    "US2_ECHO": 16,
    "INDUCTIVE_SENSOR": get_int("INDUCTIVE_GPIO", None),
}

I2C_BUS = 1
PCA9685_I2C_ADDR = 0x40
SERVO_CHANNELS = {
    1: 0,  # Servo 1 -> CH 0 -> Paper
    2: 1,  # Servo 2 -> CH 1 -> Glass
    3: 2,  # Servo 3 -> CH 2 -> Plastic (inverted)
}
SERVO_HOME_ANGLE = 90
SERVO_PUSH_ANGLE = 35
SERVO_INVERTED = {1: False, 2: False, 3: True}
SERVO_HOLD_SECONDS = 3.0
SORT_PRE_DELAY_S = get_float("SORT_PRE_DELAY_S", 2.0)
SERVO_TARGET_ANGLES = {1: 35, 2: 35, 3: 35}

AI_CONFIDENCE = get_float("AI_CONFIDENCE", 0.35)
SORT_MIN_CONFIDENCE = get_float("SORT_MIN_CONFIDENCE", 0.75)
DUPLICATE_SORT_COOLDOWN_S = get_float("DUPLICATE_SORT_COOLDOWN_S", 4.0)

RAW_TO_FINAL_CATEGORY = {
    "plastic": "Plastic",
    "bottle": "Plastic",
    "pet": "Plastic",
    "hdpe": "Plastic",
    "glass": "Glass",
    "jar": "Glass",
    "paper": "Paper",
    "cardboard": "Paper",
    "carton": "Paper",
    "newspaper": "Paper",
    "metal": "Metal",
    "can": "Metal",
    "aluminum": "Metal",
    "tin": "Metal",
    "steel": "Metal",
    "organic": "Unknown",
    "food": "Unknown",
    "trash": "Unknown",
    "general": "Unknown",
}

FINAL_CATEGORIES = ["Plastic", "Glass", "Paper", "Metal"]

ROUTING_TABLE = {
    "Metal": {
        "final_category": "Metal",
        "action": "PASS_THROUGH",
        "servo_id": None,
        "servo_channel": None,
        "bin_id": 4,
        "bin_name": "Bin 04 — Metal",
        "delay_s": 0.0,
        "points": 25,
        "description": "Pass-through directly to Metal chute (no servo; cross-verified with Inductive Sensor).",
    },
    "Plastic": {
        "final_category": "Plastic",
        "action": "ACTUATE_SERVO_3",
        "servo_id": 3,
        "servo_channel": SERVO_CHANNELS[3],
        "bin_id": 1,
        "bin_name": "Bin 01 — Plastic",
        "delay_s": 1.1,
        "points": 10,
        "description": "Actuate Servo 3 (PCA9685 CH 2, inverted) to divert Plastic into Bin 01.",
    },
    "Glass": {
        "final_category": "Glass",
        "action": "ACTUATE_SERVO_2",
        "servo_id": 2,
        "servo_channel": SERVO_CHANNELS[2],
        "bin_id": 2,
        "bin_name": "Bin 02 — Glass",
        "delay_s": 0.75,
        "points": 15,
        "description": "Actuate Servo 2 (PCA9685 CH 1) to divert Glass into Bin 02.",
    },
    "Paper": {
        "final_category": "Paper",
        "action": "ACTUATE_SERVO_1",
        "servo_id": 1,
        "servo_channel": SERVO_CHANNELS[1],
        "bin_id": 3,
        "bin_name": "Bin 03 — Paper",
        "delay_s": 0.45,
        "points": 8,
        "description": "Actuate Servo 1 (PCA9685 CH 0) to divert Paper/Cardboard into Bin 03.",
    },
}

REPORTED_BASELINE_METRICS = {
    "ai_accuracy_pct": 86.67,
    "ai_correct": 26,
    "ai_total": 30,
    "avg_response_s": 1.48,
    "target_response_s": 1.0,
    "response_trials": 5,
    "sorting_success_pct": 93.33,
    "sorting_success": 14,
    "sorting_total": 15,
    "iot_success_pct": 96.67,
    "iot_success": 29,
    "iot_total": 30,
}

AUDIO_IN_RATE = 16000
AUDIO_OUT_RATE = 24000
AUDIO_CHUNK_MS = 80
GEMINI_LIVE_MODELS = [
    str(get_setting("GEMINI_LIVE_MODEL", "gemini-3.8-live")),
    "gemini-3.8-live",
    "gemini-2.5-flash-native-audio-preview-12-2025",
    "gemini-2.5-flash-native-audio-preview-09-2025",
]
GEMINI_VOICE_NAME = str(get_setting("GEMINI_VOICE_NAME", "Aoede"))
GEMINI_VISION_MODEL = str(get_setting("GEMINI_VISION_MODEL", "gemini-3.5-flash-lite"))
GEMINI_TEXT_MODELS = [GEMINI_VISION_MODEL, "gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.8-flash", "gemini-3.0-flash"]
GOOGLE_GENAI_API_VERSION = str(get_setting("GOOGLE_GENAI_API_VERSION", "v1beta"))
CODECRAFT_BASE_URLS = ["https://codecraftapi.com/v1", "https://www.codecraftapi.com/v1"]

CAMERA_INDEX = get_int("CAMERA_INDEX", 0) or 0
CAM_WIDTH = 640
CAM_HEIGHT = 480
STREAM_FPS = 15
STREAM_JPEG_QUALITY = 72
HTTP_PORT = get_int("HTTP_PORT", 8080) or 8080


def load_api_key() -> str:
    return str(get_setting("GEMINI_API_KEY", "") or get_setting("GOOGLE_API_KEY", "")).strip()


def load_codecraft_config() -> tuple[str, str]:
    key = str(get_setting("CODECRAFT_API_KEY", "")).strip()
    model = str(get_setting("CODECRAFT_VISION_MODEL", "")).strip()
    return key, model


def load_colab_url() -> str:
    return str(get_setting("COLAB_YOLO_URL", "")).strip().rstrip("/")


def load_telegram_credentials() -> tuple[str, str]:
    tok = str(get_setting("TELEGRAM_BOT_TOKEN", "")).strip()
    cid = str(get_setting("TELEGRAM_CHAT_ID", "")).strip()
    return tok, cid
