"""Eco Classify AI — Modular Raspberry Pi 4 Hardware Controller & 10-State Sensor Lab."""
from __future__ import annotations

import json
import logging
import random
import threading
import time
from datetime import datetime
from typing import Any, Callable

import config as cfg
import database as db

logger = logging.getLogger("eco_classify.hardware")

try:
    import RPi.GPIO as GPIO
    HAS_GPIO = True
except Exception:
    GPIO = None
    HAS_GPIO = False

try:
    from smbus2 import SMBus
    HAS_SMBUS = True
except Exception:
    SMBus = None
    HAS_SMBUS = False


class PCA9685Driver:
    MODE1 = 0x00
    PRESCALE = 0xFE
    LED0_ON_L = 0x06

    def __init__(self, bus_num: int = cfg.I2C_BUS, address: int = cfg.PCA9685_I2C_ADDR):
        self.bus_num = bus_num
        self.address = address
        self.bus = None
        self.online = False
        self.error = ""

    def connect(self) -> bool:
        if not HAS_SMBUS:
            self.error = "smbus2 not installed"
            return False
        try:
            self.bus = SMBus(self.bus_num)
            self.bus.write_byte_data(self.address, self.MODE1, 0x00)
            time.sleep(0.01)
            prescale = int(round(25000000.0 / (4096.0 * 50.0) - 1.0))
            oldmode = self.bus.read_byte_data(self.address, self.MODE1)
            self.bus.write_byte_data(self.address, self.MODE1, (oldmode & 0x7F) | 0x10)
            self.bus.write_byte_data(self.address, self.PRESCALE, prescale)
            self.bus.write_byte_data(self.address, self.MODE1, oldmode)
            time.sleep(0.005)
            self.bus.write_byte_data(self.address, self.MODE1, oldmode | 0x80)
            self.online = True
            self.error = ""
            return True
        except Exception as exc:
            self.online = False
            self.error = str(exc)
            return False

    def set_angle(self, channel: int, angle_deg: float) -> bool:
        if not self.online or self.bus is None:
            return False
        angle = max(0.0, min(180.0, float(angle_deg)))
        pulse_us = 500.0 + (angle / 180.0) * 2000.0
        ticks = int(round((pulse_us / 20000.0) * 4096.0))
        reg = self.LED0_ON_L + 4 * int(channel)
        try:
            self.bus.write_byte_data(self.address, reg, 0)
            self.bus.write_byte_data(self.address, reg + 1, 0)
            self.bus.write_byte_data(self.address, reg + 2, ticks & 0xFF)
            self.bus.write_byte_data(self.address, reg + 3, (ticks >> 8) & 0x0F)
            return True
        except Exception as exc:
            self.error = str(exc)
            return False

    def close(self) -> None:
        if self.bus is not None:
            try:
                self.bus.close()
            except Exception:
                pass
            self.bus = None


class I2CLCD16x2:
    def __init__(self, bus_num: int = cfg.I2C_BUS):
        self.bus_num = bus_num
        self.bus = None
        self.address: int | None = None
        self.connected = False
        self.line_1 = "ECO CLASSIFY AI"
        self.line_2 = "SYSTEM STANDBY"
        self.status_msg = "Not scanned yet"

    def connect(self, configured_addr: str = "") -> bool:
        if not HAS_SMBUS:
            self.status_msg = "smbus2 unavailable"
            return False
        candidates: list[int] = []
        if configured_addr:
            try:
                candidates.append(int(configured_addr, 16) if str(configured_addr).startswith("0x") else int(configured_addr))
            except Exception:
                pass
        else:
            candidates = [0x27, 0x3F]
        try:
            self.bus = SMBus(self.bus_num)
            for addr in candidates:
                try:
                    self.bus.read_byte(addr)
                    self.address = addr
                    self.connected = True
                    self.status_msg = f"Connected at {hex(addr)} on I2C-{self.bus_num}"
                    self._init_hd44780()
                    self.write(self.line_1, self.line_2)
                    return True
                except Exception:
                    continue
            self.status_msg = "No I2C LCD detected (run i2cdetect -y 1)"
            return False
        except Exception as exc:
            self.status_msg = f"I2C bus error: {exc}"
            return False

    def _pulse(self, data: int) -> None:
        if not self.connected or self.bus is None or self.address is None:
            return
        self.bus.write_byte(self.address, data | 0x04 | 0x08)
        time.sleep(0.0005)
        self.bus.write_byte(self.address, (data & ~0x04) | 0x08)
        time.sleep(0.0001)

    def _send(self, val: int, mode: int = 0) -> None:
        hi = mode | (val & 0xF0) | 0x08
        lo = mode | ((val << 4) & 0xF0) | 0x08
        self.bus.write_byte(self.address, hi); self._pulse(hi)
        self.bus.write_byte(self.address, lo); self._pulse(lo)

    def _init_hd44780(self) -> None:
        try:
            for cmd in (0x33, 0x32, 0x28, 0x0C, 0x06, 0x01):
                self._send(cmd, 0)
                time.sleep(0.003)
        except Exception:
            self.connected = False

    def write(self, l1: str, l2: str) -> None:
        self.line_1 = str(l1 or "")[:16].ljust(16)
        self.line_2 = str(l2 or "")[:16].ljust(16)
        if not self.connected or self.bus is None:
            return
        try:
            self._send(0x80, 0)
            for ch in self.line_1:
                self._send(ord(ch), 1)
            self._send(0xC0, 0)
            for ch in self.line_2:
                self._send(ord(ch), 1)
        except Exception:
            pass

    def close(self) -> None:
        if self.bus is not None:
            try:
                self.bus.close()
            except Exception:
                pass
            self.bus = None


class HardwareController:
    def __init__(self):
        self.lock = threading.RLock()
        self.running = False
        self._thread: threading.Thread | None = None
        self.started_at = time.monotonic()
        self.gpio_ready = False

        self.simulation_mode = cfg.get_bool("SIMULATION_MODE", False)
        self.hardware_outputs_enabled = cfg.get_bool("HARDWARE_OUTPUTS_ENABLED", False)
        self.auto_sort_enabled = cfg.get_bool("AUTO_SORT_ENABLED", False)
        self.ir_active_low = cfg.get_bool("IR_ACTIVE_LOW", True)
        self.inductive_active_low = cfg.get_bool("INDUCTIVE_ACTIVE_LOW", True)
        self.bin_full_threshold_cm = cfg.get_float("BIN_FULL_THRESHOLD_CM", 15.0)
        self.bin_empty_distance_cm = cfg.get_float("BIN_EMPTY_DISTANCE_CM", 42.0)

        self.motor_state = "STOPPED"
        self.motor_speed = 0
        self.motor_target_speed = int(cfg.get_float("MOTOR_DEFAULT_SPEED", 60.0))
        self.sort_pre_delay_s = float(getattr(cfg, "SORT_PRE_DELAY_S", 2.0))
        self.servo_target_angles = dict(getattr(cfg, "SERVO_TARGET_ANGLES", {1: 35, 2: 35, 3: 35}))
        self._pwm = None

        self.pca = PCA9685Driver()
        self.servo_angles = {1: cfg.SERVO_HOME_ANGLE, 2: cfg.SERVO_HOME_ANGLE, 3: cfg.SERVO_HOME_ANGLE}
        self.servo_inverted = dict(cfg.SERVO_INVERTED)
        self.servo_inverted[3] = cfg.get_bool("SERVO_3_INVERTED", True)
        self.active_sort_status = "IDLE"
        self.lcd = I2CLCD16x2()

        self.ir_triggered = False
        self.ir_status = "NOT_INITIALIZED"
        self.inductive_detected = False
        self.inductive_virtual_fusion = False
        self.inductive_status = "PIN_UNASSIGNED"
        self.us_data = {
            "us1": {"bin": "Bin 01 — Plastic", "distance_cm": None, "fill_pct": None, "full": False, "status": "NOT_INITIALIZED", "is_simulated": False, "pins": f"TRIG GPIO{cfg.GPIO_PINS['US1_TRIG']} / ECHO GPIO{cfg.GPIO_PINS['US1_ECHO']}", "updated_at": None},
            "us2": {"bin": "Bin 02 — Glass",   "distance_cm": None, "fill_pct": None, "full": False, "status": "NOT_INITIALIZED", "is_simulated": False, "pins": f"TRIG GPIO{cfg.GPIO_PINS['US2_TRIG']} / ECHO GPIO{cfg.GPIO_PINS['US2_ECHO']}", "updated_at": None},
            "us3": {"bin": "Bin 03 — Paper",   "distance_cm": 31.4, "fill_pct": 39,   "full": False, "status": "SIMULATED DATA",  "is_simulated": True,  "pins": "SIMULATED (Saves Pi power)", "updated_at": None},
            "us4": {"bin": "Bin 04 — Metal",   "distance_cm": 34.8, "fill_pct": 27,   "full": False, "status": "SIMULATED DATA",  "is_simulated": True,  "pins": "SIMULATED (Saves Pi power)", "updated_at": None},
        }
        self._sim_us_last_step = 0.0

        self.manual_overrides: dict[str, Any] = {}
        self.sim_scenario_id: int | None = None
        self.last_vision_class_id = 0
        self.last_vision_confidence = 0.0

        self.meta: dict[str, Any] = {}
        self.fast_fn = None
        self.latest_sensor_ai: dict[str, Any] = {
            "state_id": 0, "state_name": "IDLE_STANDBY",
            "display_name": "Idle / Power-Saving Standby",
            "confidence": 0.99, "alert_level": 0, "inference_ms": 0.06,
            "advice": "System standing by.", "class_probabilities": {},
        }

        self.on_bin_full_alert: Callable[[str, dict[str, Any]], None] | None = None
        self.on_ir_trigger: Callable[[], None] | None = None
        self._bin_alert_cooldown: dict[str, float] = {}
        self._prev_ir = False
        self._last_telemetry_log = 0.0
        self.telemetry_ring: list[dict[str, Any]] = []

    def load_sensor_ai(self) -> None:
        if cfg.SENSOR_META_PATH.exists():
            try:
                self.meta = json.loads(cfg.SENSOR_META_PATH.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Failed reading sensor metadata: %s", exc)
        if cfg.FAST_FOREST_PY.is_file():
            try:
                ns: dict[str, Any] = {}
                exec(compile(cfg.FAST_FOREST_PY.read_text(encoding="utf-8"), str(cfg.FAST_FOREST_PY), "exec"), ns)
                self.fast_fn = ns["fast_predict_proba"]
                logger.info("Loaded compiled Fast-Forest Sensor AI (%s)", cfg.FAST_FOREST_PY.name)
            except Exception as exc:
                logger.warning("Failed loading Fast-Forest: %s", exc)

    def init_hardware(self) -> None:
        if HAS_GPIO:
            try:
                GPIO.setwarnings(False)
                GPIO.setmode(GPIO.BCM)
                GPIO.setup(cfg.GPIO_PINS["MOTOR_IN1"], GPIO.OUT, initial=GPIO.LOW)
                GPIO.setup(cfg.GPIO_PINS["MOTOR_IN2"], GPIO.OUT, initial=GPIO.LOW)
                GPIO.setup(cfg.GPIO_PINS["MOTOR_ENA"], GPIO.OUT, initial=GPIO.LOW)
                self._pwm = GPIO.PWM(cfg.GPIO_PINS["MOTOR_ENA"], 1000)
                self._pwm.start(0)
                GPIO.setup(cfg.GPIO_PINS["IR_SENSOR"], GPIO.IN, pull_up_down=GPIO.PUD_UP)
                self.ir_status = "LIVE"
                for trig_k, echo_k, uk in (("US1_TRIG", "US1_ECHO", "us1"), ("US2_TRIG", "US2_ECHO", "us2")):
                    GPIO.setup(cfg.GPIO_PINS[trig_k], GPIO.OUT, initial=GPIO.LOW)
                    GPIO.setup(cfg.GPIO_PINS[echo_k], GPIO.IN)
                    self.us_data[uk]["status"] = "LIVE"
                ind_pin = cfg.GPIO_PINS.get("INDUCTIVE_SENSOR")
                if ind_pin is not None:
                    GPIO.setup(ind_pin, GPIO.IN, pull_up_down=GPIO.PUD_UP)
                    self.inductive_status = "LIVE"
                else:
                    self.inductive_status = "PIN_UNASSIGNED"
                self.gpio_ready = True
            except Exception as exc:
                logger.warning("GPIO init failed: %s", exc)
                self.ir_status = "NO_GPIO"
                self.us_data["us1"]["status"] = "NO_GPIO"
                self.us_data["us2"]["status"] = "NO_GPIO"
        else:
            self.ir_status = "OFFLINE_NON_PI"
            self.us_data["us1"]["status"] = "OFFLINE_NON_PI"
            self.us_data["us2"]["status"] = "OFFLINE_NON_PI"

        self.pca.connect()
        self.lcd.connect(str(cfg.get_setting("LCD_I2C_ADDR", "")))

    def _read_ultrasonic_real(self, trig: int, echo: int) -> tuple[float | None, str]:
        if not self.gpio_ready:
            return None, "NO_GPIO"
        try:
            GPIO.output(trig, GPIO.LOW); time.sleep(0.00005)
            GPIO.output(trig, GPIO.HIGH); time.sleep(0.00001)
            GPIO.output(trig, GPIO.LOW)
            t_limit = time.perf_counter() + 0.025
            while GPIO.input(echo) == 0:
                if time.perf_counter() > t_limit:
                    return None, "NO ECHO"
            t_start = time.perf_counter()
            t_limit = t_start + 0.025
            while GPIO.input(echo) == 1:
                if time.perf_counter() > t_limit:
                    return None, "OUT OF RANGE"
            dist = ((time.perf_counter() - t_start) * 34300.0) / 2.0
            if dist < 2.0 or dist > 250.0:
                return None, "OUT OF RANGE"
            return round(dist, 1), "LIVE"
        except Exception as exc:
            return None, f"ERROR: {exc}"

    def _calc_fill(self, dist: float | None) -> tuple[int | None, bool]:
        if dist is None:
            return None, False
        empty_d = max(self.bin_full_threshold_cm + 5.0, self.bin_empty_distance_cm)
        full_d = max(2.0, self.bin_full_threshold_cm)
        pct = int(round(max(0.0, min(100.0, ((empty_d - dist) / (empty_d - full_d)) * 100.0))))
        return pct, dist <= self.bin_full_threshold_cm

    def _apply_motor_hw(self, state: str, speed: int) -> None:
        self.motor_state = state
        self.motor_speed = max(0, min(100, int(speed))) if state == "RUNNING" else 0
        if not self.gpio_ready or self._pwm is None or not self.hardware_outputs_enabled:
            return
        try:
            if state == "RUNNING" and self.motor_speed > 0:
                GPIO.output(cfg.GPIO_PINS["MOTOR_IN1"], GPIO.HIGH)
                GPIO.output(cfg.GPIO_PINS["MOTOR_IN2"], GPIO.LOW)
                self._pwm.ChangeDutyCycle(self.motor_speed)
            else:
                GPIO.output(cfg.GPIO_PINS["MOTOR_IN1"], GPIO.LOW)
                GPIO.output(cfg.GPIO_PINS["MOTOR_IN2"], GPIO.LOW)
                self._pwm.ChangeDutyCycle(0)
        except Exception as exc:
            self.motor_state = "ERROR"
            logger.error("Motor GPIO error: %s", exc)

    def start_conveyor(self, speed: int | None = None, source: str = "ui") -> dict[str, Any]:
        with self.lock:
            spd = self.motor_target_speed if speed is None else max(0, min(100, int(speed)))
            if spd == 0:
                return self.stop_conveyor(paused=False, source=source)
            self.motor_target_speed = spd
            if not self.hardware_outputs_enabled and not self.simulation_mode:
                msg = "Hardware outputs are safely DISARMED. Arm Hardware Outputs or enable Simulation Mode first."
                db.log_hardware_command("motor_start", spd, source, "BLOCKED_DISARMED", msg)
                return {"ok": False, "status": "BLOCKED_DISARMED", "message": msg}
            self._apply_motor_hw("RUNNING", spd)
            self.lcd.write("CONVEYOR RUNNING", f"SPEED: {spd}%      ")
            msg = f"Conveyor started at {spd}% ({'SIMULATED' if self.simulation_mode else 'HARDWARE'})."
            db.log_hardware_command("motor_start", spd, source, "EXECUTED", msg)
            return {"ok": True, "status": "EXECUTED", "speed": spd, "message": msg}

    def stop_conveyor(self, paused: bool = False, source: str = "ui") -> dict[str, Any]:
        with self.lock:
            st = "PAUSED" if paused else "STOPPED"
            self._apply_motor_hw(st, 0)
            self.lcd.write("CONVEYOR " + st, "POWER SAVING OK ")
            msg = f"Conveyor {st.lower()} safely."
            db.log_hardware_command("motor_stop", st, source, "EXECUTED", msg)
            return {"ok": True, "status": "EXECUTED", "state": st, "message": msg}

    def set_servo_angle(self, servo_id: int, angle: float, source: str = "ui") -> dict[str, Any]:
        with self.lock:
            if servo_id not in cfg.SERVO_CHANNELS:
                return {"ok": False, "message": f"Invalid servo_id {servo_id}"}
            if not self.hardware_outputs_enabled and not self.simulation_mode:
                msg = f"Servo {servo_id} blocked — Hardware Outputs are DISARMED."
                db.log_hardware_command(f"servo_{servo_id}_set", angle, source, "BLOCKED_DISARMED", msg)
                return {"ok": False, "status": "BLOCKED_DISARMED", "message": msg}
            ang = max(0.0, min(180.0, float(angle)))
            hw_ang = (180.0 - ang) if self.servo_inverted.get(servo_id, False) else ang
            self.servo_angles[servo_id] = round(ang, 1)
            hw_ok = True
            if self.hardware_outputs_enabled and self.pca.online:
                hw_ok = self.pca.set_angle(cfg.SERVO_CHANNELS[servo_id], hw_ang)
            st = "EXECUTED" if (hw_ok or self.simulation_mode) else "PCA9685_OFFLINE"
            msg = f"Servo {servo_id} (CH {cfg.SERVO_CHANNELS[servo_id]}) -> {ang:.0f} deg (hw={hw_ang:.0f} deg) [{st}]"
            db.log_hardware_command(f"servo_{servo_id}_set", ang, source, st, msg)
            return {"ok": hw_ok or self.simulation_mode, "status": st, "angle": ang, "message": msg}

    def home_all_servos(self, source: str = "ui") -> dict[str, Any]:
        res = [self.set_servo_angle(sid, cfg.SERVO_HOME_ANGLE, source=source) for sid in (1, 2, 3)]
        return {"ok": all(r.get("ok") for r in res), "message": "All 3 servos returned to mechanical home (90 deg).", "details": res}

    def emergency_stop(self, source: str = "ui") -> dict[str, Any]:
        self.stop_conveyor(paused=False, source=source)
        self.home_all_servos(source=source)
        self.active_sort_status = "EMERGENCY_STOPPED"
        self.lcd.write("EMERGENCY STOP!", "ALL OUTPUTS SAFE")
        db.log_system_event("emergency_stop", "SYSTEM", result="STOPPED", details=f"Triggered by {source}")
        return {"ok": True, "message": "Emergency Stop executed: Conveyor stopped and servos homed."}

    def execute_sort_route(self, category: str, source: str = "auto") -> dict[str, Any]:
        route = cfg.ROUTING_TABLE.get(category)
        if not route:
            return {"ok": False, "status": "NO_ROUTE", "message": f"No mechanical route for {category}."}
        if not self.hardware_outputs_enabled and not self.simulation_mode:
            return {"ok": False, "status": "DISARMED_REVIEW_ONLY", "message": f"Route {route['action']} queued in Review-Only mode."}
        servo_id = route["servo_id"]
        pre_delay = float(getattr(self, "sort_pre_delay_s", 2.0))

        def _worker():
            try:
                # 1) صبر ثانيتين بعد الديتيكشن
                self.active_sort_status = f"WAIT_{pre_delay:.0f}S_{category.upper()}"
                self.lcd.write(f"DETECT: {category.upper()[:8]}", f"WAIT {pre_delay:.1f}S...     ")
                if pre_delay > 0:
                    time.sleep(pre_delay)
                # 2) تثبيت السيرفو الصحيح على زاويته المضبوطة الأول (والمعدن يعدّي Pass-through)
                if servo_id is None:
                    self.inductive_virtual_fusion = True
                    self.home_all_servos(source=f"sort_{source}")
                    self.active_sort_status = "METAL_PASSTHROUGH"
                    self.lcd.write("METAL -> BIN 04", "PASS-THROUGH OK ")
                else:
                    sid = int(servo_id)
                    target_ang = float(self.servo_target_angles.get(sid, cfg.SERVO_PUSH_ANGLE))
                    self.active_sort_status = f"ROUTING_{category.upper()}_S{sid}"
                    self.set_servo_angle(sid, target_ang, source=f"sort_{source}")
                    self.lcd.write(f"{category.upper()} -> BIN 0{route['bin_id']}", f"S{sid}={int(target_ang)}deg RUN {self.motor_target_speed}%")
                    time.sleep(0.35)
                # 3) تشغيل الجير موتور على 60% لتمرير القطعة ثم إرجاع السيرفو لـ 90 درجة
                self.start_conveyor(self.motor_target_speed or 60, source=f"sort_{source}")
                time.sleep(float(getattr(cfg, "SERVO_HOLD_SECONDS", 3.0)))
                if servo_id is not None:
                    self.set_servo_angle(int(servo_id), cfg.SERVO_HOME_ANGLE, source=f"sort_{source}")
                self.active_sort_status = "IDLE"
                self.lcd.write("SORT COMPLETE", f"LAST: {category.upper():<10}")
            except Exception as exc:
                self.active_sort_status = "ERROR"
                logger.error("Sort route worker error: %s", exc)

        threading.Thread(target=_worker, name=f"Sort_{category}", daemon=True).start()
        return {
            "ok": True, "status": "EXECUTED", "action": route["action"], "servo_id": servo_id,
            "message": f"{category} sorting scheduled (2s wait -> lock gate -> belt {self.motor_target_speed}% -> {route['bin_name']}).",
        }

    def apply_manual_lab(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if patch.get("clear_overrides"):
                self.manual_overrides.clear()
                self.sim_scenario_id = None
                self.inductive_virtual_fusion = False
                return self.step_once()
            for k in ("us1_cm", "us2_cm", "us3_cm", "us4_cm", "ir_triggered", "inductive_metal", "vision_class_id", "vision_confidence"):
                if k in patch and patch[k] is not None:
                    self.manual_overrides[k] = patch[k]
            if "bin_full_threshold_cm" in patch:
                self.bin_full_threshold_cm = max(3.0, min(40.0, float(patch["bin_full_threshold_cm"])))
                cfg.save_runtime_config({"bin_full_threshold_cm": self.bin_full_threshold_cm})
            if "bin_empty_distance_cm" in patch:
                self.bin_empty_distance_cm = max(15.0, min(100.0, float(patch["bin_empty_distance_cm"])))
                cfg.save_runtime_config({"bin_empty_distance_cm": self.bin_empty_distance_cm})
            if "simulation_mode" in patch:
                self.simulation_mode = bool(patch["simulation_mode"])
                cfg.save_runtime_config({"simulation_mode": self.simulation_mode})
            if "hardware_outputs_enabled" in patch:
                self.hardware_outputs_enabled = bool(patch["hardware_outputs_enabled"])
                cfg.save_runtime_config({"hardware_outputs_enabled": self.hardware_outputs_enabled})
            if "auto_sort_enabled" in patch:
                self.auto_sort_enabled = bool(patch["auto_sort_enabled"])
                cfg.save_runtime_config({"auto_sort_enabled": self.auto_sort_enabled})
            if "servo_3_inverted" in patch:
                self.servo_inverted[3] = bool(patch["servo_3_inverted"])
                cfg.save_runtime_config({"servo_3_inverted": self.servo_inverted[3]})
        return self.step_once()

    def trigger_simulation_scenario(self, state_id: int) -> dict[str, Any]:
        presets = {
            0: {"ir_triggered": False, "inductive_metal": False, "us1_cm": 34.0, "us2_cm": 33.0, "us3_cm": 32.0, "us4_cm": 35.0, "vision_class_id": 0, "vision_confidence": 0.12},
            1: {"ir_triggered": True,  "inductive_metal": False, "us1_cm": 30.0, "us2_cm": 32.0, "us3_cm": 31.0, "us4_cm": 34.0, "vision_class_id": 1, "vision_confidence": 0.93},
            2: {"ir_triggered": True,  "inductive_metal": False, "us1_cm": 30.0, "us2_cm": 29.0, "us3_cm": 31.0, "us4_cm": 34.0, "vision_class_id": 2, "vision_confidence": 0.91},
            3: {"ir_triggered": True,  "inductive_metal": False, "us1_cm": 30.0, "us2_cm": 32.0, "us3_cm": 28.0, "us4_cm": 34.0, "vision_class_id": 3, "vision_confidence": 0.90},
            4: {"ir_triggered": True,  "inductive_metal": True,  "us1_cm": 30.0, "us2_cm": 32.0, "us3_cm": 31.0, "us4_cm": 29.0, "vision_class_id": 4, "vision_confidence": 0.95},
            5: {"ir_triggered": False, "inductive_metal": False, "us1_cm": 9.5,  "us2_cm": 32.0, "us3_cm": 31.0, "us4_cm": 34.0, "vision_class_id": 0, "vision_confidence": 0.20},
            6: {"ir_triggered": False, "inductive_metal": False, "us1_cm": 30.0, "us2_cm": 10.2, "us3_cm": 31.0, "us4_cm": 34.0, "vision_class_id": 0, "vision_confidence": 0.20},
            7: {"ir_triggered": False, "inductive_metal": False, "us1_cm": 30.0, "us2_cm": 32.0, "us3_cm": 11.0, "us4_cm": 34.0, "vision_class_id": 0, "vision_confidence": 0.20},
            8: {"ir_triggered": False, "inductive_metal": False, "us1_cm": 30.0, "us2_cm": 32.0, "us3_cm": 31.0, "us4_cm": 8.8,  "vision_class_id": 0, "vision_confidence": 0.20},
            9: {"ir_triggered": True,  "inductive_metal": False, "us1_cm": 28.0, "us2_cm": 30.0, "us3_cm": 31.0, "us4_cm": 33.0, "vision_class_id": 1, "vision_confidence": 0.54},
        }
        sid = max(0, min(9, int(state_id)))
        with self.lock:
            self.simulation_mode = True
            self.sim_scenario_id = sid
            self.manual_overrides.update(presets[sid])
        if sid in (1, 2, 3, 4):
            self.execute_sort_route({1: "Plastic", 2: "Glass", 3: "Paper", 4: "Metal"}[sid], source="simulation")
        elif sid in (0, 5, 6, 7, 8, 9):
            self.stop_conveyor(paused=(sid >= 5), source="simulation")
        return self.step_once()

    def set_latest_vision_signal(self, category: str, confidence: float) -> None:
        cat_to_id = {"Plastic": 1, "Glass": 2, "Paper": 3, "Metal": 4}
        with self.lock:
            self.last_vision_class_id = cat_to_id.get(category, 0)
            self.last_vision_confidence = float(confidence)
            if category == "Metal" and confidence >= cfg.SORT_MIN_CONFIDENCE:
                self.inductive_virtual_fusion = True

    def step_once(self) -> dict[str, Any]:
        now_iso = datetime.now().isoformat(timespec="seconds")
        now_m = time.monotonic()

        with self.lock:
            if "ir_triggered" in self.manual_overrides:
                self.ir_triggered = bool(self.manual_overrides["ir_triggered"])
                ir_st = "SIMULATED DATA"
            elif self.gpio_ready and not self.simulation_mode:
                raw_ir = GPIO.input(cfg.GPIO_PINS["IR_SENSOR"])
                self.ir_triggered = (raw_ir == 0) if self.ir_active_low else (raw_ir == 1)
                ir_st = "LIVE"
            else:
                self.ir_triggered = False
                ir_st = "SIMULATED DATA" if self.simulation_mode else self.ir_status
            self.ir_status = ir_st

            if "inductive_metal" in self.manual_overrides:
                self.inductive_detected = bool(self.manual_overrides["inductive_metal"])
                ind_st = "SIMULATED DATA"
            elif self.gpio_ready and cfg.GPIO_PINS.get("INDUCTIVE_SENSOR") is not None and not self.simulation_mode:
                raw_ind = GPIO.input(cfg.GPIO_PINS["INDUCTIVE_SENSOR"])
                self.inductive_detected = (raw_ind == 0) if self.inductive_active_low else (raw_ind == 1)
                ind_st = "LIVE"
            else:
                self.inductive_detected = bool(self.inductive_virtual_fusion)
                ind_st = "VISION_FUSION_4MM" if self.inductive_virtual_fusion else ("SIMULATED DATA" if self.simulation_mode else "PIN_UNASSIGNED")
            self.inductive_status = ind_st

            for uk, trig_k, echo_k in (("us1", "US1_TRIG", "US1_ECHO"), ("us2", "US2_TRIG", "US2_ECHO")):
                ov_k = f"{uk}_cm"
                if ov_k in self.manual_overrides:
                    d = round(float(self.manual_overrides[ov_k]), 1); st, is_sim = "SIMULATED DATA", True
                elif self.gpio_ready and not self.simulation_mode:
                    d, st = self._read_ultrasonic_real(cfg.GPIO_PINS[trig_k], cfg.GPIO_PINS[echo_k]); is_sim = False
                elif self.simulation_mode:
                    d = round(random.uniform(20.0, 40.0), 1) if ((now_m - self._sim_us_last_step) >= 15.0 or self.us_data[uk]["distance_cm"] is None) else self.us_data[uk]["distance_cm"]
                    st, is_sim = "SIMULATED DATA", True
                else:
                    d, st, is_sim = None, self.us_data[uk]["status"], False
                pct, is_full = self._calc_fill(d)
                self.us_data[uk].update({"distance_cm": d, "fill_pct": pct, "full": is_full, "status": st, "is_simulated": is_sim, "updated_at": now_iso})

            step_sim = (now_m - self._sim_us_last_step) >= 15.0
            if step_sim:
                self._sim_us_last_step = now_m
            for uk in ("us3", "us4"):
                ov_k = f"{uk}_cm"
                if ov_k in self.manual_overrides:
                    d = round(float(self.manual_overrides[ov_k]), 1)
                elif step_sim or self.us_data[uk]["distance_cm"] is None:
                    d = round(random.uniform(22.0, 39.5), 1)
                else:
                    d = self.us_data[uk]["distance_cm"]
                pct, is_full = self._calc_fill(d)
                self.us_data[uk].update({"distance_cm": d, "fill_pct": pct, "full": is_full, "status": "SIMULATED DATA", "is_simulated": True, "updated_at": now_iso})

            u1 = self.us_data["us1"]["distance_cm"] if self.us_data["us1"]["distance_cm"] is not None else 32.0
            u2 = self.us_data["us2"]["distance_cm"] if self.us_data["us2"]["distance_cm"] is not None else 32.0
            u3 = self.us_data["us3"]["distance_cm"] if self.us_data["us3"]["distance_cm"] is not None else 32.0
            u4 = self.us_data["us4"]["distance_cm"] if self.us_data["us4"]["distance_cm"] is not None else 32.0
            v_cls = int(self.manual_overrides.get("vision_class_id", self.last_vision_class_id))
            v_conf = float(self.manual_overrides.get("vision_confidence", self.last_vision_confidence))
            belt_load = 0.5 if self.ir_triggered else 0.05
            x_vec = (float(int(self.ir_triggered)), float(int(self.inductive_detected)), float(u1), float(u2), float(u3), float(u4), float(self.motor_speed if self.motor_state == "RUNNING" else (50.0 if v_cls > 0 else 0.0)), float(v_cls), float(v_conf), float(belt_load))
            if self.fast_fn is not None:
                t0 = time.perf_counter()
                probs = list(self.fast_fn(x_vec))
                inf_ms = round((time.perf_counter() - t0) * 1000.0, 4)
                sid = int(max(range(len(probs)), key=lambda i: probs[i]))
                info = self.meta.get(str(sid), {"state_name": f"STATE_{sid}", "display_name": f"State {sid}", "alert_level": 0, "advice": ""})
                self.latest_sensor_ai = {
                    "state_id": sid, "state_name": info["state_name"], "display_name": info["display_name"],
                    "alert_level": int(info.get("alert_level", 0)), "servo_target": info.get("servo_target", "NONE"),
                    "confidence": round(float(probs[sid]), 4), "inference_ms": inf_ms, "advice": info.get("advice", ""),
                    "class_probabilities": {self.meta.get(str(i), {"state_name": f"S{i}"})["state_name"]: round(float(probs[i]) * 100.0, 1) for i in range(len(probs))},
                }

            full_alerts: list[tuple[str, dict[str, Any]]] = []
            for uk, uinfo in self.us_data.items():
                if uinfo["full"] and (now_m - self._bin_alert_cooldown.get(uk, 0.0)) >= 30.0:
                    self._bin_alert_cooldown[uk] = now_m
                    full_alerts.append((uk, dict(uinfo)))

            ir_rising = self.ir_triggered and not self._prev_ir
            self._prev_ir = self.ir_triggered
            snap = self.get_snapshot()

            self.telemetry_ring.append({
                "t": datetime.now().strftime("%H:%M:%S"),
                "us1": self.us_data["us1"]["distance_cm"], "us2": self.us_data["us2"]["distance_cm"],
                "us3": self.us_data["us3"]["distance_cm"], "us4": self.us_data["us4"]["distance_cm"],
                "ir": 1 if self.ir_triggered else 0, "ind": 1 if self.inductive_detected else 0, "motor": self.motor_speed,
            })
            if len(self.telemetry_ring) > 60:
                self.telemetry_ring.pop(0)
            if (now_m - self._last_telemetry_log) >= 5.0:
                self._last_telemetry_log = now_m
                db.log_telemetry(snap)

        for uk, uinfo in full_alerts:
            self.lcd.write(f"FULL: {uinfo['bin'][:10]}", f"DIST: {uinfo['distance_cm']}cm      ")
            if callable(self.on_bin_full_alert):
                try: self.on_bin_full_alert(uk, uinfo)
                except Exception: pass
        if ir_rising and callable(self.on_ir_trigger):
            try: self.on_ir_trigger()
            except Exception: pass
        return snap

    def get_snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "uptime_seconds": round(time.monotonic() - self.started_at, 1),
                "mode": "SIMULATION MODE" if (self.simulation_mode or bool(self.manual_overrides)) else "REAL HARDWARE MODE",
                "simulation_mode": self.simulation_mode,
                "has_manual_overrides": bool(self.manual_overrides),
                "sim_scenario_id": self.sim_scenario_id,
                "hardware_outputs_enabled": self.hardware_outputs_enabled,
                "auto_sort_enabled": self.auto_sort_enabled,
                "pi_gpio_available": HAS_GPIO,
                "bin_full_threshold_cm": self.bin_full_threshold_cm,
                "bin_empty_distance_cm": self.bin_empty_distance_cm,
                "ir": {"triggered": self.ir_triggered, "state": "OBJECT DETECTED" if self.ir_triggered else "CLEAR", "status": self.ir_status, "gpio": f"BCM GPIO{cfg.GPIO_PINS['IR_SENSOR']} (Pin 16)", "is_simulated": self.ir_status == "SIMULATED DATA"},
                "inductive": {"metal_detected": self.inductive_detected, "state": "METAL DETECTED" if self.inductive_detected else "NO METAL", "status": self.inductive_status, "range_note": "4mm physical range + Vision Metal Cross-Fusion", "gpio": f"BCM GPIO{cfg.GPIO_PINS['INDUCTIVE_SENSOR']}" if cfg.GPIO_PINS.get("INDUCTIVE_SENSOR") is not None else "Unassigned (Vision Fusion)", "is_simulated": self.inductive_status == "SIMULATED DATA"},
                "ultrasonics": {k: dict(v) for k, v in self.us_data.items()},
                "motor": {"state": self.motor_state, "running": self.motor_state == "RUNNING", "speed_percent": self.motor_speed, "target_speed": self.motor_target_speed, "pins": f"IN1=GPIO{cfg.GPIO_PINS['MOTOR_IN1']}, IN2=GPIO{cfg.GPIO_PINS['MOTOR_IN2']}, ENA=GPIO{cfg.GPIO_PINS['MOTOR_ENA']}"},
                "servos": {"driver_online": self.pca.online, "driver_status": "PCA9685 LIVE" if self.pca.online else ("SIMULATED" if self.simulation_mode else "PCA9685 OFFLINE"), "channels": dict(cfg.SERVO_CHANNELS), "angles": dict(self.servo_angles), "inverted": dict(self.servo_inverted), "active_sort_status": self.active_sort_status},
                "lcd": {"connected": self.lcd.connected, "address": hex(self.lcd.address) if self.lcd.address is not None else "Not detected", "status": self.lcd.status_msg, "line_1": self.lcd.line_1.strip(), "line_2": self.lcd.line_2.strip()},
                "sensor_ai": dict(self.latest_sensor_ai),
                "history_ring": list(self.telemetry_ring[-40:]),
            }

    def _loop(self) -> None:
        while self.running:
            t0 = time.monotonic()
            try: self.step_once()
            except Exception as exc: logger.error("Hardware telemetry loop error: %s", exc)
            time.sleep(max(0.2, 0.8 - (time.monotonic() - t0)))

    def start(self) -> None:
        self.load_sensor_ai()
        self.init_hardware()
        self.running = True
        self._thread = threading.Thread(target=self._loop, name="EcoHardwareLoop", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.running = False
        if self._thread: self._thread.join(timeout=2.0)
        self._apply_motor_hw("STOPPED", 0)
        if self._pwm:
            try: self._pwm.stop()
            except Exception: pass
        self.pca.close(); self.lcd.close()
        if self.gpio_ready:
            try: GPIO.cleanup()
            except Exception: pass
