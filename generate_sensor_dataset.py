"""Eco Classify AI — 300,000-Row Edge-AI Sensor & Mechanical Sorting Dataset Generator."""
from __future__ import annotations

import argparse
import csv
import json
import random
from datetime import datetime, timedelta

import config as cfg

SENSOR_FEATURES = [
    "ir_triggered",
    "inductive_metal",
    "us1_plastic_cm",
    "us2_glass_cm",
    "us3_paper_cm",
    "us4_metal_cm",
    "motor_speed_pct",
    "vision_class_id",
    "vision_confidence",
    "belt_load_score",
]

ECO_STATES = [
    (0, "IDLE_STANDBY",            "Idle / Power-Saving Standby",       0, "NONE",    "Conveyor belt clear and resting in power-saving standby."),
    (1, "SORT_PLASTIC_S3",         "Routing Plastic -> Servo 3 (CH2)",  0, "SERVO_3", "IR detected item; Plastic confirmed -> Actuate Servo 3 (inverted) to Bin 1."),
    (2, "SORT_GLASS_S2",           "Routing Glass -> Servo 2 (CH1)",    0, "SERVO_2", "IR detected item; Glass confirmed -> Actuate Servo 2 to Bin 2."),
    (3, "SORT_PAPER_S1",           "Routing Paper -> Servo 1 (CH0)",    0, "SERVO_1", "IR detected item; Paper/Cardboard confirmed -> Actuate Servo 1 to Bin 3."),
    (4, "SORT_METAL_PASSTHROUGH",  "Routing Metal -> Pass-Through",     0, "PASS",    "Metal verified (Vision + Inductive fusion) -> No servo; pass straight to Bin 4."),
    (5, "BIN_1_PLASTIC_FULL",      "ALERT: Bin 01 (Plastic) FULL",      2, "PAUSE",   "Ultrasonic 1 below 15 cm threshold! Empty Plastic Bin 01 and notify operator."),
    (6, "BIN_2_GLASS_FULL",        "ALERT: Bin 02 (Glass) FULL",        2, "PAUSE",   "Ultrasonic 2 below 15 cm threshold! Empty Glass Bin 02 and notify operator."),
    (7, "BIN_3_PAPER_FULL",        "ALERT: Bin 03 (Paper) FULL",        2, "PAUSE",   "Ultrasonic 3 below 15 cm threshold! Empty Paper Bin 03 and notify operator."),
    (8, "BIN_4_METAL_FULL",        "ALERT: Bin 04 (Metal) FULL",        2, "PAUSE",   "Ultrasonic 4 below 15 cm threshold! Empty Metal Bin 04 and notify operator."),
    (9, "UNCERTAIN_OR_BELT_HOLD",  "Uncertain Item / Safety Review",    1, "HOLD",    "Low vision confidence (<0.75) or sensor mismatch — hold mechanical sorting & verify with Gemini Vision."),
]


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def sample_row(sid: int, rng: random.Random) -> list:
    us1 = round(clamp(rng.uniform(18.5, 42.0) + rng.gauss(0, 1.4), 13.8, 45.0), 2)
    us2 = round(clamp(rng.uniform(18.5, 42.0) + rng.gauss(0, 1.4), 13.8, 45.0), 2)
    us3 = round(clamp(rng.uniform(18.5, 42.0) + rng.gauss(0, 1.4), 13.8, 45.0), 2)
    us4 = round(clamp(rng.uniform(18.5, 42.0) + rng.gauss(0, 1.4), 13.8, 45.0), 2)

    if sid == 0:
        ir = 0 if rng.random() > 0.015 else 1
        ind = 0
        spd = round(clamp(rng.gauss(0.5, 1.5), 0.0, 8.0), 1)
        vcls = 0
        vconf = round(clamp(rng.uniform(0.0, 0.28), 0.0, 0.34), 3)
        load = round(clamp(rng.gauss(0.04, 0.03), 0.0, 0.18), 3)
    elif sid == 1:
        ir = 1 if rng.random() > 0.02 else 0
        ind = 0 if rng.random() > 0.01 else 1
        spd = round(clamp(rng.uniform(35.0, 85.0), 25.0, 100.0), 1)
        vcls = 1
        vconf = round(clamp(rng.gauss(0.88, 0.075), 0.68, 0.995), 3)
        load = round(clamp(rng.gauss(0.45, 0.14), 0.15, 0.85), 3)
    elif sid == 2:
        ir = 1 if rng.random() > 0.02 else 0
        ind = 0 if rng.random() > 0.01 else 1
        spd = round(clamp(rng.uniform(35.0, 85.0), 25.0, 100.0), 1)
        vcls = 2
        vconf = round(clamp(rng.gauss(0.87, 0.075), 0.68, 0.995), 3)
        load = round(clamp(rng.gauss(0.58, 0.15), 0.20, 0.92), 3)
    elif sid == 3:
        ir = 1 if rng.random() > 0.02 else 0
        ind = 0
        spd = round(clamp(rng.uniform(35.0, 85.0), 25.0, 100.0), 1)
        vcls = 3
        vconf = round(clamp(rng.gauss(0.86, 0.08), 0.67, 0.995), 3)
        load = round(clamp(rng.gauss(0.35, 0.12), 0.12, 0.75), 3)
    elif sid == 4:
        ir = 1 if rng.random() > 0.02 else 0
        ind = 1 if rng.random() > 0.12 else 0
        spd = round(clamp(rng.uniform(35.0, 90.0), 25.0, 100.0), 1)
        vcls = 4
        vconf = round(clamp(rng.gauss(0.90, 0.07), 0.69, 0.996), 3)
        load = round(clamp(rng.gauss(0.66, 0.14), 0.25, 0.95), 3)
    elif sid == 5:
        us1 = round(clamp(rng.uniform(3.0, 14.8) + rng.gauss(0, 1.1), 2.5, 16.8), 2)
        ir = rng.choice([0, 1]); ind = 0
        spd = round(clamp(rng.uniform(0.0, 45.0), 0.0, 60.0), 1)
        vcls = rng.choice([0, 1, 2, 3, 4]); vconf = round(rng.uniform(0.10, 0.95), 3)
        load = round(clamp(rng.uniform(0.20, 0.90), 0.1, 0.98), 3)
    elif sid == 6:
        us2 = round(clamp(rng.uniform(3.0, 14.8) + rng.gauss(0, 1.1), 2.5, 16.8), 2)
        ir = rng.choice([0, 1]); ind = 0
        spd = round(clamp(rng.uniform(0.0, 45.0), 0.0, 60.0), 1)
        vcls = rng.choice([0, 1, 2, 3, 4]); vconf = round(rng.uniform(0.10, 0.95), 3)
        load = round(clamp(rng.uniform(0.20, 0.90), 0.1, 0.98), 3)
    elif sid == 7:
        us3 = round(clamp(rng.uniform(3.0, 14.8) + rng.gauss(0, 1.1), 2.5, 16.8), 2)
        ir = rng.choice([0, 1]); ind = 0
        spd = round(clamp(rng.uniform(0.0, 45.0), 0.0, 60.0), 1)
        vcls = rng.choice([0, 1, 2, 3, 4]); vconf = round(rng.uniform(0.10, 0.95), 3)
        load = round(clamp(rng.uniform(0.20, 0.90), 0.1, 0.98), 3)
    elif sid == 8:
        us4 = round(clamp(rng.uniform(3.0, 14.8) + rng.gauss(0, 1.1), 2.5, 16.8), 2)
        ir = rng.choice([0, 1]); ind = rng.choice([0, 1])
        spd = round(clamp(rng.uniform(0.0, 45.0), 0.0, 60.0), 1)
        vcls = rng.choice([0, 1, 2, 3, 4]); vconf = round(rng.uniform(0.10, 0.95), 3)
        load = round(clamp(rng.uniform(0.20, 0.90), 0.1, 0.98), 3)
    else:
        ir = 1 if rng.random() > 0.08 else 0
        ind = 0 if rng.random() > 0.15 else 1
        spd = round(clamp(rng.uniform(12.0, 65.0), 5.0, 80.0), 1)
        vcls = rng.choice([0, 1, 2, 3, 4])
        vconf = round(clamp(rng.uniform(0.32, 0.73) + rng.gauss(0, 0.04), 0.25, 0.79), 3)
        load = round(clamp(rng.gauss(0.55, 0.18), 0.20, 0.98), 3)

    return [ir, ind, us1, us2, us3, us4, spd, vcls, vconf, load]


def generate_dataset(per_class: int = 30000, seed: int = 42) -> None:
    rng = random.Random(seed)
    meta = {
        str(sid): {
            "state_id": sid, "state_name": name, "display_name": disp,
            "alert_level": lvl, "servo_target": srv, "advice": adv,
        }
        for sid, name, disp, lvl, srv, adv in ECO_STATES
    }
    cfg.SENSOR_META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    headers = ["timestamp", "state_id", "state_name", "binary_alert"] + SENSOR_FEATURES
    t0 = datetime(2026, 12, 1, 8, 0, 0)
    tick = 0
    with cfg.SENSOR_DATASET_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        for sid, name, _, lvl, _, _ in ECO_STATES:
            bin_alert = 1 if lvl >= 1 else 0
            for _ in range(per_class):
                feats = sample_row(sid, rng)
                ts = (t0 + timedelta(milliseconds=tick * 200)).isoformat(timespec="milliseconds")
                tick += 1
                w.writerow([ts, sid, name, bin_alert] + feats)

    print(f"[OK] Generated {tick:,} rows across {len(ECO_STATES)} Eco Classify states -> {cfg.SENSOR_DATASET_CSV}")


def main():
    ap = argparse.ArgumentParser(description="Eco Classify AI 300,000-Row Sensor Dataset Generator")
    ap.add_argument("--per-class", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    generate_dataset(per_class=args.per_class, seed=args.seed)


if __name__ == "__main__":
    main()
