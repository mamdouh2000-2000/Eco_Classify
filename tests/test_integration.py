"""Eco Classify AI — Automated Software & Integration Verification Suite."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config as cfg
import database as db
import reports_exporter
from hardware_controller import HardwareController
from vision_engine import HybridVisionEngine


def run_all_tests():
    results = []

    def check(name: str, fn):
        try:
            detail = fn()
            results.append((name, "PASS", detail))
            print(f"[PASS] {name}: {detail}")
        except Exception as exc:
            results.append((name, "FAIL", str(exc)))
            print(f"[FAIL] {name}: {exc}")
            raise

    # 1. Database Init & Leaderboard Points
    def t_db():
        db.init_db()
        u = db.award_points("Jana Salama", "Metal", 25, "Integration test metal can")
        assert u["total_points"] >= 25 and u["metal_count"] >= 1
        lb = db.get_leaderboard(5)
        assert len(lb["users"]) >= 1
        return f"SQLite WAL OK | Top user={lb['users'][0]['name']} ({lb['users'][0]['total_points']} pts)"

    # 2. Fast-Forest Sensor AI Load & All 10 Simulation States
    def t_hw_and_ai():
        hw = HardwareController()
        hw.load_sensor_ai()
        assert hw.fast_fn is not None, "Fast-Forest not loaded"
        assert hw.motor_state == "STOPPED", "Motor must boot STOPPED"
        # Disarmed safety lock test
        blocked = hw.start_conveyor(50, source="test")
        assert not blocked["ok"] and blocked["status"] == "BLOCKED_DISARMED"
        # Trigger all 10 simulation states
        for sid in range(10):
            snap = hw.trigger_simulation_scenario(sid)
            assert snap["simulation_mode"] is True
            assert snap["ultrasonics"]["us3"]["is_simulated"] is True
            assert snap["ultrasonics"]["us4"]["is_simulated"] is True
        # Servo 3 inversion verified
        assert hw.servo_inverted[3] is True
        hw.stop()
        return f"Safety lock OK | 10/10 Simulation states verified | Fast-Forest={snap['sensor_ai']['inference_ms']}ms"

    # 3. Vision Class Mapping (6 -> 4) & Confidence Threshold Separation
    def t_vision():
        ve = HybridVisionEngine()
        assert ve.ai_confidence == 0.35 and ve.sort_min_confidence == 0.75
        assert ve.map_label("Cardboard") == "Paper"
        assert ve.map_label("Aluminum Can") == "Metal"
        assert ve.map_label("PET Bottle") == "Plastic"
        assert ve.map_label("Glass Jar") == "Glass"
        assert ve.map_label("Organic") == "Unknown"
        assert cfg.ROUTING_TABLE["Metal"]["servo_id"] is None
        assert cfg.ROUTING_TABLE["Plastic"]["servo_id"] == 3
        assert cfg.ROUTING_TABLE["Glass"]["servo_id"] == 2
        assert cfg.ROUTING_TABLE["Paper"]["servo_id"] == 1
        return "6->4 mapping & 0.35/0.75 threshold split & routing table (Metal=Pass, S3/S2/S1) verified"

    # 4. Excel 5-Sheet & PDF Report Export
    def t_exports():
        hw = HardwareController()
        hw.load_sensor_ai()
        snap = hw.step_once()
        xf, xb = reports_exporter.build_excel_bytes(snap)
        pf, pb = reports_exporter.build_pdf_bytes(snap)
        assert xf.endswith(".xlsx") and len(xb) > 4000
        assert pf.endswith(".pdf") and pb.startswith(b"%PDF")
        return f"Excel={len(xb):,} bytes | PDF={len(pb):,} bytes"

    check("1. Database & Leaderboard", t_db)
    check("2. Hardware Safety Lock & 10-State Fast-Forest AI", t_hw_and_ai)
    check("3. Vision 6->4 Mapping & Routing Engine", t_vision)
    check("4. 5-Sheet Excel & Executive PDF Exporters", t_exports)

    # Clean test DB so packaged ZIP starts with a pristine database
    for suf in ("", "-wal", "-shm"):
        p = Path(str(cfg.DB_PATH) + suf)
        if p.exists():
            p.unlink()
    print(f"\nALL {len(results)}/{len(results)} INTEGRATION TESTS PASSED!")


if __name__ == "__main__":
    run_all_tests()
