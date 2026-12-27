"""Eco Classify AI — Multi-Sheet Excel (.xlsx) & Executive PDF (.pdf) Report Exporter."""
from __future__ import annotations

import io
from datetime import datetime
from typing import Any

import config as cfg
import database as db


def build_excel_bytes(hw_snapshot: dict[str, Any]) -> tuple[str, bytes]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"Eco_Classify_AI_Report_{stamp}.xlsx"
    metrics = db.get_metrics()
    dets = db.get_detections(500)
    tels = db.get_telemetry_history(500)
    lb = db.get_leaderboard(50)
    events = db.get_events(300)

    import openpyxl
    from openpyxl.styles import Font, PatternFill

    wb = openpyxl.Workbook()
    hdr_fill = PatternFill("solid", fgColor="0B2B3A")
    hdr_font = Font(bold=True, color="7CF2C7")
    title_font = Font(bold=True, size=14, color="0B2B3A")

    def style_hdr(ws, row_i: int, cols: list[str]):
        for c_i, val in enumerate(cols, 1):
            cell = ws.cell(row=row_i, column=c_i, value=val); cell.fill = hdr_fill; cell.font = hdr_font

    def autofit(ws):
        for col in ws.columns:
            mx = max(len(str(c.value or "")) for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(44, max(12, mx + 3))

    ws1 = wb.active; ws1.title = "Executive Summary"
    ws1["A1"] = "ECO CLASSIFY AI — SMART WASTE SORTING & IOT REPORT"; ws1["A1"].font = title_font
    ws1["A2"] = f"Generated: {datetime.now().isoformat(timespec='seconds')} | STEM Menofia Group 20311"
    style_hdr(ws1, 4, ["Metric", "Live Value", "Notes"])
    for r in [
        ("Operation Mode", hw_snapshot.get("mode", "—"), "REAL HARDWARE vs SIMULATION"),
        ("Total Live Detections", metrics["total_detections"], "Recorded in local SQLite"),
        ("Total Mechanically Sorted", metrics["total_sorted"], "Confirmed >= SORT_MIN_CONFIDENCE (0.75)"),
        ("Uncertain / Held Items", metrics["total_uncertain"], "Safety lock prevents random servo motion"),
        ("Average Response Time (ms)", metrics["avg_response_ms"] or "N/A", "Live inference latency"),
        ("Total Recycling Points", metrics["total_points_awarded"], "Metal=25, Glass=15, Plastic=10, Paper=8"),
        ("Baseline AI Accuracy (2026)", f"{cfg.REPORTED_BASELINE_METRICS['ai_accuracy_pct']}% (26/30)", "Separate from live detections"),
        ("Baseline Sorting Success (2026)", f"{cfg.REPORTED_BASELINE_METRICS['sorting_success_pct']}% (14/15)", "Separate from live detections"),
        ("Baseline IoT Success (2026)", f"{cfg.REPORTED_BASELINE_METRICS['iot_success_pct']}% (29/30)", "Separate from live detections"),
    ]:
        ws1.append(list(r))
    autofit(ws1)

    ws2 = wb.create_sheet("Detections & Sorting")
    style_hdr(ws2, 1, ["ID", "Timestamp", "Source", "Engine", "Raw Label", "Final Category", "Confidence", "Response ms", "Decision", "Route", "Servo", "Executed", "Status", "User", "Points", "Notes"])
    for d in dets:
        ws2.append([d["id"], d["timestamp"], d["source"], d["engine"], d["raw_label"], d["final_category"], round(d["confidence"], 4), round(d["response_ms"], 1), d["decision"], d["route_action"], d["servo_id"], bool(d["executed"]), d["execution_status"], d["user_name"], d["points_awarded"], d["notes"]])
    autofit(ws2)

    ws3 = wb.create_sheet("Sensor Telemetry")
    style_hdr(ws3, 1, ["Timestamp", "Mode", "IR", "Inductive", "US1 Plastic (cm)", "US2 Glass (cm)", "US3 Paper Sim (cm)", "US4 Metal Sim (cm)", "Motor", "Speed %", "Sensor AI State", "AI Conf"])
    for t in tels:
        ws3.append([t["timestamp"], t["mode"], t["ir_triggered"], t["inductive_metal"], t["us1_cm"], t["us2_cm"], t["us3_cm"], t["us4_cm"], t["motor_state"], t["motor_speed"], t["ai_state_name"], t["ai_confidence"]])
    autofit(ws3)

    ws4 = wb.create_sheet("Recycling Leaderboard")
    style_hdr(ws4, 1, ["Rank", "User", "Badge", "Total Points", "Items", "Metal", "Glass", "Plastic", "Paper", "Last Active"])
    for u in lb["users"]:
        ws4.append([u["rank"], u["name"], u["badge"], u["total_points"], u["items_count"], u["metal_count"], u["glass_count"], u["plastic_count"], u["paper_count"], u["last_active"]])
    autofit(ws4)

    ws5 = wb.create_sheet("System Events")
    style_hdr(ws5, 1, ["Timestamp", "Event Type", "Category / Device", "Confidence", "Response ms", "Result", "Details"])
    for e in events:
        ws5.append([e["timestamp"], e["event_type"], e["category_or_device"], e["confidence"], e["response_ms"], e["result"], e["details"]])
    autofit(ws5)

    buf = io.BytesIO(); wb.save(buf)
    return fname, buf.getvalue()


def build_pdf_bytes(hw_snapshot: dict[str, Any]) -> tuple[str, bytes]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"Eco_Classify_AI_Summary_{stamp}.pdf"
    metrics = db.get_metrics()
    lb = db.get_leaderboard(10)
    dets = db.get_detections(15)

    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=36, rightMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("<b>ECO CLASSIFY AI — Daily Operations & Recycling Impact Report</b>", styles["Title"]),
        Paragraph(f"STEM Menofia · Group 20311 · Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} · Mode: {hw_snapshot.get('mode', 'LIVE')}", styles["Normal"]),
        Spacer(1, 12),
        Paragraph("<b>1. Live Operations & Material Breakdown</b>", styles["Heading2"]),
    ]

    t1 = Table([
        ["Metric", "Value", "Category", "Count"],
        ["Total Live Detections", str(metrics["total_detections"]), "Plastic (Servo 3 / 10pt)", str(metrics["by_category"].get("Plastic", 0))],
        ["Mechanically Sorted", str(metrics["total_sorted"]), "Glass (Servo 2 / 15pt)", str(metrics["by_category"].get("Glass", 0))],
        ["Uncertain / Held", str(metrics["total_uncertain"]), "Paper (Servo 1 / 8pt)", str(metrics["by_category"].get("Paper", 0))],
        ["Total Points Awarded", str(metrics["total_points_awarded"]), "Metal (Pass-Through / 25pt)", str(metrics["by_category"].get("Metal", 0))],
    ], colWidths=[150, 80, 170, 80])
    t1.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0b2b3a")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#7cf2c7")), ("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 9)]))
    story.extend([t1, Spacer(1, 12), Paragraph("<b>2. Bin Capacity Telemetry (4 Streams)</b>", styles["Heading2"])])

    t2_data = [["Bin", "Distance (cm)", "Fill %", "Status", "Data Source"]]
    for uk, u in hw_snapshot.get("ultrasonics", {}).items():
        t2_data.append([u["bin"], str(u["distance_cm"] if u["distance_cm"] is not None else "—"), f"{u['fill_pct']}%" if u["fill_pct"] is not None else "—", "FULL ALERT" if u["full"] else u["status"], "SIMULATED DATA" if u["is_simulated"] else "LIVE HARDWARE"])
    t2 = Table(t2_data, colWidths=[130, 80, 60, 110, 100])
    t2.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0b2b3a")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 8.5)]))
    story.extend([t2, Spacer(1, 12), Paragraph("<b>3. Recycling Leaderboard (Top Contributors)</b>", styles["Heading2"])])

    t3_data = [["Rank", "Recycler", "Badge", "Points", "Items", "M / G / Pl / Pa"]]
    for u in lb["users"][:8]:
        t3_data.append([f"#{u['rank']}", u["name"], u["badge"], str(u["total_points"]), str(u["items_count"]), f"{u['metal_count']}/{u['glass_count']}/{u['plastic_count']}/{u['paper_count']}"])
    t3 = Table(t3_data, colWidths=[45, 115, 115, 55, 50, 100])
    t3.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0b2b3a")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#58e7e1")), ("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 8.5)]))
    story.extend([t3, Spacer(1, 12), Paragraph("<b>4. Recent Detections</b>", styles["Heading2"])])

    t4_data = [["Time", "Category", "Conf", "Engine", "Decision", "User (+Pts)"]]
    for d in dets[:10]:
        t4_data.append([d["timestamp"][-8:], d["final_category"], f"{d['confidence']*100:.1f}%", d["engine"][:22], d["decision"], f"{d['user_name']} (+{d['points_awarded']})"])
    t4 = Table(t4_data, colWidths=[60, 70, 48, 125, 92, 85])
    t4.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0b2b3a")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 8)]))
    story.append(t4)
    doc.build(story)
    return fname, buf.getvalue()
