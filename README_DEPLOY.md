# Eco Classify AI v3.0 — Raspberry Pi 4 Standalone + Colab GPU + GitHub Pages 24/7

## Architecture Highlights
- **Zero-Laptop Raspberry Pi 4 Server:** Unified FastAPI + WebSocket server (`app.py`, port `8080`).
- **3-Tier Hybrid AI Vision:** Google Colab GPU YOLO (`Eco_Classify_Colab_GPU_Server.ipynb`) -> Local YOLO (`models/waste/best.pt`) -> Gemini Vision (`gemini-2.5-flash`) cross-verification for low confidence (`< 0.75`) and empty-belt power saving.
- **Pre-Trained 300,000-Row Sensor Edge AI:** Compiled `models/fast_forest_eco.py` (`99.42%` accuracy, `0.0658 ms` latency, 9 high-DPI charts & 10x10 Confusion Matrix in `reports/sensors/`) — runs immediately on Raspberry Pi 4 with **zero training wait**.
- **Verified GPIO Pinout (`config.py`):**
  - Motor L298N: `IN1=GPIO17`, `IN2=GPIO27`, `ENA=GPIO18` (boots safely `STOPPED`)
  - IR Sensor: `GPIO23` (Physical Pin 16)
  - Ultrasonic 1 (Plastic Real): `TRIG=GPIO5`, `ECHO=GPIO6`
  - Ultrasonic 2 (Glass Real): `TRIG=GPIO13`, `ECHO=GPIO16`
  - Ultrasonic 3 & 4 (Paper & Metal): Explicitly badged `SIMULATED DATA`
  - PCA9685 Servos (`0x40`): `S1=CH0 (Paper)`, `S2=CH1 (Glass)`, `S3=CH2 (Plastic, inverted)`; `Metal = Pass-Through (no servo)`
- **Team Portraits:** Place `haneen.jpg`, `jana.jpg`, and `sama.jpg` (or `salma.jpg`) in `web/images/team/`.
- **Colab Vision Reports Slot:** Drop `confusion_matrix_vision.csv`, `vision_metrics.json`, `.png` charts, and `.xlsx` sheets into `reports/vision/`.

## Quick Start on Raspberry Pi 4
```bash
git clone https://github.com/mamdouh2000-2000/Eco_Classify.git
cd Eco_Classify
cp .env.example .env
# Edit .env with your GEMINI_API_KEY / GITHUB_TOKEN / TELEGRAM keys (or save them in Web UI -> 06 Cloud & Setup)
bash setup_pi.sh
bash run_pi.sh
```
