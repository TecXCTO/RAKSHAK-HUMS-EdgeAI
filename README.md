# RAKSHAK-HUMS: Indigenous Edge-AI Predictive Maintenance System

**RAKSHAK-HUMS** is a ruggedized, non-invasive, offline Edge-AI Health & Usage Monitoring System (HUMS) engineered for legacy and modern military land systems (armoured vehicles, logistics trucks, and tactical field generators).

Built for extreme Indian operational theatres—from **50°C+ Thar Desert dust** to **-40°C high-altitude passes**—it attaches magnetically to any engine or gearbox housing in under 30 seconds and predicts mechanical degradation **24 to 72 hours before catastrophic failure**.

---

## Key Capabilities
* **30-Second Bolt-On Installation:** Non-invasive magnetic mounting; zero vehicle ECU rewiring.
* **100% Offline Sovereign Edge-AI:** Operates without cloud, internet, or RF emissions (EMCON silent mode).
* **Multi-Modal Sensor Fusion:** Combines 3-axis high-frequency vibration (MEMS accelerometer), surface thermal gradients (K-type thermocouple), and acoustic signatures.
* **Dual-Stage Neural Architecture:**
  * **Stage 1 (Autoencoder):** Calibrates to any healthy engine in 15 seconds without needing historical failure datasets.
  * **Stage 2 (Time-Series Transformer Encoder):** Classifies fault modes (*Bearing Wear*, *Rotor Imbalance*, *Thermal Overload*) and estimates **Remaining Useful Life (RUL)**.
* **Built-In Hardware Simulator:** Includes a physics-based synthetic engine generator so evaluators can test the full pipeline without physical hardware attached.

---

## Quickstart Installation

### 1. Clone & Install Dependencies
```bash
git clone https://github.com
cd RAKSHAK-HUMS-EdgeAI
pip install -r requirements.txt
```

### 2. Run Tactical Dashboard (Live Hardware or Built-In Simulator)
```bash
streamlit run dashboard/app.py
```
*Select **"Simulation Mode (No Hardware)"** in the left sidebar to immediately test healthy operation, bearing degradation, and thermal overload alerts.*

---

## Repository Structure
* `firmware/esp32_sensor_node/` — C++ firmware for ESP32-S3 + MPU6050/IIS3DWB + MAX6675 thermocouple.
* `src/signal_processing.py` — Fast Fourier Transform (FFT), RMS, Kurtosis, and Crest Factor feature extractor.
* `src/ai_models.py` — PyTorch Autoencoder & Lightweight Transformer Fault Classifier.
* `src/simulator.py` — Physics-based engine vibration & thermal fault simulator for offline testing.
* `dashboard/app.py` — Real-time Streamlit tactical monitoring console for vehicle commanders and EME workshops.
* `docs/MECHANICAL_SPECS.md` — CNC Aluminum 6061-T6 IP67 enclosure dimensions and MIL-STD ruggedization specs.


# RAKSHAK-HUMS-EdgeAI
Indigenous Edge-AI Predictive Health &amp; Usage Monitoring System (HUMS) for Military Vehicles &amp; Engines — FFT Spectral Analysis + PyTorch Autoencoder &amp; Transformer Architecture.



```
RAKSHAK-HUMS-EdgeAI/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── config/
│   └── system_config.yaml
├── firmware/
│   └── esp32_sensor_node/
│       └── esp32_sensor_node.ino
├── src/
│   ├── __init__.py
│   ├── signal_processing.py
│   ├── ai_models.py
│   ├── serial_ingestion.py
│   └── simulator.py
├── dashboard/
│   └── app.py
└── docs/
    └── MECHANICAL_SPECS.md
```   
