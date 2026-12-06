# RAKSHAK-HUMS: Indigenous Edge-AI Predictive Maintenance System

[![iDEX Open Challenge](https://shields.io)](https://idex.gov.in)
[![Python 3.10+](https://shields.io)](https://python.org)
[![PyTorch Edge-AI](https://shields.io)](https://pytorch.org)
[![License: GPL v3](https://shields.io)](LICENSE)
#[![License: MIT](https://shields.io)](LICENSE)

**RAKSHAK-HUMS** is a ruggedized, non-invasive, 100% offline **Edge-AI Health & Usage Monitoring System (HUMS)** engineered for legacy and modern military vehicles (armoured platforms, heavy logistics trucks, and tactical field generators).

Built for extreme Indian operational theatres—from **50°C+ Thar Desert dust** to **-40°C high-altitude passes**—it attaches magnetically to any engine or gearbox housing in under 30 seconds and predicts mechanical degradation **24 to 72 hours before catastrophic failure**.

---

## System Architecture

![RAKSHAK-HUMS Architecture](docs/architecture_diagram.svg)

```mermaid
flowchart LR
    subgraph S1["1. SENSING LAYER (IP67 Pod)"]
        A1["3-Axis MEMS Accel (6 kHz)<br/>K-Type Thermocouple (600°C)<br/>Acoustic MEMS Sensor"]
    end

    subgraph S2["2. EDGE DSP PIPELINE"]
        A2["Butterworth Band-Pass Filter<br/>Hanning Window + Real FFT<br/>Hilbert Envelope & Kurtosis"]
    end

    subgraph S3["3. SOVEREIGN OFFLINE AI"]
        A3["Stage 1: Autoencoder (15s Calib)<br/>Stage 2: Transformer Classifier<br/>RUL Degradation Estimator"]
    end

    subgraph S4["4. TACTICAL OUTPUT"]
        A4["Cabin Green/Amber/Red LED<br/>24–72 Hr Advance Warning<br/>EME Workshop Spectral UI"]
    end

    S1 --> S2 --> S3 --> S4
```


---

## Key Capabilities
* **30-Second Bolt-On Installation:** Non-invasive high-temp N52SH magnetic mounting; zero vehicle ECU rewiring.
* **100% Offline Sovereign Edge-AI:** Operates without cloud, internet, or RF emissions (EMCON silent mode).
* **Multi-Modal Sensor Fusion:** Combines 3-axis high-frequency vibration (MEMS accelerometer), surface thermal gradients (K-type thermocouple), and acoustic signatures.
* **Dual-Stage Neural Architecture:**
  * **Stage 1 (Autoencoder):** Calibrates to any healthy engine in 15 seconds without needing historical failure datasets.
  * **Stage 2 (Time-Series Transformer Encoder):** Classifies fault modes (*Bearing Wear*, *Rotor Imbalance*, *Thermal Overload*) and estimates **Remaining Useful Life (RUL)**.
* **Built-In Physics Simulator:** Includes a synthetic diesel engine fault generator so evaluators can test the full pipeline without physical hardware attached.

---

## Quickstart & Local Verification

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/TecXCTO/RAKSHAK-HUMS-EdgeAI.git
cd RAKSHAK-HUMS-EdgeAI
pip install -r requirements.txt
or
# pip install pyserial numpy scipy torch streamlit plotly

```
### Verify All Modules Import Cleanly:
Run a quick sanity check in terminal:
```bash
python -c "from src.ai_models import EdgeHealthEngine; from src.simulator import EnginePhysicsSimulator; print('ALL MODULES OK')"

```

### 2. Launch Tactical Dashboard
```bash
streamlit run dashboard/app.py
```
*Select **"Simulation Mode (No Hardware)"** in the left sidebar to test live transitions between `HEALTHY`, `EARLY_WEAR`, and `CRITICAL_FAULT`.*

---

## Repository Structure
* `firmware/esp32_sensor_node/` — C++ firmware for ESP32 + MPU6050 + MAX6675 thermocouple.
* `src/signal_processing.py` — Fast Fourier Transform (FFT), RMS, Kurtosis, and Crest Factor feature extractor.
* `src/ai_models.py` — PyTorch Autoencoder & Lightweight Transformer Fault Classifier.
* `src/simulator.py` — Physics-based engine vibration & thermal fault simulator for offline testing.
* `dashboard/app.py` — Real-time Streamlit tactical monitoring console for vehicle commanders and EME workshops.
* `docs/MECHANICAL_SPECS.md` — CNC Aluminum 6061-T6 IP67 enclosure dimensions and MIL-STD ruggedization specs.
* `docs/architecture_diagram.svg` — High-resolution vector system pipeline diagram.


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
