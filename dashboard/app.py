import os
import sys
import yaml
import numpy as np
import streamlit as st
import plotly.graph_objects as go

# Add project root to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.signal_processing import extract_mechanical_features, get_frequency_axis
from src.ai_models import EdgeHealthEngine
from src.serial_ingestion import SerialSensorStream
from src.simulator import EnginePhysicsSimulator

# Load YAML configuration
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "config", "system_config.yaml")
with open(CONFIG_PATH, "r") as f:
    CFG = yaml.safe_load(f)

st.set_page_config(page_title="RAKSHAK-HUMS | Defence Edge-AI", layout="wide")
st.markdown(
    """
    <style>
    .status-banner { padding: 18px; border-radius: 8px; text-align: center; font-size: 22px; font-weight: 700; margin-bottom: 16px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🛡️ RAKSHAK-HUMS | Tactical Vehicle & Engine Health Monitor")
st.caption("Indigenous Edge-AI Predictive Maintenance | Offline FFT + Neural Anomaly Detection")

# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.header("⚙️ System Mode")
    data_source = st.radio(
        "Input Telemetry Source",
        ["Simulation Mode (No Hardware)", "Live ESP32 Hardware (USB Serial)"],
    )

    if data_source == "Live ESP32 Hardware (USB Serial)":
        serial_port = st.text_input("ESP32 Serial Port", value=CFG["hardware"]["default_serial_port"])
        baud_rate = CFG["hardware"]["baud_rate"]
    else:
        sim_condition = st.selectbox(
            "Inject Engine Test Condition",
            ["HEALTHY", "EARLY_WEAR", "CRITICAL_FAULT"],
        )

    st.divider()
    start_btn = st.button("🚀 Calibrate & Start Monitoring", type="primary", use_container_width=True)
    stop_btn = st.button("🛑 Stop System", use_container_width=True)

# --- MAIN TELEMETRY DISPLAY ---
banner_slot = st.empty()
k1, k2, k3, k4 = st.columns(4)
kpi_rul = k1.empty()
kpi_score = k2.empty()
kpi_temp = k3.empty()
kpi_diag = k4.empty()

c1, c2 = st.columns(2)
plot_wave = c1.empty()
plot_fft = c2.empty()

if start_btn:
    win_size = CFG["system"]["window_size_samples"]
    fs = CFG["system"]["sampling_rate_hz"]
    fft_bins = CFG["system"]["fft_bins"]
    cal_frames = CFG["thresholds"]["calibration_frames"]

    try:
        if data_source == "Live ESP32 Hardware (USB Serial)":
            stream = SerialSensorStream(port=serial_port, baud_rate=baud_rate)
        else:
            stream = EnginePhysicsSimulator(sampling_rate_hz=fs)
            stream.set_fault_mode("HEALTHY")

        banner_slot.info("🔄 **CALIBRATING BASELINE:** Learning nominal engine vibration & thermal signature...")
        prog = st.progress(0)

        healthy_feats = []
        for idx in range(cal_frames):
            win = stream.read_window(win_size)
            feat, _, _ = extract_mechanical_features(win, fft_bins=fft_bins)
            healthy_feats.append(feat)
            prog.progress((idx + 1) / cal_frames)
        prog.empty()

        engine = EdgeHealthEngine(
            input_dim=healthy_feats[0].shape[0],
            latent_dim=CFG["model"]["latent_dim"],
            lr=CFG["model"]["learning_rate"],
            epochs=CFG["model"]["training_epochs"],
        )
        engine.calibrate(
            np.array(healthy_feats),
            warn_mult=CFG["thresholds"]["warn_multiplier"],
            crit_mult=CFG["thresholds"]["critical_multiplier"],
        )

        freqs = get_frequency_axis(win_size, fs, fft_bins)

        while not stop_btn:
            if data_source == "Simulation Mode (No Hardware)":
                stream.set_fault_mode(sim_condition)

            win = stream.read_window(win_size)
            feat, acc_wave, fft_vals = extract_mechanical_features(win, fft_bins=fft_bins)
            temp_c = float(win[-1, 3])

            result = engine.predict(
                feat,
                temp_c=temp_c,
                temp_warn=CFG["thresholds"]["temp_warn_celsius"],
                temp_crit=CFG["thresholds"]["temp_critical_celsius"],
            )

            # Render Status Banner
            if result["status"] == "CRITICAL":
                banner_slot.markdown(
                    '<div class="status-banner" style="background:#7f1d1d; color:#fecaca;">🔴 CRITICAL FAULT DETECTED — HALT ENGINE & INSPECT</div>',
                    unsafe_allow_html=True,
                )
            elif result["status"] == "WARNING":
                banner_slot.markdown(
                    '<div class="status-banner" style="background:#78350f; color:#fde68a;">🟡 WARNING — EARLY MECHANICAL DEGRADATION DETECTED</div>',
                    unsafe_allow_html=True,
                )
            else:
                banner_slot.markdown(
                    '<div class="status-banner" style="background:#14532d; color:#bbf7d0;">🟢 SYSTEM NOMINAL — ENGINE & TRANSMISSION HEALTHY</div>',
                    unsafe_allow_html=True,
                )

            kpi_rul.metric("Remaining Useful Life", result["rul_hours"])
            kpi_score.metric("AI Anomaly Score", f"{result['anomaly_score']:.3f}")
            kpi_temp.metric("Housing Temp", f"{temp_c:.1f} °C")
            kpi_diag.metric("Diagnosis", result["fault_type"])

            # Waveform Plot
            fig_w = go.Figure()
            fig_w.add_trace(go.Scatter(y=acc_wave, mode="lines", line=dict(color="#38bdf8", width=2)))
            fig_w.update_layout(
                title="Live Acceleration Waveform (m/s²)",
                height=300,
                template="plotly_dark",
                margin=dict(l=20, r=20, t=40, b=20),
            )
            plot_wave.plotly_chart(fig_w, use_container_width=True)

            # FFT Spectrum Plot
            fig_f = go.Figure()
            fig_f.add_trace(go.Bar(x=freqs, y=fft_vals, marker_color="#f59e0b"))
            fig_f.update_layout(
                title="FFT Spectral Harmonics (Hz)",
                height=300,
                template="plotly_dark",
                margin=dict(l=20, r=20, t=40, b=20),
            )
            plot_fft.plotly_chart(fig_f, use_container_width=True)

    except Exception as exc:
        st.error(f"System Error: {exc}")
          
