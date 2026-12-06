"""
Keep your ESP32 plugged in with the exact same Arduino code running from the previous step,
then save this code as rakshak_dashboard.py:

# streamlit run rakshak_dashboard.py

"""

import time
import serial
import numpy as np
import torch
import torch.nn as nn
import streamlit as st
import plotly.graph_objects as go
from scipy.fft import rfft, rfftfreq
from scipy.stats import kurtosis

# --- PAGE CONFIG ---
st.set_page_config(page_title="RAKSHAK-HUMS | Defence AI", layout="wide")
st.markdown("""
    <style>
    .main { background-color: #0e1117; color: #fafafa; }
    .status-box { padding: 20px; border-radius: 10px; text-align: center; font-size: 24px; font-weight: bold; }
    </style>
""", unsafe_allow_html=True)

st.title("🛡️ RAKSHAK-HUMS | Edge-AI Military Vehicle Health Monitor")
st.caption("Indigenous Predictive Maintenance System | Real-Time FFT & Neural Anomaly Detection")

# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.header("⚙️ System Configuration")
    serial_port = st.text_input("ESP32 COM Port", value="COM3")
    baud_rate = st.selectbox("Baud Rate", [115200, 9600], index=0)
    window_size = st.slider("FFT Window Size (Samples)", 64, 256, 128)
    sampling_rate = 200  # Hz (matches 5ms delay in ESP32 code)
    
    st.divider()
    calibrate_btn = st.button("🚀 Start Calibration & Live Monitoring", type="primary")
    stop_btn = st.button("🛑 Stop System")

# --- NEURAL NETWORK MODEL ---
class VibrationAutoencoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 8),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 32),
            nn.ReLU(),
            nn.Linear(32, input_dim)
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

def extract_features(window_data):
    acc_mag = np.sqrt(window_data[:, 0]**2 + window_data[:, 1]**2 + window_data[:, 2]**2)
    acc_mag = acc_mag - np.mean(acc_mag)
    
    rms = np.sqrt(np.mean(acc_mag**2))
    peak = np.max(np.abs(acc_mag))
    crest = peak / (rms + 1e-6)
    kurt = kurtosis(acc_mag)
    avg_temp = np.mean(window_data[:, 3])
    
    fft_vals = np.abs(rfft(acc_mag))[:32]
    features = np.concatenate(([rms, crest, kurt, avg_temp / 100.0], fft_vals))
    return features.astype(np.float32), acc_mag, fft_vals

def read_window(ser, size):
    samples = []
    while len(samples) < size:
        try:
            line = ser.readline().decode("utf-8").strip()
            parts = line.split(",")
            if len(parts) == 4:
                samples.append([float(x) for x in parts])
        except Exception:
            continue
    return np.array(samples)

# --- DASHBOARD LAYOUT PLACEHOLDERS ---
status_placeholder = st.empty()
col1, col2, col3, col4 = st.columns(4)
metric_rul = col1.empty()
metric_score = col2.empty()
metric_temp = col3.empty()
metric_rms = col4.empty()

chart_col1, chart_col2 = st.columns(2)
wave_chart_placeholder = chart_col1.empty()
fft_chart_placeholder = chart_col2.empty()

# --- EXECUTION LOGIC ---
if calibrate_btn:
    try:
        ser = serial.Serial(serial_port, baud_rate, timeout=1)
        time.sleep(2)
        
        status_placeholder.info("🔄 **CALIBRATING BASELINE:** Keep engine running smoothly for 15 seconds...")
        progress_bar = st.progress(0)
        
        healthy_features = []
        for i in range(20):
            win = read_window(ser, window_size)
            feat, _, _ = extract_features(win)
            healthy_features.append(feat)
            progress_bar.progress((i + 1) / 20)
            
        progress_bar.empty()
        
        # Train Autoencoder
        X_train = torch.tensor(np.array(healthy_features))
        mean = X_train.mean(dim=0, keepdim=True)
        std = X_train.std(dim=0, keepdim=True) + 1e-5
        X_norm = (X_train - mean) / std
        
        model = VibrationAutoencoder(input_dim=X_train.shape[1])
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        criterion = nn.MSELoss()
        
        for _ in range(150):
            optimizer.zero_grad()
            loss = criterion(model(X_norm), X_norm)
            loss.backward()
            optimizer.step()
            
        with torch.no_grad():
            train_errors = torch.mean((model(X_norm) - X_norm)**2, dim=1)
            thresh_warn = float(train_errors.max() * 2.5)
            thresh_crit = float(train_errors.max() * 5.0)
            
        # Live Monitoring Loop
        freqs = rfftfreq(window_size, d=1.0/sampling_rate)[:32]
        
        while not stop_btn:
            win = read_window(ser, window_size)
            feat_np, acc_wave, fft_vals = extract_features(win)
            feat_t = torch.tensor(feat_np).unsqueeze(0)
            feat_norm = (feat_t - mean) / std
            
            with torch.no_grad():
                recon = model(feat_norm)
                score = float(torch.mean((recon - feat_norm)**2))
                
            temp_c = win[-1, 3]
            rms_val = feat_np[0]
            
            # Determine Tactical Health State & RUL
            if score > thresh_crit or temp_c > 75.0:
                status_placeholder.markdown(
                    '<div class="status-box" style="background-color:#7f1d1d; color:#fecaca;">🔴 CRITICAL FAULT DETECTED — IMMEDIATE INSPECTION REQUIRED</div>',
                    unsafe_allow_html=True
                )
                rul_text = "< 2 Hours"
            elif score > thresh_warn or temp_c > 55.0:
                status_placeholder.markdown(
                    '<div class="status-box" style="background-color:#78350f; color:#fde68a;">🟡 WARNING — EARLY BEARING / IMBALANCE DEGRADATION</div>',
                    unsafe_allow_html=True
                )
                rul_text = "~24–48 Hours"
            else:
                status_placeholder.markdown(
                    '<div class="status-box" style="background-color:#14532d; color:#bbf7d0;">🟢 SYSTEM NOMINAL — ENGINE & GEARBOX HEALTHY</div>',
                    unsafe_allow_html=True
                )
                rul_text = "> 500 Hours"
                
            # Update KPI Metrics
            metric_rul.metric("Remaining Useful Life (RUL)", rul_text)
            metric_score.metric("AI Anomaly Score", f"{score:.3f}", delta=f"Thresh: {thresh_warn:.2f}", delta_color="off")
            metric_temp.metric("Block Temperature", f"{temp_c:.1f} °C")
            metric_rms.metric("Vibration RMS", f"{rms_val:.3f} m/s²")
            
            # Plot 1: Time-Domain Vibration Waveform
            fig_wave = go.Figure()
            fig_wave.add_trace(go.Scatter(y=acc_wave, mode='lines', line=dict(color='#38bdf8', width=2)))
            fig_wave.update_layout(title="Live Vibration Time-Waveform", xaxis_title="Samples", yaxis_title="Accel (m/s²)", height=300, template="plotly_dark", margin=dict(l=20, r=20, t=40, b=20))
            wave_chart_placeholder.plotly_chart(fig_wave, use_container_width=True)
            
            # Plot 2: FFT Frequency Spectrum
            fig_fft = go.Figure()
            fig_fft.add_trace(go.Bar(x=freqs, y=fft_vals, marker_color='#f59e0b'))
            fig_fft.update_layout(title="FFT Vibration Frequency Spectrum (Fault Signatures)", xaxis_title="Frequency (Hz)", yaxis_title="Amplitude", height=300, template="plotly_dark", margin=dict(l=20, r=20, t=40, b=20))
            fft_chart_placeholder.plotly_chart(fig_fft, use_container_width=True)
            
    except Exception as e:
        st.error(f"Connection Error: {e}. Check your ESP32 COM port and close Arduino Serial Monitor.")
      
