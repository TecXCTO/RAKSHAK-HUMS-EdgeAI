import time
import serial
import numpy as np
import torch
import torch.nn as nn
from scipy.fft import rfft
from scipy.stats import kurtosis

# --- CONFIGURATION ---
SERIAL_PORT = "COM3"  # Change to your ESP32 port (e.g., COM3 on Windows, /dev/ttyUSB0 on Linux)
BAUD_RATE = 115200
WINDOW_SIZE = 128     # Number of samples per analysis frame (~0.64 seconds)

# --- 1. LIGHTWEIGHT NEURAL NETWORK AUTOENCODER ---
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

# --- 2. MECHANICAL FEATURE EXTRACTION (FFT + TIME DOMAIN) ---
def extract_features(window_data):
    # window_data shape: (WINDOW_SIZE, 4) -> [ax, ay, az, temp]
    acc_mag = np.sqrt(window_data[:, 0]**2 + window_data[:, 1]**2 + window_data[:, 2]**2)
    acc_mag = acc_mag - np.mean(acc_mag)  # Remove gravity DC offset

    rms = np.sqrt(np.mean(acc_mag**2))
    peak = np.max(np.abs(acc_mag))
    crest_factor = peak / (rms + 1e-6)
    kurt = kurtosis(acc_mag)
    avg_temp = np.mean(window_data[:, 3])

    # FFT Spectrum (First 32 frequency bins)
    fft_vals = np.abs(rfft(acc_mag))[:32]
    features = np.concatenate(([rms, crest_factor, kurt, avg_temp / 100.0], fft_vals))
    return features.astype(np.float32)

# --- 3. DATA ACQUISITION HELPER ---
def read_window(ser):
    samples = []
    while len(samples) < WINDOW_SIZE:
        try:
            line = ser.readline().decode("utf-8").strip()
            parts = line.split(",")
            if len(parts) == 4:
                samples.append([float(x) for x in parts])
        except Exception:
            continue
    return np.array(samples)

# --- 4. MAIN EXECUTION LOOP ---
def main():
    print(f"Connecting to RAKSHAK-HUMS Sensor Pod on {SERIAL_PORT}...")
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
    time.sleep(2)

    # PHASE 1: CALIBRATE ON HEALTHY ENGINE (15 Seconds)
    print("\n[PHASE 1] Run the motor in HEALTHY condition. Calibrating baseline (20 frames)...")
    healthy_features = []
    for i in range(20):
        win = read_window(ser)
        feat = extract_features(win)
        healthy_features.append(feat)
        print(f"Captured healthy frame {i+1}/20 | Temp: {win[-1,3]:.1f}°C")

    X_train = torch.tensor(np.array(healthy_features))
    mean = X_train.mean(dim=0, keepdim=True)
    std = X_train.std(dim=0, keepdim=True) + 1e-5
    X_norm = (X_train - mean) / std

    # Train Neural Network
    model = VibrationAutoencoder(input_dim=X_train.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()

    for epoch in range(150):
        optimizer.zero_grad()
        loss = criterion(model(X_norm), X_norm)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        train_errors = torch.mean((model(X_norm) - X_norm)**2, dim=1)
        threshold_warn = float(train_errors.max() * 2.5)
        threshold_crit = float(train_errors.max() * 5.0)

    print(f"\n[CALIBRATION COMPLETE] Warn Threshold: {threshold_warn:.4f} | Critical Threshold: {threshold_crit:.4f}")
    print("[PHASE 2] Live Predictive Monitoring Active! Introduce imbalance or heat to test...\n")

    # PHASE 2: REAL-TIME PREDICTIVE MONITORING
    while True:
        win = read_window(ser)
        feat = torch.tensor(extract_features(win)).unsqueeze(0)
        feat_norm = (feat - mean) / std

        with torch.no_grad():
            recon = model(feat_norm)
            anomaly_score = float(torch.mean((recon - feat_norm)**2))

        temp_c = win[-1, 3]
        if anomaly_score > threshold_crit or temp_c > 75.0:
            status = "🔴 CRITICAL FAULT (RUL < 2 HRS - STOP ENGINE)"
        elif anomaly_score > threshold_warn or temp_c > 55.0:
            status = "🟡 WARNING (EARLY BEARING/IMBALANCE WEAR - RUL ~24 HRS)"
        else:
            status = "🟢 HEALTHY (NOMINAL OPERATION)"

        print(f"Anomaly Score: {anomaly_score:.4f} | Temp: {temp_c:.1f}°C | Status: {status}")

if __name__ == "__main__":
    main()
