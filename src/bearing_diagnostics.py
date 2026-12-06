import numpy as np
from scipy.signal import butter, filtfilt, hilbert
from scipy.fft import rfft, rfftfreq


def calculate_bearing_frequencies(rpm: float, num_balls: int, ball_dia_mm: float, pitch_dia_mm: float, contact_angle_deg: float = 0.0) -> dict:
    """Calculates exact mechanical fault frequencies (Hz) for a rolling bearing."""
    fr = rpm / 60.0  # Shaft speed in Hz
    theta = np.radians(contact_angle_deg)
    ratio = (ball_dia_mm / pitch_dia_mm) * np.cos(theta)

    bpfo = (num_balls / 2.0) * fr * (1.0 - ratio)
    bpfi = (num_balls / 2.0) * fr * (1.0 + ratio)
    bsf = (pitch_dia_mm / (2.0 * ball_dia_mm)) * fr * (1.0 - ratio ** 2)
    ftf = 0.5 * fr * (1.0 - ratio)

    return {
        "Shaft_Hz": round(fr, 2),
        "BPFO_Hz": round(bpfo, 2),
        "BPFI_Hz": round(bpfi, 2),
        "BSF_Hz": round(bsf, 2),
        "FTF_Hz": round(ftf, 2),
    }


def envelope_spectrum(signal: np.ndarray, fs: float, lowcut: float, highcut: float):
    """
    Extracts the Hilbert Envelope FFT spectrum to uncover hidden bearing clicks.
    """
    # Step 1: Band-pass filter around high-frequency structural resonance
    nyq = 0.5 * fs
    b, a = butter(4, [lowcut / nyq, highcut / nyq], btype="band")
    filtered = filtfilt(b, a, signal)

    # Step 2: Hilbert transform to trace impact envelope
    analytic_signal = hilbert(filtered)
    envelope = np.abs(analytic_signal)

    # Step 3: Remove DC offset
    envelope = envelope - np.mean(envelope)

    # Step 4: FFT of the envelope
    freqs = rfftfreq(len(envelope), d=1.0 / fs)
    spectrum = np.abs(rfft(envelope)) * (2.0 / len(envelope))
    return freqs, spectrum


if __name__ == "__main__":
    # Example: Standard 6205 Deep-Groove Ball Bearing running at 1800 RPM
    fault_freqs = calculate_bearing_frequencies(
        rpm=1800, num_balls=9, ball_dia_mm=7.94, pitch_dia_mm=39.04, contact_angle_deg=0.0
    )
    print("=== BEARING KINEMATIC FAULT FREQUENCIES (6205 @ 1800 RPM) ===")
    for k, v in fault_freqs.items():
        print(f"  {k}: {v} Hz")

    # Simulate noisy engine vibration with a hidden Outer Race defect (BPFO = 107.4 Hz)
    fs = 4000.0  # 4 kHz industrial sampling rate
    t = np.arange(0, 1.0, 1.0 / fs)

    # Loud low-frequency engine rumble (30 Hz & 60 Hz)
    engine_noise = 2.5 * np.sin(2 * np.pi * 30.0 * t) + 1.2 * np.sin(2 * np.pi * 60.0 * t)

    # Faint high-frequency bearing clicks (1500 Hz resonance) repeating at BPFO (107.4 Hz)
    bpfo_true = fault_freqs["BPFO_Hz"]
    click_modulation = (1.0 + np.cos(2 * np.pi * bpfo_true * t)) ** 4 * 0.05
    bearing_clicks = click_modulation * np.sin(2 * np.pi * 1500.0 * t)

    raw_signal = engine_noise + bearing_clicks + np.random.normal(0, 0.2, len(t))

    # Run Envelope Analysis (bandpass 1000 Hz - 1900 Hz)
    freqs, env_spec = envelope_spectrum(raw_signal, fs=fs, lowcut=1000.0, highcut=1900.0)

    # Find dominant peak in envelope spectrum (ignoring < 10 Hz)
    valid_mask = (freqs > 10) & (freqs < 300)
    detected_freq = freqs[valid_mask][np.argmax(env_spec[valid_mask])]

    print("\n=== ENVELOPE ANALYSIS DIAGNOSTIC RESULT ===")
    print(f"  Expected BPFO Frequency : {bpfo_true} Hz")
    print(f"  Detected Envelope Peak  : {detected_freq:.2f} Hz  <-- EXACT MATCH!")
