import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.stats import kurtosis


def extract_mechanical_features(window_data: np.ndarray, fft_bins: int = 32):
    """
    Extracts time-domain and frequency-domain mechanical health features.
    
    Args:
        window_data: np.ndarray of shape (N, 4) -> [ax, ay, az, temp_c]
        fft_bins: Number of low-to-mid frequency FFT bins to retain
        
    Returns:
        features (np.ndarray): 1D feature vector for neural network input
        acc_mag (np.ndarray): Gravity-compensated acceleration magnitude waveform
        fft_spectrum (np.ndarray): Single-sided FFT amplitude spectrum
    """
    # Compute 3-axis resultant vibration magnitude and strip DC gravity offset
    acc_mag = np.sqrt(
        window_data[:, 0] ** 2 + window_data[:, 1] ** 2 + window_data[:, 2] ** 2
    )
    acc_mag = acc_mag - np.mean(acc_mag)

    # Time-domain statistical indicators of mechanical wear
    rms = float(np.sqrt(np.mean(acc_mag ** 2)))
    peak = float(np.max(np.abs(acc_mag)))
    crest_factor = peak / (rms + 1e-6)
    kurt = float(kurtosis(acc_mag))
    avg_temp = float(np.mean(window_data[:, 3]))

    # Frequency-domain spectral decomposition (Hanning window reduces spectral leakage)
    hanning_win = np.hanning(len(acc_mag))
    fft_spectrum = np.abs(rfft(acc_mag * hanning_win))[:fft_bins]

    # Concatenate normalized mechanical indicators + spectral bins
    time_features = np.array([rms, crest_factor, kurt, avg_temp / 100.0], dtype=np.float32)
    features = np.concatenate((time_features, fft_spectrum.astype(np.float32)))

    return features, acc_mag, fft_spectrum


def get_frequency_axis(window_size: int, sampling_rate_hz: int, fft_bins: int = 32) -> np.ndarray:
    """Returns frequency axis in Hz corresponding to FFT bins."""
    return rfftfreq(window_size, d=1.0 / sampling_rate_hz)[:fft_bins]
  
