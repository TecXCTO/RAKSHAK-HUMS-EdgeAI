import time
import numpy as np


class EnginePhysicsSimulator:
    """
    Synthetic diesel engine & gearbox vibration/thermal simulator.
    Allows testing RAKSHAK-HUMS without physical hardware attached.
    """

    def __init__(self, sampling_rate_hz: int = 200):
        self.fs = sampling_rate_hz
        self.t_offset = 0.0
        self.fault_mode = "HEALTHY"

    def set_fault_mode(self, mode: str):
        self.fault_mode = mode

    def read_window(self, window_size: int = 128) -> np.ndarray:
        t = np.arange(window_size) / self.fs + self.t_offset
        self.t_offset += window_size / self.fs

        # Base healthy 1500 RPM diesel engine fundamental (25 Hz) + 2nd harmonic (50 Hz)
        sig_x = 0.35 * np.sin(2 * np.pi * 25.0 * t) + 0.12 * np.sin(2 * np.pi * 50.0 * t)
        sig_y = 0.30 * np.cos(2 * np.pi * 25.0 * t)
        sig_z = 9.81 + 0.20 * np.sin(2 * np.pi * 50.0 * t)
        temp_c = 42.0 + np.random.normal(0, 0.2, size=window_size)

        if self.fault_mode == "EARLY_WEAR":
            # Inject rotor imbalance (25 Hz spike) + high-frequency bearing harmonic (78 Hz)
            sig_x += 0.65 * np.sin(2 * np.pi * 25.0 * t) + 0.45 * np.sin(2 * np.pi * 78.0 * t)
            sig_y += 0.50 * np.sin(2 * np.pi * 78.0 * t)
            temp_c += 18.0

        elif self.fault_mode == "CRITICAL_FAULT":
            # Inject severe bearing spalling impulses + gear mesh resonance (85 Hz) + overheating
            impulses = (np.random.rand(window_size) > 0.88).astype(float) * 3.2
            sig_x += 1.6 * np.sin(2 * np.pi * 85.0 * t) + impulses
            sig_y += 1.4 * np.cos(2 * np.pi * 85.0 * t) - impulses
            temp_c += 48.0

        noise = np.random.normal(0, 0.06, size=(window_size, 3))
        data = np.column_stack((sig_x, sig_y, sig_z)) + noise
        full_frame = np.column_stack((data, temp_c)).astype(np.float32)

        time.sleep(0.15)  # Smooth UI refresh cadence
        return full_frame
      
