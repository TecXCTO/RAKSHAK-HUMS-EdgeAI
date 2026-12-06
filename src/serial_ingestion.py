import time
import serial
import numpy as np


class SerialSensorStream:
    """Reads real-time multi-modal telemetry frames from the ESP32 sensor pod."""

    def __init__(self, port: str = "COM3", baud_rate: int = 115200, timeout: float = 1.0):
        self.ser = serial.Serial(port, baud_rate, timeout=timeout)
        time.sleep(2.0)  # Allow ESP32 UART reset stabilization

    def read_window(self, window_size: int = 128) -> np.ndarray:
        samples = []
        while len(samples) < window_size:
            try:
                raw_line = self.ser.readline().decode("utf-8").strip()
                parts = raw_line.split(",")
                if len(parts) == 4:
                    samples.append([float(val) for val in parts])
            except (ValueError, UnicodeDecodeError):
                continue
        return np.array(samples, dtype=np.float32)

    def close(self):
        if self.ser and self.ser.is_open:
            self.ser.close()
          
