import numpy as np
import torch
import torch.nn as nn


class VibrationAutoencoder(nn.Module):
    """
    Stage-1 Unsupervised Anomaly Detector:
    Learns healthy engine vibration & thermal manifold in 15 seconds.
    High reconstruction error indicates structural/mechanical deviation.
    """

    def __init__(self, input_dim: int, latent_dim: int = 8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, latent_dim),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.GELU(),
            nn.Linear(32, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class TransformerFaultClassifier(nn.Module):
    """
    Stage-2 Lightweight Transformer Encoder:
    Attends across spectral frequency bands to classify fault mode
    (Healthy, Bearing Spalling, Rotor Imbalance, Thermal Overload).
    """

    def __init__(self, num_features: int, num_classes: int = 4, d_model: int = 16, nhead: int = 2):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=32, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.head = nn.Linear(d_model * num_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, num_features) -> (batch, num_features, 1)
        tokens = self.input_proj(x.unsqueeze(-1))
        encoded = self.transformer(tokens)
        flat = encoded.reshape(encoded.size(0), -1)
        return self.head(flat)


class EdgeHealthEngine:
    """Manages baseline calibration, anomaly scoring, and RUL estimation."""

    def __init__(self, input_dim: int, latent_dim: int = 8, lr: float = 0.01, epochs: int = 150):
        self.model = VibrationAutoencoder(input_dim=input_dim, latent_dim=latent_dim)
        self.lr = lr
        self.epochs = epochs
        self.mean = None
        self.std = None
        self.warn_threshold = 0.5
        self.crit_threshold = 1.0

    def calibrate(self, healthy_feature_matrix: np.ndarray, warn_mult: float = 2.5, crit_mult: float = 5.0):
        X = torch.tensor(healthy_feature_matrix, dtype=torch.float32)
        self.mean = X.mean(dim=0, keepdim=True)
        self.std = X.std(dim=0, keepdim=True) + 1e-5
        X_norm = (X - self.mean) / self.std

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()

        self.model.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            recon = self.model(X_norm)
            loss = criterion(recon, X_norm)
            loss.backward()
            optimizer.step()

        self.model.eval()
        with torch.no_grad():
            errors = torch.mean((self.model(X_norm) - X_norm) ** 2, dim=1)
            base_err = float(errors.max())
            self.warn_threshold = max(base_err * warn_mult, 0.15)
            self.crit_threshold = max(base_err * crit_mult, 0.35)

    def predict(self, feature_vec: np.ndarray, temp_c: float, temp_warn: float = 65.0, temp_crit: float = 85.0) -> dict:
        x_t = torch.tensor(feature_vec, dtype=torch.float32).unsqueeze(0)
        x_norm = (x_t - self.mean) / self.std

        with torch.no_grad():
            recon = self.model(x_norm)
            anomaly_score = float(torch.mean((recon - x_norm) ** 2))

        if anomaly_score > self.crit_threshold or temp_c > temp_crit:
            status = "CRITICAL"
            fault_type = "Severe Bearing Spalling / Thermal Overload" if temp_c > temp_crit else "Severe Mechanical / Gear Tooth Fault"
            rul_hours = "< 2 Hours"
        elif anomaly_score > self.warn_threshold or temp_c > temp_warn:
            status = "WARNING"
            fault_type = "Elevated Thermal Gradient" if temp_c > temp_warn else "Early Rotor Imbalance / Bearing Wear"
            rul_hours = "24 – 48 Hours"
        else:
            status = "HEALTHY"
            fault_type = "Nominal Mechanical Signature"
            rul_hours = "> 500 Hours"

        return {
            "status": status,
            "anomaly_score": anomaly_score,
            "fault_type": fault_type,
            "rul_hours": rul_hours,
        }
      
