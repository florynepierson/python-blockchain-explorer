"""
PyTorch fraud detection model: a small MLP classifier that predicts
whether an Ethereum wallet is fraudulent based on transaction features.
"""

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from app.features import NUM_FEATURES

MODEL_DIR = Path(__file__).parent.parent / "model"
MODEL_PATH = MODEL_DIR / "fraud_detector.pt"
SCALER_PATH = MODEL_DIR / "scaler.npz"


class FraudDetector(nn.Module):
    """
    Two-hidden-layer MLP for binary classification.
    Input: feature vector (NUM_FEATURES,)
    Output: fraud probability (scalar)
    """

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(NUM_FEATURES, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)


class FraudPredictor:
    """Wraps the model + scaler for correct inference."""

    def __init__(self, model: FraudDetector, scaler_mean: np.ndarray, scaler_scale: np.ndarray):
        self.model = model
        self.mean = scaler_mean
        self.scale = scaler_scale

    def predict(self, features: np.ndarray) -> dict:
        normalized = ((features - self.mean) / self.scale).astype(np.float32)
        with torch.no_grad():
            x = torch.tensor(normalized, dtype=torch.float32).unsqueeze(0)
            prob = self.model(x).item()

        return {
            "fraud_probability": round(prob, 4),
            "prediction": "fraud" if prob >= 0.5 else "legitimate",
            "confidence": round(abs(prob - 0.5) * 2, 4),
        }


def load_predictor() -> FraudPredictor | None:
    """Load trained model + scaler from disk. Returns None if not trained yet."""
    if not MODEL_PATH.exists() or not SCALER_PATH.exists():
        return None

    model = FraudDetector()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()

    scaler_data = np.load(SCALER_PATH)
    return FraudPredictor(model, scaler_data["mean"], scaler_data["scale"])
