import numpy as np
import torch

from app.features import NUM_FEATURES
from app.fraud_model import FraudDetector, FraudPredictor


class TestFraudDetector:
    def setup_method(self):
        self.model = FraudDetector()

    def test_output_shape(self):
        x = torch.randn(1, NUM_FEATURES)
        out = self.model(x)
        assert out.shape == (1,)

    def test_output_range(self):
        x = torch.randn(32, NUM_FEATURES)
        out = self.model(x)
        assert (out >= 0).all() and (out <= 1).all()

    def test_batch_inference(self):
        x = torch.randn(16, NUM_FEATURES)
        out = self.model(x)
        assert out.shape == (16,)


class TestFraudPredictor:
    def setup_method(self):
        model = FraudDetector()
        model.eval()
        self.predictor = FraudPredictor(
            model=model,
            scaler_mean=np.zeros(NUM_FEATURES),
            scaler_scale=np.ones(NUM_FEATURES),
        )

    def test_returns_required_keys(self):
        features = np.random.randn(NUM_FEATURES).astype(np.float32)
        result = self.predictor.predict(features)
        assert "fraud_probability" in result
        assert "prediction" in result
        assert "confidence" in result

    def test_prediction_label(self):
        features = np.random.randn(NUM_FEATURES).astype(np.float32)
        result = self.predictor.predict(features)
        assert result["prediction"] in ("fraud", "legitimate")

    def test_confidence_range(self):
        features = np.random.randn(NUM_FEATURES).astype(np.float32)
        result = self.predictor.predict(features)
        assert 0 <= result["confidence"] <= 1

    def test_normalization_applied(self):
        """Verify that scaler params actually affect the prediction."""
        features = np.ones(NUM_FEATURES, dtype=np.float32) * 100

        result_no_scale = self.predictor.predict(features)

        scaled_predictor = FraudPredictor(
            model=self.predictor.model,
            scaler_mean=np.full(NUM_FEATURES, 100.0),
            scaler_scale=np.ones(NUM_FEATURES),
        )
        result_with_scale = scaled_predictor.predict(features)

        # With mean=100, features become 0 after normalization -> different prediction
        assert result_no_scale["fraud_probability"] != result_with_scale["fraud_probability"]
