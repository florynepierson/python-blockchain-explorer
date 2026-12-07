"""
Training script: generates synthetic wallet data and trains the fraud detector.

Synthetic fraud patterns (based on known on-chain fraud signals):
  - Very new wallets with high transaction volume
  - High error rates (failed rug pulls, failed exploits)
  - Extreme value concentration (one huge tx then nothing)
  - Very few unique counterparties (wash trading)

Run: python -m app.train
"""

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from app.features import NUM_FEATURES, FEATURE_NAMES
from app.fraud_model import FraudDetector, MODEL_PATH


def generate_synthetic_data(n_samples: int = 5000, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic wallet feature vectors with fraud labels.
    ~30% fraud, ~70% legitimate.
    """
    rng = np.random.default_rng(seed)

    n_legit = int(n_samples * 0.7)
    n_fraud = n_samples - n_legit

    # Legitimate wallets: older, steady activity, low error rate
    # Ranges intentionally overlap with fraud to create realistic ambiguity
    legit = np.column_stack([
        rng.normal(400, 300, n_legit).clip(5),        # age_days
        rng.normal(150, 120, n_legit).clip(1),        # tx_count
        rng.normal(30, 25, n_legit).clip(1),          # unique_receivers
        rng.normal(20, 18, n_legit).clip(1),          # unique_senders
        rng.beta(1.5, 15, n_legit),                   # error_rate (skewed low)
        rng.lognormal(0.5, 1.2, n_legit),             # avg_value_eth
        rng.lognormal(0.3, 1.0, n_legit),             # std_value_eth
        rng.lognormal(1.5, 1.5, n_legit),             # max_value_eth
        rng.normal(60000, 40000, n_legit).clip(21000), # avg_gas
        rng.lognormal(0.0, 0.8, n_legit),             # tx_frequency
        rng.lognormal(0.2, 0.6, n_legit),             # in_out_ratio
    ]).astype(np.float32)

    # Fraudulent wallets: newer, extreme patterns, but with overlap
    fraud = np.column_stack([
        rng.normal(30, 40, n_fraud).clip(1),           # age_days (skewed new)
        rng.normal(200, 250, n_fraud).clip(1),         # tx_count (bots can be very active)
        rng.normal(6, 8, n_fraud).clip(1),             # unique_receivers (few targets)
        rng.normal(4, 5, n_fraud).clip(1),             # unique_senders (few sources)
        rng.beta(5, 5, n_fraud),                       # error_rate (centered ~0.5)
        rng.lognormal(1.5, 2.0, n_fraud),              # avg_value_eth (extreme)
        rng.lognormal(2.0, 1.5, n_fraud),              # std_value_eth (high variance)
        rng.lognormal(3.0, 2.0, n_fraud),              # max_value_eth (huge spikes)
        rng.normal(100000, 80000, n_fraud).clip(21000), # avg_gas
        rng.lognormal(2.0, 1.0, n_fraud),              # tx_frequency (very active)
        rng.beta(2, 8, n_fraud),                       # in_out_ratio (mostly outgoing)
    ]).astype(np.float32)

    X = np.vstack([legit, fraud])
    y = np.array([0] * n_legit + [1] * n_fraud, dtype=np.float32)

    return X, y


def train(epochs: int = 50, lr: float = 1e-3, batch_size: int = 64):
    """Train the fraud detector and save the model."""
    print(f"Generating synthetic data ({NUM_FEATURES} features)...")
    X, y = generate_synthetic_data()

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )

    # Normalize features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)

    # Save scaler params alongside model
    scaler_path = MODEL_PATH.parent / "scaler.npz"

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    model = FraudDetector()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()

    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        # Train
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(xb)
        train_loss /= len(train_ds)

        # Validate
        model.eval()
        val_loss = 0.0
        correct = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                pred = model(xb)
                val_loss += criterion(pred, yb).item() * len(xb)
                correct += ((pred >= 0.5).float() == yb).sum().item()
        val_loss /= len(val_ds)
        accuracy = correct / len(val_ds)

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  accuracy={accuracy:.2%}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    # Restore best model
    model.load_state_dict(best_state)

    # Final evaluation
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for xb, yb in val_loader:
            all_preds.extend((model(xb) >= 0.5).float().tolist())
            all_labels.extend(yb.tolist())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    print("\n" + "=" * 50)
    print("EVALUATION ON VALIDATION SET")
    print("=" * 50)
    print(f"Samples: {len(all_labels)} ({int(all_labels.sum())} fraud, {int((1 - all_labels).sum())} legit)")
    print()

    tp = int(((all_preds == 1) & (all_labels == 1)).sum())
    fp = int(((all_preds == 1) & (all_labels == 0)).sum())
    fn = int(((all_preds == 0) & (all_labels == 1)).sum())
    tn = int(((all_preds == 0) & (all_labels == 0)).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (tp + tn) / len(all_labels)

    print("Confusion matrix:")
    print(f"              Predicted")
    print(f"              Legit  Fraud")
    print(f"  Actual Legit  {tn:>5}  {fp:>5}")
    print(f"  Actual Fraud  {fn:>5}  {tp:>5}")
    print()
    print(f"Accuracy:  {accuracy:.2%}")
    print(f"Precision: {precision:.2%}")
    print(f"Recall:    {recall:.2%}")
    print(f"F1 Score:  {f1:.2%}")
    print("=" * 50)

    # Save
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    np.savez(scaler_path, mean=scaler.mean_, scale=scaler.scale_)
    print(f"\nModel saved to {MODEL_PATH}")
    print(f"Scaler saved to {scaler_path}")


if __name__ == "__main__":
    train()
