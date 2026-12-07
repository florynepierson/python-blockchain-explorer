"""
Feature engineering: extract numerical features from raw transactions
for the fraud detection model.
"""

from datetime import datetime, timezone
import numpy as np
from app.models import Transaction


def extract_features(address: str, transactions: list[Transaction]) -> np.ndarray:
    """
    Turn a wallet's transaction history into a fixed-size feature vector.

    Features (11 total):
      0  age_days           - days since first transaction
      1  tx_count           - total number of transactions
      2  unique_receivers   - number of distinct addresses sent to
      3  unique_senders     - number of distinct addresses received from
      4  error_rate         - fraction of outgoing txs that failed
      5  avg_value_eth      - mean transaction value (ETH)
      6  std_value_eth      - std of transaction values (ETH)
      7  max_value_eth      - largest single transaction (ETH)
      8  avg_gas            - mean gas used
      9  tx_frequency       - transactions per day
      10 in_out_ratio       - ratio of incoming to outgoing transactions
    """
    if not transactions:
        return np.zeros(11, dtype=np.float32)

    addr = address.lower()
    now = datetime.now(timezone.utc).replace(tzinfo=None)

    timestamps = [tx.timestamp for tx in transactions]
    first_seen = min(timestamps)
    age_days = max((now - first_seen).days, 1)

    outgoing = [tx for tx in transactions if tx.from_address.lower() == addr]
    incoming = [tx for tx in transactions if tx.from_address.lower() != addr]

    unique_receivers = len({tx.to_address for tx in outgoing if tx.to_address})
    unique_senders = len({tx.from_address for tx in incoming})

    error_count = sum(1 for tx in outgoing if tx.is_error)
    error_rate = error_count / len(outgoing) if outgoing else 0.0

    values_eth = np.array([tx.value_wei / 1e18 for tx in transactions], dtype=np.float64)
    avg_value = float(np.mean(values_eth))
    std_value = float(np.std(values_eth))
    max_value = float(np.max(values_eth))

    gas_values = np.array([tx.gas_used for tx in transactions], dtype=np.float64)
    avg_gas = float(np.mean(gas_values))

    tx_frequency = len(transactions) / age_days

    in_out_ratio = len(incoming) / len(outgoing) if outgoing else 0.0

    return np.array([
        age_days,
        len(transactions),
        unique_receivers,
        unique_senders,
        error_rate,
        avg_value,
        std_value,
        max_value,
        avg_gas,
        tx_frequency,
        in_out_ratio,
    ], dtype=np.float32)


FEATURE_NAMES = [
    "age_days",
    "tx_count",
    "unique_receivers",
    "unique_senders",
    "error_rate",
    "avg_value_eth",
    "std_value_eth",
    "max_value_eth",
    "avg_gas",
    "tx_frequency",
    "in_out_ratio",
]

NUM_FEATURES = len(FEATURE_NAMES)
