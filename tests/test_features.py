from datetime import datetime, timedelta
import numpy as np

from app.features import extract_features, NUM_FEATURES, FEATURE_NAMES
from app.models import Transaction

ADDRESS = "0xd8dA6BF26964aF9D7eEd9e03E53415D37aA96045"


def make_tx(*, days_ago=100, from_addr=ADDRESS, to_addr="0xA", is_error=False, value_wei=10**18, index=0):
    ts = datetime.now() - timedelta(days=days_ago) + timedelta(seconds=index)
    return Transaction(
        hash=f"0x{index:08x}",
        block_number=1_000_000 + index,
        timestamp=ts,
        from_address=from_addr,
        to_address=to_addr,
        value_wei=value_wei,
        gas_used=21000,
        is_error=is_error,
        contract_address=None,
    )


class TestFeatureShape:
    def test_returns_correct_size(self):
        txs = [make_tx(index=i) for i in range(5)]
        features = extract_features(ADDRESS, txs)
        assert features.shape == (NUM_FEATURES,)

    def test_empty_transactions(self):
        features = extract_features(ADDRESS, [])
        assert features.shape == (NUM_FEATURES,)
        assert np.all(features == 0)

    def test_feature_names_match(self):
        assert len(FEATURE_NAMES) == NUM_FEATURES


class TestFeatureValues:
    def test_error_rate(self):
        txs = [make_tx(is_error=(i < 3), index=i) for i in range(10)]
        features = extract_features(ADDRESS, txs)
        assert 0.25 <= features[4] <= 0.35  # ~30% error rate

    def test_unique_receivers(self):
        txs = [make_tx(to_addr=f"0x{i}", index=i) for i in range(5)]
        features = extract_features(ADDRESS, txs)
        assert features[2] == 5  # 5 unique receivers

    def test_in_out_ratio(self):
        txs = [
            make_tx(from_addr=ADDRESS, index=0),    # outgoing
            make_tx(from_addr="0xOther", index=1),   # incoming
            make_tx(from_addr="0xOther2", index=2),  # incoming
        ]
        features = extract_features(ADDRESS, txs)
        assert features[10] == 2.0  # 2 incoming / 1 outgoing
