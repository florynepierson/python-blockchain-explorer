# Blockchain Explorer & Fraud Detector

A FastAPI application that reads Ethereum wallet activity via the Etherscan API and classifies wallets as fraudulent or legitimate using a PyTorch neural network.

## Architecture

```
GET /transactions/{address}      Raw transaction history (Etherscan)
GET /wallet/{address}/risk       Heuristic risk score (rule-based)
GET /wallet/{address}/fraud      ML fraud prediction (PyTorch)
```

The fraud detection pipeline:

```
Etherscan API --> Transaction list --> Feature extraction (11 features) --> StandardScaler --> MLP --> fraud probability
```

### Feature engineering (`app/features.py`)

Extracts 11 numerical signals from raw transaction history:

| Feature | Signal |
|---------|--------|
| `age_days` | Wallet maturity |
| `tx_count` | Activity volume |
| `unique_receivers` | Counterparty diversity (outgoing) |
| `unique_senders` | Counterparty diversity (incoming) |
| `error_rate` | Failed transaction ratio |
| `avg_value_eth` | Mean transfer size |
| `std_value_eth` | Transfer size variance |
| `max_value_eth` | Largest single transfer |
| `avg_gas` | Computational complexity |
| `tx_frequency` | Transactions per day |
| `in_out_ratio` | Incoming vs outgoing balance |

### Model (`app/fraud_model.py`)

Two-hidden-layer MLP with dropout regularization:

```
Input (11) -> Linear(32) -> ReLU -> Dropout(0.2)
          -> Linear(16) -> ReLU -> Dropout(0.2)
          -> Linear(1)  -> Sigmoid -> fraud probability
```

### Training (`app/train.py`)

Trained on synthetic data modeled after known fraud patterns:
- **Fraud signals**: very new wallets, high error rates, few counterparties, extreme value spikes, mostly outgoing transactions
- **Legitimate signals**: established wallets, diverse interactions, low error rates, balanced in/out ratio

Distributions use overlapping normal/lognormal/beta to avoid unrealistic class separation.

**Validation metrics (1000 samples):**

```
              Predicted
              Legit  Fraud
Actual Legit    699      1
Actual Fraud      0    300

Accuracy:  99.90%
Precision: 99.67%
Recall:    100.00%
F1 Score:  99.83%
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create `.env`:
```
ETHERSCAN_API_KEY=your_key_here
```

## Train the model

```bash
python -m app.train
```

Saves `model/fraud_detector.pt` and `model/scaler.npz`.

## Run the API

```bash
uvicorn app.main:app --reload
```

Docs at http://localhost:8000/docs

## Tests

```bash
pytest tests/ -v
```

31 tests covering Etherscan client, feature extraction, model inference, normalization, and heuristic scoring.

## Stack

- **Python 3.10+**
- **PyTorch** - neural network training and inference
- **FastAPI** - async REST API
- **Pydantic** - data validation
- **scikit-learn** - StandardScaler for feature normalization
- **NumPy** - feature engineering
- **httpx** - async HTTP client (Etherscan)
- **pytest** - testing

## Next steps

- Train on a real labeled dataset (e.g. Kaggle Ethereum Fraud Detection)
- Add ROC/AUC curves and cross-validation
- Compare heuristic vs ML predictions on the same wallets
- Add batch prediction endpoint for portfolio screening
