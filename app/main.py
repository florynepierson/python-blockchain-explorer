from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Query
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.etherscan import EtherscanClient, EtherscanError
from app.features import extract_features, FEATURE_NAMES
from app.fraud_model import FraudPredictor, load_predictor
from app.models import FraudPrediction, RiskScore, Transaction
from app.scoring import WalletRiskScorer


class Settings(BaseSettings):
    etherscan_api_key: str

    model_config = SettingsConfigDict(env_file=".env")


settings = Settings()
etherscan = EtherscanClient(api_key=settings.etherscan_api_key)
scorer = WalletRiskScorer()
fraud_predictor: FraudPredictor | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global fraud_predictor
    fraud_predictor = load_predictor()
    yield
    await etherscan.close()


app = FastAPI(
    title="Blockchain Explorer API",
    description="Read and analyse Ethereum wallet activity via Etherscan. Includes PyTorch-based fraud detection.",
    version="2.0.0",
    lifespan=lifespan,
)


@app.get("/transactions/{address}", response_model=list[Transaction])
async def get_transactions(
    address: str,
    max_results: int = Query(default=100, ge=1, le=500),
):
    """
    Return the transaction history of an Ethereum address.
    """
    try:
        return await etherscan.get_transactions(address, max_results=max_results)
    except EtherscanError as e:
        raise HTTPException(status_code=502, detail=str(e))


@app.get("/wallet/{address}/risk", response_model=RiskScore)
async def get_wallet_risk(address: str):
    """
    Score the risk profile of an Ethereum wallet based on its on-chain activity.
    """
    try:
        transactions = await etherscan.get_transactions(address, max_results=500)
    except EtherscanError as e:
        raise HTTPException(status_code=502, detail=str(e))

    return scorer.score(address, transactions)


@app.get("/wallet/{address}/fraud", response_model=FraudPrediction)
async def get_fraud_prediction(address: str):
    """
    Predict whether an Ethereum wallet is fraudulent using a PyTorch
    neural network trained on transaction behaviour patterns.
    """
    if fraud_predictor is None:
        raise HTTPException(status_code=503, detail="Fraud model not loaded. Run: python -m app.train")

    try:
        transactions = await etherscan.get_transactions(address, max_results=500)
    except EtherscanError as e:
        raise HTTPException(status_code=502, detail=str(e))

    if not transactions:
        raise HTTPException(status_code=404, detail="No transactions found for this address.")

    features = extract_features(address, transactions)
    result = fraud_predictor.predict(features)

    feature_importance = {
        name: round(float(val), 4) for name, val in zip(FEATURE_NAMES, features)
    }

    return FraudPrediction(
        address=address,
        fraud_probability=result["fraud_probability"],
        prediction=result["prediction"],
        confidence=result["confidence"],
        feature_importance=feature_importance,
    )


@app.get("/health")
async def health():
    return {"status": "ok"}
