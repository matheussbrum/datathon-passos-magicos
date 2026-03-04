"""
utils.py - Funções auxiliares
"""
import os
import json
import logging
import joblib
from datetime import datetime

logger = logging.getLogger(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "../app/model/model.joblib")


def load_model(path: str = MODEL_PATH):
    """Carrega modelo serializado."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Modelo não encontrado: {path}")
    artifact = joblib.load(path)
    logger.info("Modelo carregado: %s", artifact.get("model_name"))
    return artifact


def setup_logging(log_level: str = "INFO", log_file: str = "app/logs/api.log"):
    """Configura logging estruturado."""
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file),
        ],
    )


def log_prediction(ra: str, features: dict, prediction: int,
                   probability: float, log_file: str = "app/logs/predictions.jsonl"):
    """Persiste previsões para monitoramento de drift."""
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    record = {
        "timestamp": datetime.utcnow().isoformat(),
        "ra": ra,
        "features": features,
        "prediction": prediction,
        "probability": round(probability, 4),
    }
    with open(log_file, "a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_prediction_log(log_file: str = "app/logs/predictions.jsonl") -> list:
    """Lê o log de previsões."""
    if not os.path.exists(log_file):
        return []
    with open(log_file) as f:
        return [json.loads(line) for line in f if line.strip()]
