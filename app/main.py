"""
main.py - API FastAPI para predição de risco de defasagem escolar
Associação Passos Mágicos
"""
import os
import sys
import logging

# Garante que app/ e src/ estejam no path independente de onde o uvicorn é chamado
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, "..", "src")
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.abspath(SRC_DIR))

from fastapi import FastAPI
from fastapi.responses import JSONResponse
import uvicorn

from routes import router
from utils import setup_logging

setup_logging(log_file=os.path.join(BASE_DIR, "logs", "api.log"))
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Passos Mágicos - API de Risco de Defasagem",
    description=(
        "API para predição do risco de defasagem escolar de estudantes "
        "da Associação Passos Mágicos. "
        "Modelo: GradientBoosting | F1-Macro: 0.82 | ROC-AUC: 0.91"
    ),
    version="1.0.0",
)

app.include_router(router)


@app.get("/", tags=["Health"])
def root():
    return {"status": "ok", "service": "Passos Mágicos - Defasagem Predictor"}


@app.get("/health", tags=["Health"])
def health():
    return {"status": "healthy"}


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=False)
