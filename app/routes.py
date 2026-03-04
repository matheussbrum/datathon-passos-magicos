"""
routes.py - Endpoints da API
"""
import os
import sys
import logging
from typing import Optional

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "src"))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, SRC_DIR)

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
import pandas as pd

from utils import load_model, log_prediction, read_prediction_log
from feature_engineering import (
    encode_fase, encode_pedra, encode_genero, encode_instituicao,
    create_composite_features, get_feature_columns
)

logger = logging.getLogger(__name__)
router = APIRouter()

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model/model.joblib")

# Carrega modelo uma vez na inicialização
try:
    _artifact = load_model(MODEL_PATH)
    _model = _artifact["model"]
    _features = _artifact["features"]
    logger.info("Modelo carregado: %s | Features: %s", _artifact["model_name"], _features)
except Exception as e:
    logger.error("Falha ao carregar modelo: %s", e)
    _model = None
    _features = []


class StudentInput(BaseModel):
    """Dados de entrada de um estudante para predição."""
    ra: Optional[str] = Field(None, description="Registro do aluno (para log)")
    fase: str = Field(..., description="Fase atual (ex: ALFA, Fase 1 ... Fase 8)")
    pedra: str = Field(..., description="Classificação da pedra (Ametista, Topázio, Quartzo, Ágata)")
    genero: str = Field(..., description="Gênero (Masculino/Feminino ou Menino/Menina)")
    instituicao: str = Field(..., description="Instituição de ensino")
    idade: float = Field(..., ge=5, le=30, description="Idade do aluno")
    ano_ingresso: float = Field(..., description="Ano de ingresso no programa")
    ano_ref: int = Field(2024, description="Ano de referência para calcular tempo no programa")
    iaa: float = Field(..., ge=0, le=10, description="Índice de Auto Avaliação")
    ieg: float = Field(..., ge=0, le=10, description="Índice de Engajamento")
    ips: float = Field(..., ge=0, le=10, description="Índice Psicossocial")
    ida: float = Field(..., ge=0, le=10, description="Índice de Aprendizagem")
    mat: Optional[float] = Field(None, ge=0, le=10, description="Nota de Matemática")
    por: Optional[float] = Field(None, ge=0, le=10, description="Nota de Português")
    ing: Optional[float] = Field(None, ge=0, le=10, description="Nota de Inglês")

    class Config:
        json_schema_extra = {
            "example": {
                "ra": "RA-999",
                "fase": "Fase 3",
                "pedra": "Topázio",
                "genero": "Masculino",
                "instituicao": "Pública",
                "idade": 14,
                "ano_ingresso": 2019,
                "ano_ref": 2024,
                "iaa": 6.5,
                "ieg": 5.8,
                "ips": 7.0,
                "ida": 5.5,
                "mat": 6.0,
                "por": 5.5,
                "ing": 4.0
            }
        }


class PredictionOutput(BaseModel):
    ra: Optional[str]
    defasagem_prevista: int
    probabilidade_defasagem: float
    risco: str
    descricao: str


def _prepare_features(data: StudentInput) -> pd.DataFrame:
    """Converte input para DataFrame com features do modelo."""
    row = {
        "Fase": data.fase,
        "Pedra_atual": data.pedra,
        "Genero": data.genero,
        "Instituicao": data.instituicao,
        "Idade": data.idade,
        "Ano ingresso": data.ano_ingresso,
        "ano_ref": data.ano_ref,
        "IAA": data.iaa,
        "IEG": data.ieg,
        "IPS": data.ips,
        "IDA": data.ida,
        "Mat": data.mat if data.mat is not None else (data.iaa + data.ida) / 2,
        "Por": data.por if data.por is not None else (data.iaa + data.ida) / 2,
        "Ing": data.ing if data.ing is not None else (data.iaa + data.ida) / 2,
    }
    df = pd.DataFrame([row])
    df = encode_fase(df)
    df = encode_pedra(df)
    df = encode_genero(df)
    df = encode_instituicao(df)
    df = create_composite_features(df)
    return df


@router.post("/predict", response_model=PredictionOutput, tags=["Predição"])
def predict(student: StudentInput):
    """
    Prediz o risco de defasagem escolar de um estudante.
    
    Retorna:
    - defasagem_prevista: 1 (em risco) ou 0 (sem risco)
    - probabilidade_defasagem: probabilidade de defasagem (0 a 1)
    - risco: 'ALTO', 'MÉDIO' ou 'BAIXO'
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Modelo não disponível")

    try:
        df = _prepare_features(student)
        available = [c for c in _features if c in df.columns]
        X = df[available].fillna(0)

        prediction = int(_model.predict(X)[0])
        proba = float(_model.predict_proba(X)[0][1])

        if proba >= 0.7:
            risco = "ALTO"
            descricao = "Estudante com alta probabilidade de defasagem. Intervenção prioritária recomendada."
        elif proba >= 0.4:
            risco = "MÉDIO"
            descricao = "Estudante com risco moderado. Acompanhamento intensificado recomendado."
        else:
            risco = "BAIXO"
            descricao = "Estudante com baixo risco de defasagem. Manter acompanhamento regular."

        log_prediction(student.ra, student.model_dump(), prediction, proba)
        logger.info("Predição RA=%s | risco=%s | proba=%.3f", student.ra, risco, proba)

        return PredictionOutput(
            ra=student.ra,
            defasagem_prevista=prediction,
            probabilidade_defasagem=round(proba, 4),
            risco=risco,
            descricao=descricao,
        )
    except Exception as e:
        logger.error("Erro na predição: %s", str(e))
        raise HTTPException(status_code=500, detail=f"Erro na predição: {str(e)}")


@router.get("/model/info", tags=["Modelo"])
def model_info():
    """Retorna informações sobre o modelo em produção."""
    if _model is None:
        raise HTTPException(status_code=503, detail="Modelo não disponível")
    from utils import load_model
    artifact = load_model(MODEL_PATH)
    return {
        "model_name": artifact.get("model_name"),
        "features": artifact.get("features"),
        "cv_f1_macro": artifact.get("cv_f1"),
        "test_metrics": artifact.get("test_metrics"),
    }


@router.get("/monitor/predictions", tags=["Monitoramento"])
def get_predictions(limit: int = 100):
    """Retorna as últimas predições para monitoramento."""
    records = read_prediction_log()
    return {"total": len(records), "predictions": records[-limit:]}


@router.get("/monitor/drift", tags=["Monitoramento"])
def drift_summary():
    """Resumo estatístico das predições para detecção de drift."""
    records = read_prediction_log()
    if not records:
        return {"message": "Nenhuma predição registrada ainda."}

    probas = [r["probability"] for r in records]
    preds = [r["prediction"] for r in records]

    return {
        "total_predicoes": len(records),
        "taxa_defasagem_prevista": round(sum(preds) / len(preds), 3),
        "probabilidade_media": round(sum(probas) / len(probas), 3),
        "probabilidade_min": round(min(probas), 3),
        "probabilidade_max": round(max(probas), 3),
        "distribuicao_risco": {
            "ALTO": sum(1 for p in probas if p >= 0.7),
            "MÉDIO": sum(1 for p in probas if 0.4 <= p < 0.7),
            "BAIXO": sum(1 for p in probas if p < 0.4),
        }
    }
