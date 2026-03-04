"""
feature_engineering.py - Engenharia de features para predição de defasagem
"""
import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

FASE_MAP = {
    "ALFA": 0, "Fase 1": 1, "Fase 2": 2, "Fase 3": 3,
    "Fase 4": 4, "Fase 5": 5, "Fase 6": 6, "Fase 7": 7, "Fase 8": 8,
}

PEDRA_MAP = {
    "Ametista": 1, "Topázio": 2, "Quartzo": 3, "Ágata": 4,
    "Quartzo Rosa": 3, "Agata": 4,
}


def encode_fase(df: pd.DataFrame) -> pd.DataFrame:
    """Converte Fase para ordinal numérico."""
    df = df.copy()
    if "Fase" in df.columns:
        df["Fase_num"] = df["Fase"].map(FASE_MAP).fillna(-1).astype(int)
    return df


def encode_pedra(df: pd.DataFrame) -> pd.DataFrame:
    """Converte Pedra para ordinal numérico."""
    df = df.copy()
    if "Pedra_atual" in df.columns:
        df["Pedra_num"] = df["Pedra_atual"].map(PEDRA_MAP).fillna(0).astype(int)
    return df


def encode_genero(df: pd.DataFrame) -> pd.DataFrame:
    """Codifica gênero como binário."""
    df = df.copy()
    if "Genero" in df.columns:
        df["Genero_bin"] = df["Genero"].str.lower().map(
            lambda x: 1 if "f" in str(x) or "menina" in str(x) else 0
        )
    return df


def encode_instituicao(df: pd.DataFrame) -> pd.DataFrame:
    """Codifica se é escola pública (1) ou privada/outra (0)."""
    df = df.copy()
    if "Instituicao" in df.columns:
        df["Escola_publica"] = df["Instituicao"].str.lower().apply(
            lambda x: 1 if "pública" in str(x) or "publica" in str(x) else 0
        )
    return df


def create_composite_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cria features compostas a partir dos índices existentes."""
    df = df.copy()

    # Média dos índices cognitivos
    cognitivos = [c for c in ["IAA", "IEG", "IDA"] if c in df.columns]
    if cognitivos:
        df["Media_cognitiva"] = df[cognitivos].mean(axis=1)

    # Média das notas
    notas = [c for c in ["Mat", "Por", "Ing"] if c in df.columns]
    if notas:
        df["Media_notas"] = df[notas].mean(axis=1)

    # Score socioemocional
    socio = [c for c in ["IPS", "IPV", "IAN"] if c in df.columns]
    if socio:
        df["Score_socioemocional"] = df[socio].mean(axis=1)

    # Anos no programa
    if "Ano ingresso" in df.columns and "ano_ref" in df.columns:
        df["anos_no_programa"] = df["ano_ref"] - df["Ano ingresso"]
        df["anos_no_programa"] = df["anos_no_programa"].clip(lower=0)

    # Diferença INDE vs mediana esperada para a fase
    if "INDE_atual" in df.columns and "Fase_num" in df.columns:
        df["INDE_zscore"] = (
            df.groupby("Fase_num")["INDE_atual"]
            .transform(lambda x: (x - x.mean()) / (x.std() + 1e-9))
        )

    return df


def get_feature_columns() -> list[str]:
    """
    Retorna a lista final de features usadas no modelo.
    
    Exclusões para evitar data leakage:
    - IAN: derivado diretamente da defasagem (correlação 0.87)
    - IPV: índice de progressão, conhecido só após avaliação
    - INDE_atual: índice composto que incorpora IAN/defasagem
    - Score_socioemocional: inclui IPS+IPV, e IPV tem leakage
    
    Features mantidas: informações disponíveis ANTES da avaliação de defasagem.
    """
    return [
        "Fase_num", "Pedra_num", "Genero_bin", "Escola_publica",
        "Idade", "anos_no_programa",
        "IAA", "IEG", "IPS", "IDA",
        "Media_cognitiva", "Media_notas",
    ]


def apply_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica toda a pipeline de engenharia de features."""
    logger.info("Iniciando feature engineering...")
    df = encode_fase(df)
    df = encode_pedra(df)
    df = encode_genero(df)
    df = encode_instituicao(df)
    df = create_composite_features(df)

    # Garante que colunas numéricas sejam float
    for col in get_feature_columns():
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    logger.info("Feature engineering concluída. Features disponíveis: %s",
                [c for c in get_feature_columns() if c in df.columns])
    return df
