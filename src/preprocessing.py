"""
preprocessing.py - Limpeza e preparação dos dados PEDE Passos Mágicos
"""
import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

DATA_PATH = "data.xlsx"

NUMERIC_FEATURES = [
    "Idade", "Ano ingresso", "IAA", "IEG", "IPS", "IDA", "IPV", "IAN",
    "INDE_atual", "anos_no_programa"
]

CATEGORICAL_FEATURES = ["Genero", "Instituicao", "Pedra_atual"]


def load_raw_data(path: str = DATA_PATH) -> dict[str, pd.DataFrame]:
    """Carrega as três abas do Excel."""
    logger.info("Carregando dados de %s", path)
    sheets = {}
    for sheet, year in [("PEDE2022", 2022), ("PEDE2023", 2023), ("PEDE2024", 2024)]:
        df = pd.read_excel(path, sheet_name=sheet)
        df["ano_ref"] = year
        sheets[sheet] = df
    return sheets


def _normalize_cols(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """Renomeia colunas para nomes padronizados conforme o ano."""
    rename = {
        "Gênero": "Genero", "Gênero ": "Genero",
        "Instituição de ensino": "Instituicao",
        "Ano nasc": "Ano_nasc",
        "Data de Nasc": "Data_nasc",
        "Idade 22": "Idade",
        "Defas": "Defasagem",
        "INDE 22": "INDE_atual",
        "INDE 2023": "INDE_atual",
        "INDE 2024": "INDE_atual",
        "Pedra 22": "Pedra_atual",
        "Pedra 2023": "Pedra_atual",
        "Pedra 2024": "Pedra_atual",
        "Matem": "Mat", "Portug": "Por", "Inglês": "Ing",
        "Fase ideal": "Fase Ideal",
        "IPP": "IPP",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    # Garante coluna Idade
    if "Idade" not in df.columns:
        if "Data_nasc" in df.columns:
            df["Data_nasc"] = pd.to_datetime(df["Data_nasc"], errors="coerce")
            df["Idade"] = year - df["Data_nasc"].dt.year
        elif "Ano_nasc" in df.columns:
            df["Idade"] = year - df["Ano_nasc"]

    # INDE consolidado
    for col in [f"INDE {year}", f"INDE_{year}"]:
        if col in df.columns and "INDE_atual" not in df.columns:
            df["INDE_atual"] = df[col]

    return df


def build_combined_dataset(sheets: dict) -> pd.DataFrame:
    """Une os três anos em um único DataFrame."""
    frames = []
    for sheet, df in sheets.items():
        year = df["ano_ref"].iloc[0]
        df = _normalize_cols(df.copy(), year)
        # Seleciona colunas de interesse
        cols_keep = [
            "RA", "Fase", "Genero", "Idade", "Ano ingresso", "Instituicao",
            "Pedra_atual", "INDE_atual",
            "IAA", "IEG", "IPS", "IDA", "IPV", "IAN",
            "Mat", "Por", "Ing",
            "Defasagem", "ano_ref"
        ]
        # IPP existe só em 2023/2024
        if "IPP" in df.columns:
            cols_keep.append("IPP")

        existing = [c for c in cols_keep if c in df.columns]
        frames.append(df[existing])

    # Remove duplicate columns before concat
    frames = [f.loc[:, ~f.columns.duplicated()] for f in frames]
    combined = pd.concat(frames, ignore_index=True)
    logger.info("Dataset combinado: %s linhas, %s colunas", *combined.shape)
    return combined


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicatas, trata nulos e corrige tipos."""
    df = df.copy()

    # Remove linhas sem target
    before = len(df)
    df = df.dropna(subset=["Defasagem"])
    logger.info("Removidas %d linhas sem Defasagem", before - len(df))

    # Preenche numéricas com mediana
    num_cols = ["IAA", "IEG", "IPS", "IDA", "IPV", "IAN", "INDE_atual",
                "Mat", "Por", "Ing", "Idade", "Ano ingresso"]
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].fillna(df[col].median())

    # Preenche IPP se existir
    if "IPP" in df.columns:
        df["IPP"] = pd.to_numeric(df["IPP"], errors="coerce").fillna(df["IPP"].median())

    # Categóricas: preenche com moda
    cat_cols = ["Genero", "Instituicao", "Pedra_atual", "Fase"]
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
            df[col] = df[col].replace({"nan": "Desconhecido", "": "Desconhecido"})

    # Target: converte para binário (0 = sem defasagem, 1 = com defasagem)
    df["Defasagem"] = pd.to_numeric(df["Defasagem"], errors="coerce").fillna(0)
    df["target"] = (df["Defasagem"] < 0).astype(int)

    logger.info("Limpeza concluída. Shape final: %s", df.shape)
    return df
