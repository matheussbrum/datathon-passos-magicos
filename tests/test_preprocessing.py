"""
test_preprocessing.py - Testes unitários para preprocessing
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))

import pytest
import pandas as pd
import numpy as np
from src.preprocessing import (
    _normalize_cols, build_combined_dataset, clean_data
)


@pytest.fixture
def sample_df_2022():
    return pd.DataFrame({
        "RA": ["RA-1", "RA-2", "RA-3"],
        "Fase": ["Fase 3", "Fase 2", "ALFA"],
        "Gênero": ["Menina", "Menino", "Menina"],
        "Instituição de ensino": ["Escola Pública", "Rede Decisão", "Escola Pública"],
        "Ano nasc": [2008, 2010, 2012],
        "Idade 22": [14, 12, 10],
        "Ano ingresso": [2018, 2019, 2021],
        "Pedra 22": ["Topázio", "Ametista", "Quartzo"],
        "INDE 22": [7.5, 6.8, 8.1],
        "IAA": [8.0, 6.5, 9.0],
        "IEG": [7.5, 5.5, 8.5],
        "IPS": [6.5, 7.0, 8.0],
        "IDA": [7.0, 6.0, 8.5],
        "IPV": [7.2, 6.8, 8.8],
        "IAN": [5.0, 10.0, 5.0],
        "Matem": [6.5, 5.5, 8.0],
        "Portug": [7.0, 6.0, 8.5],
        "Inglês": [6.0, 5.0, 7.5],
        "Defas": [-1, 0, -2],
        "ano_ref": [2022, 2022, 2022],
    })


class TestNormalizeCols:
    def test_renames_genero(self, sample_df_2022):
        result = _normalize_cols(sample_df_2022.copy(), 2022)
        assert "Genero" in result.columns

    def test_renames_instituicao(self, sample_df_2022):
        result = _normalize_cols(sample_df_2022.copy(), 2022)
        assert "Instituicao" in result.columns

    def test_renames_defas_to_defasagem(self, sample_df_2022):
        result = _normalize_cols(sample_df_2022.copy(), 2022)
        assert "Defasagem" in result.columns

    def test_renames_pedra(self, sample_df_2022):
        result = _normalize_cols(sample_df_2022.copy(), 2022)
        assert "Pedra_atual" in result.columns

    def test_idade_preserved(self, sample_df_2022):
        result = _normalize_cols(sample_df_2022.copy(), 2022)
        assert "Idade" in result.columns
        assert result["Idade"].iloc[0] == 14


class TestCleanData:
    def test_creates_binary_target(self, sample_df_2022):
        df = _normalize_cols(sample_df_2022.copy(), 2022)
        df = clean_data(df)
        assert "target" in df.columns
        assert set(df["target"].unique()).issubset({0, 1})

    def test_target_correct_values(self, sample_df_2022):
        df = _normalize_cols(sample_df_2022.copy(), 2022)
        df = clean_data(df)
        # Defas=-1 -> target=1, Defas=0 -> target=0, Defas=-2 -> target=1
        assert df.iloc[0]["target"] == 1
        assert df.iloc[1]["target"] == 0
        assert df.iloc[2]["target"] == 1

    def test_drops_rows_without_target(self):
        df = pd.DataFrame({
            "RA": ["RA-1", "RA-2"],
            "Defasagem": [np.nan, 0],
            "IAA": [7.0, 8.0], "IEG": [6.0, 7.0],
            "IPS": [6.0, 7.0], "IDA": [6.0, 7.0],
        })
        result = clean_data(df)
        assert len(result) == 1

    def test_fills_numeric_nulls(self):
        df = pd.DataFrame({
            "RA": ["RA-1", "RA-2"],
            "Defasagem": [-1, 0],
            "IAA": [np.nan, 8.0],
            "IEG": [7.0, np.nan],
            "IPS": [6.0, 6.0], "IDA": [6.0, 6.0],
        })
        result = clean_data(df)
        assert result["IAA"].isna().sum() == 0
        assert result["IEG"].isna().sum() == 0

    def test_no_nulls_in_target(self):
        df = pd.DataFrame({
            "Defasagem": [0, -1, None, -2, 1],
            "IAA": [7.0] * 5,
        })
        result = clean_data(df)
        assert result["target"].isna().sum() == 0
