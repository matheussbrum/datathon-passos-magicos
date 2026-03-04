"""
test_model.py - Testes unitários para feature engineering e modelo
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))

import pytest
import pandas as pd
import numpy as np
import joblib
from src.feature_engineering import (
    encode_fase, encode_pedra, encode_genero, encode_instituicao,
    create_composite_features, apply_feature_engineering, get_feature_columns, FASE_MAP
)


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "Fase": ["ALFA", "Fase 3", "Fase 7", "Desconhecido"],
        "Pedra_atual": ["Ametista", "Topázio", "Quartzo", "Ágata"],
        "Genero": ["Menina", "Menino", "Feminino", "Masculino"],
        "Instituicao": ["Escola Pública", "Rede Decisão", "Pública", "Privada"],
        "Idade": [10, 14, 18, 16],
        "Ano ingresso": [2021, 2019, 2015, 2017],
        "ano_ref": [2024, 2024, 2024, 2024],
        "IAA": [9.0, 7.0, 6.5, 8.0],
        "IEG": [8.5, 6.5, 7.0, 7.5],
        "IPS": [7.0, 6.0, 5.5, 8.0],
        "IDA": [8.0, 5.5, 6.0, 7.0],
        "IPV": [8.0, 7.0, 6.0, 7.5],
        "IAN": [10.0, 5.0, 5.0, 10.0],
        "Mat": [8.0, 6.0, 5.5, 7.5],
        "Por": [7.5, 5.5, 6.0, 7.0],
        "Ing": [7.0, 5.0, 5.5, 6.5],
        "Defasagem": [0, -1, -2, 0],
    })


class TestEncodeFase:
    def test_alfa_maps_to_zero(self, sample_df):
        result = encode_fase(sample_df)
        assert result.loc[0, "Fase_num"] == 0

    def test_fase3_maps_correctly(self, sample_df):
        result = encode_fase(sample_df)
        assert result.loc[1, "Fase_num"] == 3

    def test_unknown_fase_maps_to_minus_one(self, sample_df):
        result = encode_fase(sample_df)
        assert result.loc[3, "Fase_num"] == -1

    def test_all_known_fases_in_map(self):
        assert "ALFA" in FASE_MAP
        assert "Fase 8" in FASE_MAP


class TestEncodePedra:
    def test_ametista_is_lowest(self, sample_df):
        result = encode_pedra(sample_df)
        assert result.loc[0, "Pedra_num"] == 1

    def test_agata_is_highest(self, sample_df):
        result = encode_pedra(sample_df)
        assert result.loc[3, "Pedra_num"] == 4

    def test_order_is_correct(self, sample_df):
        result = encode_pedra(sample_df)
        # Ametista < Topázio < Quartzo < Ágata
        assert result.loc[0, "Pedra_num"] < result.loc[1, "Pedra_num"]
        assert result.loc[1, "Pedra_num"] < result.loc[2, "Pedra_num"]


class TestEncodeGenero:
    def test_menina_is_1(self, sample_df):
        result = encode_genero(sample_df)
        assert result.loc[0, "Genero_bin"] == 1

    def test_menino_is_0(self, sample_df):
        result = encode_genero(sample_df)
        assert result.loc[1, "Genero_bin"] == 0

    def test_feminino_is_1(self, sample_df):
        result = encode_genero(sample_df)
        assert result.loc[2, "Genero_bin"] == 1


class TestEncodeInstituicao:
    def test_publica_is_1(self, sample_df):
        result = encode_instituicao(sample_df)
        assert result.loc[0, "Escola_publica"] == 1

    def test_privada_is_0(self, sample_df):
        result = encode_instituicao(sample_df)
        assert result.loc[3, "Escola_publica"] == 0

    def test_publica_lowercase_is_1(self, sample_df):
        result = encode_instituicao(sample_df)
        assert result.loc[2, "Escola_publica"] == 1


class TestCompositeFeatures:
    def test_media_cognitiva_is_mean(self, sample_df):
        result = create_composite_features(sample_df)
        expected = (sample_df.loc[0, "IAA"] + sample_df.loc[0, "IEG"] + sample_df.loc[0, "IDA"]) / 3
        assert abs(result.loc[0, "Media_cognitiva"] - expected) < 1e-9

    def test_media_notas_created(self, sample_df):
        result = create_composite_features(sample_df)
        assert "Media_notas" in result.columns

    def test_anos_no_programa_calculated(self, sample_df):
        result = create_composite_features(sample_df)
        assert result.loc[0, "anos_no_programa"] == 2024 - 2021
        assert result.loc[1, "anos_no_programa"] == 2024 - 2019

    def test_anos_no_programa_non_negative(self, sample_df):
        df = sample_df.copy()
        df.loc[0, "Ano ingresso"] = 2030  # future, clip to 0
        result = create_composite_features(df)
        assert result.loc[0, "anos_no_programa"] >= 0


class TestApplyFeatureEngineering:
    def test_all_feature_cols_present(self, sample_df):
        result = apply_feature_engineering(sample_df)
        expected_cols = get_feature_columns()
        for col in expected_cols:
            assert col in result.columns, f"Missing feature: {col}"

    def test_no_nulls_in_features(self, sample_df):
        result = apply_feature_engineering(sample_df)
        feature_cols = [c for c in get_feature_columns() if c in result.columns]
        assert result[feature_cols].isna().sum().sum() == 0

    def test_returns_dataframe(self, sample_df):
        result = apply_feature_engineering(sample_df)
        assert isinstance(result, pd.DataFrame)


class TestModelLoading:
    MODEL_PATH = os.path.join(os.path.dirname(__file__), "../app/model/model.joblib")

    def test_model_file_exists(self):
        assert os.path.exists(self.MODEL_PATH), "Modelo não encontrado — execute train.py primeiro"

    def test_model_has_required_keys(self):
        artifact = joblib.load(self.MODEL_PATH)
        for key in ["model", "features", "model_name", "test_metrics"]:
            assert key in artifact

    def test_model_can_predict(self):
        artifact = joblib.load(self.MODEL_PATH)
        model = artifact["model"]
        features = artifact["features"]
        # Cria um sample com valores dummy
        X = pd.DataFrame([{f: 5.0 for f in features}])
        pred = model.predict(X)
        assert pred[0] in [0, 1]

    def test_model_returns_probabilities(self):
        artifact = joblib.load(self.MODEL_PATH)
        model = artifact["model"]
        features = artifact["features"]
        X = pd.DataFrame([{f: 5.0 for f in features}])
        proba = model.predict_proba(X)
        assert proba.shape == (1, 2)
        assert abs(proba[0].sum() - 1.0) < 1e-6

    def test_f1_macro_above_threshold(self):
        artifact = joblib.load(self.MODEL_PATH)
        metrics = artifact["test_metrics"]
        assert metrics["f1_macro"] >= 0.70, f"F1-Macro abaixo do threshold: {metrics['f1_macro']}"

    def test_roc_auc_above_threshold(self):
        artifact = joblib.load(self.MODEL_PATH)
        metrics = artifact["test_metrics"]
        assert metrics["roc_auc"] >= 0.80, f"ROC-AUC abaixo do threshold: {metrics['roc_auc']}"
