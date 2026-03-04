"""
test_evaluate_utils_train.py - Testes para evaluate.py, utils.py e partes de train.py
"""
import sys
import os
import json
import tempfile
import logging

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))

import pytest
import numpy as np
import pandas as pd
import joblib
from unittest.mock import patch, MagicMock
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from evaluate import evaluate_model
from utils import setup_logging, log_prediction, read_prediction_log, load_model
from train import build_pipeline
from preprocessing import load_raw_data, build_combined_dataset, clean_data
from feature_engineering import apply_feature_engineering, get_feature_columns


# ─────────────────────────────────────────────
# Fixtures compartilhadas
# ─────────────────────────────────────────────

@pytest.fixture
def simple_trained_pipeline():
    """Pipeline treinada em dados sintéticos para testes rápidos."""
    from sklearn.ensemble import GradientBoostingClassifier
    pipeline = build_pipeline(GradientBoostingClassifier(n_estimators=10, random_state=42))
    X = pd.DataFrame({
        "Fase_num": [0, 1, 2, 3, 4, 5, 1, 2],
        "Pedra_num": [1, 1, 2, 3, 4, 4, 1, 2],
        "Genero_bin": [0, 1, 0, 1, 0, 1, 1, 0],
        "Escola_publica": [1, 1, 1, 1, 0, 0, 1, 1],
        "Idade": [8, 10, 12, 14, 16, 17, 11, 13],
        "anos_no_programa": [1, 2, 3, 4, 5, 6, 2, 3],
        "IAA": [9, 8, 7, 5, 4, 3, 8, 6],
        "IEG": [8, 7, 6, 5, 4, 3, 7, 5],
        "IPS": [8, 7, 6, 5, 5, 4, 7, 6],
        "IDA": [9, 8, 7, 5, 4, 3, 8, 6],
        "Media_cognitiva": [8.7, 7.7, 6.7, 5.0, 4.0, 3.0, 7.7, 5.7],
        "Media_notas": [8.5, 7.5, 6.5, 5.0, 4.0, 3.0, 7.5, 5.5],
    })
    y = pd.Series([0, 0, 0, 1, 1, 1, 0, 1])
    pipeline.fit(X, y)
    return pipeline, list(X.columns)


@pytest.fixture
def X_test_y_test():
    X = pd.DataFrame({
        "Fase_num": [0, 3, 5, 1],
        "Pedra_num": [1, 3, 4, 1],
        "Genero_bin": [1, 0, 1, 0],
        "Escola_publica": [1, 1, 0, 1],
        "Idade": [8, 14, 17, 10],
        "anos_no_programa": [1, 4, 6, 2],
        "IAA": [9, 5, 3, 8],
        "IEG": [8, 5, 3, 7],
        "IPS": [8, 5, 4, 7],
        "IDA": [9, 5, 3, 8],
        "Media_cognitiva": [8.7, 5.0, 3.0, 7.7],
        "Media_notas": [8.5, 5.0, 3.0, 7.5],
    })
    y = pd.Series([0, 1, 1, 0])
    return X, y


# ─────────────────────────────────────────────
# Testes: evaluate.py
# ─────────────────────────────────────────────

class TestEvaluateModel:
    def test_returns_dict(self, simple_trained_pipeline, X_test_y_test):
        model, feature_cols = simple_trained_pipeline
        X, y = X_test_y_test
        result = evaluate_model(model, X, y, feature_cols)
        assert isinstance(result, dict)

    def test_has_required_keys(self, simple_trained_pipeline, X_test_y_test):
        model, feature_cols = simple_trained_pipeline
        X, y = X_test_y_test
        result = evaluate_model(model, X, y, feature_cols)
        for key in ["f1_macro", "f1_defasagem", "precision", "recall", "roc_auc", "confusion_matrix"]:
            assert key in result, f"Missing key: {key}"

    def test_f1_macro_between_0_and_1(self, simple_trained_pipeline, X_test_y_test):
        model, feature_cols = simple_trained_pipeline
        X, y = X_test_y_test
        result = evaluate_model(model, X, y, feature_cols)
        assert 0.0 <= result["f1_macro"] <= 1.0

    def test_roc_auc_between_0_and_1(self, simple_trained_pipeline, X_test_y_test):
        model, feature_cols = simple_trained_pipeline
        X, y = X_test_y_test
        result = evaluate_model(model, X, y, feature_cols)
        assert 0.0 <= result["roc_auc"] <= 1.0

    def test_confusion_matrix_is_2x2(self, simple_trained_pipeline, X_test_y_test):
        model, feature_cols = simple_trained_pipeline
        X, y = X_test_y_test
        result = evaluate_model(model, X, y, feature_cols)
        cm = result["confusion_matrix"]
        assert len(cm) == 2
        assert len(cm[0]) == 2

    def test_metrics_are_rounded(self, simple_trained_pipeline, X_test_y_test):
        model, feature_cols = simple_trained_pipeline
        X, y = X_test_y_test
        result = evaluate_model(model, X, y, feature_cols)
        # Valores arredondados têm no máximo 4 casas decimais
        for key in ["f1_macro", "precision", "recall"]:
            val = result[key]
            assert round(val, 4) == val

    def test_precision_recall_between_0_and_1(self, simple_trained_pipeline, X_test_y_test):
        model, feature_cols = simple_trained_pipeline
        X, y = X_test_y_test
        result = evaluate_model(model, X, y, feature_cols)
        assert 0.0 <= result["precision"] <= 1.0
        assert 0.0 <= result["recall"] <= 1.0


# ─────────────────────────────────────────────
# Testes: utils.py
# ─────────────────────────────────────────────

class TestSetupLogging:
    def test_creates_log_directory(self, tmp_path):
        log_file = str(tmp_path / "logs" / "test.log")
        setup_logging(log_file=log_file)
        assert os.path.exists(os.path.dirname(log_file))

    def test_creates_log_file_on_first_write(self, tmp_path):
        log_file = str(tmp_path / "logs" / "api.log")
        setup_logging(log_file=log_file)
        logging.getLogger("test").info("test message")
        assert os.path.exists(log_file)

    def test_accepts_log_level_string(self, tmp_path):
        log_file = str(tmp_path / "test.log")
        # Não deve lançar exceção
        setup_logging(log_level="DEBUG", log_file=log_file)
        setup_logging(log_level="WARNING", log_file=log_file)


class TestLogPrediction:
    def test_creates_jsonl_file(self, tmp_path):
        log_file = str(tmp_path / "predictions.jsonl")
        log_prediction("RA-1", {"fase": "Fase 2"}, 1, 0.75, log_file=log_file)
        assert os.path.exists(log_file)

    def test_record_has_required_fields(self, tmp_path):
        log_file = str(tmp_path / "predictions.jsonl")
        log_prediction("RA-1", {"fase": "Fase 2"}, 1, 0.75, log_file=log_file)
        with open(log_file) as f:
            record = json.loads(f.readline())
        for field in ["timestamp", "ra", "features", "prediction", "probability"]:
            assert field in record

    def test_multiple_predictions_appended(self, tmp_path):
        log_file = str(tmp_path / "predictions.jsonl")
        log_prediction("RA-1", {}, 1, 0.8, log_file=log_file)
        log_prediction("RA-2", {}, 0, 0.2, log_file=log_file)
        log_prediction("RA-3", {}, 1, 0.9, log_file=log_file)
        records = read_prediction_log(log_file=log_file)
        assert len(records) == 3

    def test_probability_is_rounded(self, tmp_path):
        log_file = str(tmp_path / "predictions.jsonl")
        log_prediction("RA-1", {}, 1, 0.123456789, log_file=log_file)
        records = read_prediction_log(log_file=log_file)
        assert records[0]["probability"] == round(0.123456789, 4)

    def test_prediction_value_stored_correctly(self, tmp_path):
        log_file = str(tmp_path / "predictions.jsonl")
        log_prediction("RA-X", {"fase": "ALFA"}, 0, 0.15, log_file=log_file)
        records = read_prediction_log(log_file=log_file)
        assert records[0]["prediction"] == 0
        assert records[0]["ra"] == "RA-X"


class TestReadPredictionLog:
    def test_returns_empty_list_when_no_file(self, tmp_path):
        log_file = str(tmp_path / "nonexistent.jsonl")
        result = read_prediction_log(log_file=log_file)
        assert result == []

    def test_returns_list_of_dicts(self, tmp_path):
        log_file = str(tmp_path / "predictions.jsonl")
        log_prediction("RA-1", {}, 1, 0.8, log_file=log_file)
        result = read_prediction_log(log_file=log_file)
        assert isinstance(result, list)
        assert isinstance(result[0], dict)

    def test_preserves_order(self, tmp_path):
        log_file = str(tmp_path / "predictions.jsonl")
        for i in range(5):
            log_prediction(f"RA-{i}", {}, i % 2, 0.5, log_file=log_file)
        records = read_prediction_log(log_file=log_file)
        ras = [r["ra"] for r in records]
        assert ras == ["RA-0", "RA-1", "RA-2", "RA-3", "RA-4"]


class TestLoadModel:
    MODEL_PATH = os.path.join(os.path.dirname(__file__), "../app/model/model.joblib")

    def test_loads_successfully(self):
        artifact = load_model(self.MODEL_PATH)
        assert artifact is not None

    def test_returns_dict(self):
        artifact = load_model(self.MODEL_PATH)
        assert isinstance(artifact, dict)

    def test_raises_on_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_model(str(tmp_path / "nao_existe.joblib"))


# ─────────────────────────────────────────────
# Testes: train.py (build_pipeline + integração)
# ─────────────────────────────────────────────

class TestBuildPipeline:
    def test_returns_pipeline(self):
        from sklearn.linear_model import LogisticRegression
        p = build_pipeline(LogisticRegression())
        assert isinstance(p, Pipeline)

    def test_pipeline_has_imputer(self):
        from sklearn.linear_model import LogisticRegression
        p = build_pipeline(LogisticRegression())
        assert "imputer" in p.named_steps

    def test_pipeline_has_scaler(self):
        from sklearn.linear_model import LogisticRegression
        p = build_pipeline(LogisticRegression())
        assert "scaler" in p.named_steps

    def test_pipeline_has_clf(self):
        from sklearn.linear_model import LogisticRegression
        p = build_pipeline(LogisticRegression())
        assert "clf" in p.named_steps

    def test_pipeline_can_fit_and_predict(self):
        from sklearn.linear_model import LogisticRegression
        p = build_pipeline(LogisticRegression(max_iter=200))
        X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [4.0, 3.0, 2.0, 1.0]})
        y = pd.Series([0, 0, 1, 1])
        p.fit(X, y)
        preds = p.predict(X)
        assert len(preds) == 4
        assert set(preds).issubset({0, 1})

    def test_pipeline_handles_nulls(self):
        from sklearn.linear_model import LogisticRegression
        p = build_pipeline(LogisticRegression(max_iter=200))
        X = pd.DataFrame({"a": [1.0, np.nan, 3.0, 4.0], "b": [4.0, 3.0, np.nan, 1.0]})
        y = pd.Series([0, 0, 1, 1])
        # Não deve lançar exceção
        p.fit(X, y)
        assert p.predict(X) is not None


# ─────────────────────────────────────────────
# Testes: preprocessing.py (partes não cobertas)
# ─────────────────────────────────────────────

class TestBuildCombinedDataset:
    DATA_PATH = os.path.join(os.path.dirname(__file__), "../data.xlsx")

    @pytest.mark.skipif(
        not os.path.exists(os.path.join(os.path.dirname(__file__), "../data.xlsx")),
        reason="data.xlsx não encontrado"
    )
    def test_returns_dataframe(self):
        sheets = load_raw_data(self.DATA_PATH)
        df = build_combined_dataset(sheets)
        assert isinstance(df, pd.DataFrame)

    @pytest.mark.skipif(
        not os.path.exists(os.path.join(os.path.dirname(__file__), "../data.xlsx")),
        reason="data.xlsx não encontrado"
    )
    def test_has_ano_ref_column(self):
        sheets = load_raw_data(self.DATA_PATH)
        df = build_combined_dataset(sheets)
        assert "ano_ref" in df.columns

    @pytest.mark.skipif(
        not os.path.exists(os.path.join(os.path.dirname(__file__), "../data.xlsx")),
        reason="data.xlsx não encontrado"
    )
    def test_has_three_years(self):
        sheets = load_raw_data(self.DATA_PATH)
        df = build_combined_dataset(sheets)
        assert set(df["ano_ref"].unique()) == {2022, 2023, 2024}

    @pytest.mark.skipif(
        not os.path.exists(os.path.join(os.path.dirname(__file__), "../data.xlsx")),
        reason="data.xlsx não encontrado"
    )
    def test_combined_has_more_rows_than_any_sheet(self):
        sheets = load_raw_data(self.DATA_PATH)
        df = build_combined_dataset(sheets)
        for sheet_df in sheets.values():
            assert len(df) >= len(sheet_df)

    @pytest.mark.skipif(
        not os.path.exists(os.path.join(os.path.dirname(__file__), "../data.xlsx")),
        reason="data.xlsx não encontrado"
    )
    def test_full_pipeline_produces_valid_features(self):
        sheets = load_raw_data(self.DATA_PATH)
        df = build_combined_dataset(sheets)
        df = clean_data(df)
        df = apply_feature_engineering(df)
        feature_cols = [c for c in get_feature_columns() if c in df.columns]
        assert len(feature_cols) > 0
        assert df[feature_cols].isna().sum().sum() == 0
