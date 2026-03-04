"""
train.py - Treinamento e seleção do melhor modelo preditivo
"""
import os
import logging
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report, roc_auc_score, f1_score, confusion_matrix
)

from src.preprocessing import load_raw_data, build_combined_dataset, clean_data
from src.feature_engineering import apply_feature_engineering, get_feature_columns
from src.evaluate import evaluate_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "../app/model/model.joblib")
DATA_PATH = os.path.join(os.path.dirname(__file__), "../data.xlsx")


def build_pipeline(classifier) -> Pipeline:
    """Monta pipeline com imputer + scaler + classifier."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", classifier),
    ])


def train(data_path: str = DATA_PATH, model_path: str = MODEL_PATH) -> dict:
    """Pipeline completa de treinamento."""
    # 1. Carrega e prepara dados
    logger.info("=== ETAPA 1: Carregamento dos dados ===")
    sheets = load_raw_data(data_path)
    df = build_combined_dataset(sheets)
    df = clean_data(df)
    df = apply_feature_engineering(df)

    # 2. Seleciona features
    feature_cols = [c for c in get_feature_columns() if c in df.columns]
    logger.info("Features selecionadas (%d): %s", len(feature_cols), feature_cols)

    X = df[feature_cols]
    y = df["target"]
    logger.info("Distribuição do target: %s", y.value_counts().to_dict())

    # 3. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    logger.info("Train: %d | Test: %d", len(X_train), len(X_test))

    # 4. Candidatos
    candidates = {
        "RandomForest": build_pipeline(
            RandomForestClassifier(n_estimators=200, max_depth=8,
                                   class_weight="balanced", random_state=42)
        ),
        "GradientBoosting": build_pipeline(
            GradientBoostingClassifier(n_estimators=150, learning_rate=0.05,
                                       max_depth=4, random_state=42)
        ),
        "LogisticRegression": build_pipeline(
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
        ),
    }

    # 5. Cross-validation para seleção
    logger.info("=== ETAPA 2: Seleção do modelo via Cross-Validation (F1-macro) ===")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_name, best_score, best_model = None, -1, None

    for name, pipeline in candidates.items():
        scores = cross_val_score(pipeline, X_train, y_train,
                                 cv=cv, scoring="f1_macro", n_jobs=-1)
        mean_score = scores.mean()
        logger.info("  %s: F1-macro CV = %.4f (±%.4f)", name, mean_score, scores.std())
        if mean_score > best_score:
            best_score, best_name, best_model = mean_score, name, pipeline

    logger.info("Melhor modelo: %s (F1-macro=%.4f)", best_name, best_score)

    # 6. Treina melhor modelo no conjunto completo de treino
    logger.info("=== ETAPA 3: Treinamento final ===")
    best_model.fit(X_train, y_train)

    # 7. Avalia no test set
    logger.info("=== ETAPA 4: Avaliação no Test Set ===")
    metrics = evaluate_model(best_model, X_test, y_test, feature_cols)

    # 8. Salva modelo
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump({
        "model": best_model,
        "features": feature_cols,
        "model_name": best_name,
        "cv_f1": best_score,
        "test_metrics": metrics,
    }, model_path)
    logger.info("Modelo salvo em %s", model_path)

    return {"model_name": best_name, "cv_f1": best_score, **metrics}


if __name__ == "__main__":
    results = train()
    print("\n=== RESULTADO FINAL ===")
    for k, v in results.items():
        print(f"  {k}: {v}")
