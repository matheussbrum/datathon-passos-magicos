"""
evaluate.py - Métricas e avaliação do modelo
"""
import logging
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report, roc_auc_score, f1_score,
    precision_score, recall_score, confusion_matrix
)

logger = logging.getLogger(__name__)


def evaluate_model(model, X_test, y_test, feature_cols: list) -> dict:
    """
    Avalia o modelo e retorna métricas.

    Métrica principal: F1-Macro
    Justificativa: O dataset é desbalanceado (mais alunos com 0 defasagem).
    F1-Macro pondera igualmente as classes, penalizando modelos que ignoram
    a classe minoritária — crítico para identificar alunos em risco real.
    ROC-AUC é reportado como métrica secundária de discriminação.
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    f1_macro = f1_score(y_test, y_pred, average="macro")
    f1_binary = f1_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_proba) if y_proba is not None else None
    cm = confusion_matrix(y_test, y_pred).tolist()

    logger.info("── Avaliação no Test Set ──────────────────────")
    logger.info("F1-Macro   : %.4f  ← métrica principal", f1_macro)
    logger.info("F1 (classe defasagem): %.4f", f1_binary)
    logger.info("Precision  : %.4f", precision)
    logger.info("Recall     : %.4f", recall)
    if roc_auc:
        logger.info("ROC-AUC    : %.4f", roc_auc)
    logger.info("Confusion Matrix: %s", cm)
    logger.info(classification_report(y_test, y_pred,
                                      target_names=["Sem Defasagem", "Com Defasagem"]))

    # Feature importance (se RandomForest/GB)
    clf = model.named_steps.get("clf")
    if hasattr(clf, "feature_importances_"):
        importances = pd.Series(clf.feature_importances_, index=feature_cols)
        top5 = importances.nlargest(5)
        logger.info("Top 5 features:\n%s", top5.to_string())

    return {
        "f1_macro": round(f1_macro, 4),
        "f1_defasagem": round(f1_binary, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc else None,
        "confusion_matrix": cm,
    }
