"""Métricas, umbrales y gráficos de evaluación."""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, average_precision_score,
    classification_report, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)
import matplotlib.pyplot as plt


def aplicar_umbral(prob, umbral):
    return (np.asarray(prob) >= umbral).astype(int)


def evaluar(y_real, prob, pred) -> dict:
    return {
        "PR-AUC": average_precision_score(y_real, prob),
        "ROC-AUC": roc_auc_score(y_real, prob),
        "Precision": precision_score(y_real, pred, zero_division=0),
        "Recall": recall_score(y_real, pred, zero_division=0),
        "F1": f1_score(y_real, pred, zero_division=0),
    }


def evaluar_extendido(y_real, prob, pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_real, pred, labels=[0, 1]).ravel()
    return {
        "Accuracy": accuracy_score(y_real, pred),
        "Precision": precision_score(y_real, pred, zero_division=0),
        "Recall": recall_score(y_real, pred, zero_division=0),
        "F1-score": f1_score(y_real, pred, zero_division=0),
        "PR-AUC (Average Precision)": average_precision_score(y_real, prob),
        "ROC-AUC": roc_auc_score(y_real, prob),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }


def mejor_umbral_f1(y_val, prob_val, umbrales=None) -> float:
    """Umbral que maximiza F1 en validación."""
    if umbrales is None:
        umbrales = np.linspace(0.01, 0.99, 99)
    f1 = [f1_score(y_val, prob_val >= u, zero_division=0) for u in umbrales]
    return umbrales[int(np.argmax(f1))]


def reporte_clasificacion(y_real, pred):
    print(classification_report(
        y_real, pred, target_names=["No fraude", "Fraude"], zero_division=0
    ))


def plot_matriz_confusion(y_real, pred, titulo):
    ConfusionMatrixDisplay.from_predictions(
        y_real, pred, labels=[0, 1],
        display_labels=["No fraude", "Fraude"], cmap="Blues", values_format="d",
    )
    plt.title(titulo)
    plt.tight_layout()
    plt.show()


def tabla_val_test(y_val, prob_val, pred_val, y_test, prob_test, pred_test):
    return pd.DataFrame({
        "Validación": evaluar(y_val, prob_val, pred_val),
        "Test": evaluar(y_test, prob_test, pred_test),
    }).T
