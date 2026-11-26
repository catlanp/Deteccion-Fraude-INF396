"""XGBoost con y sin variables de grafos."""
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, \
    precision_score, recall_score, roc_auc_score
import pandas as pd
from xgboost import XGBClassifier

from .config import XGB_PARAMS
from .evaluation import aplicar_umbral, mejor_umbral_f1
from .preprocessing import crear_preprocesador


def crear_xgb(y_train) -> XGBClassifier:
    y = np.asarray(y_train)
    peso = np.sum(y == 0) / max(np.sum(y == 1), 1)
    return XGBClassifier(scale_pos_weight=peso, **XGB_PARAMS)


def entrenar_xgb_por_grupo(p, grupos: dict):
    """Entrena un XGBoost por cada grupo de variables {nombre: lista_variables}.

    Umbral elegido maximizando F1 en validación; métricas sobre test.
    """
    modelos, resultados, matrices = {}, [], {}

    for nombre, variables in grupos.items():
        print(f"\nEntrenando: {nombre}")
        print(f"Variables ({len(variables)}): {variables}")

        numericas = [v for v in variables if v != "type"]
        prep = crear_preprocesador(numericas, ["type"])

        Xtr = prep.fit_transform(p.X_train[variables])
        Xv = prep.transform(p.X_val[variables])
        Xte = prep.transform(p.X_test[variables])

        modelo = crear_xgb(p.y_train)
        modelo.fit(Xtr, p.y_train)

        prob_val = modelo.predict_proba(Xv)[:, 1]
        prob_test = modelo.predict_proba(Xte)[:, 1]

        umbral = mejor_umbral_f1(p.y_val, prob_val)
        pred_test = aplicar_umbral(prob_test, umbral)

        resultados.append({
            "Modelo": nombre,
            "N variables": len(variables),
            "PR-AUC": average_precision_score(p.y_test, prob_test),
            "ROC-AUC": roc_auc_score(p.y_test, prob_test),
            "Precision": precision_score(p.y_test, pred_test, zero_division=0),
            "Recall": recall_score(p.y_test, pred_test, zero_division=0),
            "F1": f1_score(p.y_test, pred_test, zero_division=0),
            "Umbral": umbral,
        })
        matrices[nombre] = confusion_matrix(p.y_test, pred_test, labels=[0, 1])
        modelos[nombre] = {
            "modelo": modelo, "preprocesador": prep, "variables": variables,
            "prob_test": prob_test, "umbral": umbral,
        }

    return modelos, pd.DataFrame(resultados), matrices
