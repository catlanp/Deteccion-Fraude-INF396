"""Modelo híbrido: score de anomalía One-Class SVM + XGBoost.

En train el score se calcula con validación temporal (out-of-fold) para
evitar que el XGBoost vea scores de datos con los que se entrenó el OC-SVM.
"""
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.svm import OneClassSVM

from .config import OCSVM_MAX_MUESTRAS, OCSVM_PARAMS, RANDOM_STATE
from .preprocessing import crear_preprocesador
from .xgb_models import crear_xgb


@dataclass
class DatosHibridos:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    preprocesador: object
    ocsvm: OneClassSVM
    nombres: list


def _submuestra(rng, n_total, n_max=OCSVM_MAX_MUESTRAS):
    return rng.choice(n_total, size=min(n_max, n_total), replace=False)


def construir_datos_hibridos(p, variables, n_splits=5, verbose=True) -> DatosHibridos:
    numericas = [v for v in variables if v != "type"]
    categoricas = ["type"]
    rng = np.random.default_rng(RANDOM_STATE)

    # --- scores out-of-fold en train ---
    score_train = np.full(len(p.X_train), np.nan)
    steps_unicos = np.unique(p.step_train)

    for fold, (idx_hist, idx_fut) in enumerate(
        TimeSeriesSplit(n_splits=n_splits).split(steps_unicos), start=1
    ):
        m_hist = np.isin(p.step_train, steps_unicos[idx_hist])
        m_fut = np.isin(p.step_train, steps_unicos[idx_fut])

        prep = crear_preprocesador(numericas, categoricas)
        Xh = prep.fit_transform(p.X_train.loc[m_hist, variables]).astype("float32")
        Xf = prep.transform(p.X_train.loc[m_fut, variables]).astype("float32")

        oc = OneClassSVM(**OCSVM_PARAMS)
        oc.fit(Xh[_submuestra(rng, len(Xh))])
        score_train[m_fut] = -oc.decision_function(Xf).ravel()

        if verbose:
            print(f"Fold {fold}: {len(Xh)} históricos, {len(Xf)} evaluados")

    # --- OC-SVM final sobre todo train ---
    prep = crear_preprocesador(numericas, categoricas)
    Xtr = prep.fit_transform(p.X_train[variables]).astype("float32")
    Xv = prep.transform(p.X_val[variables]).astype("float32")
    Xte = prep.transform(p.X_test[variables]).astype("float32")

    oc = OneClassSVM(**OCSVM_PARAMS)
    oc.fit(Xtr[_submuestra(rng, len(Xtr))])
    score_val = -oc.decision_function(Xv).ravel()
    score_test = -oc.decision_function(Xte).ravel()

    mask_oof = np.isfinite(score_train)
    datos = DatosHibridos(
        X_train=np.column_stack([Xtr[mask_oof], score_train[mask_oof]]).astype("float32"),
        y_train=np.asarray(p.y_train)[mask_oof],
        X_val=np.column_stack([Xv, score_val]).astype("float32"),
        X_test=np.column_stack([Xte, score_test]).astype("float32"),
        preprocesador=prep,
        ocsvm=oc,
        nombres=list(prep.get_feature_names_out()) + ["AnomalyScore_OCSVM"],
    )
    if verbose:
        print("\nDimensiones:")
        print("Train:", datos.X_train.shape)
        print("Val:", datos.X_val.shape)
        print("Test:", datos.X_test.shape)
        print("Scores OOF disponibles:", mask_oof.sum())
    return datos


def entrenar_xgb_hibrido(datos: DatosHibridos):
    modelo = crear_xgb(datos.y_train)
    modelo.fit(datos.X_train, datos.y_train)
    return modelo
