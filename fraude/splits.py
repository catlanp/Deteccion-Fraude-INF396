"""Partición temporal train / validación / test."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from .config import TARGET


@dataclass
class Particion:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    mask_train: pd.Series
    mask_val: pd.Series
    mask_test: pd.Series
    step_train: np.ndarray 


def particion_temporal(df, variables, n_splits=5, target=TARGET) -> Particion:
    """Split cronológico sobre los `step` únicos (penúltimo fold = val, último = test)."""
    X = df[variables].copy()
    y = df[target]

    steps = np.sort(df["step"].unique())
    divisiones = list(TimeSeriesSplit(n_splits=n_splits).split(steps))
    idx_train, idx_val = divisiones[-2]
    _, idx_test = divisiones[-1]

    m_tr = df["step"].isin(steps[idx_train])
    m_va = df["step"].isin(steps[idx_val])
    m_te = df["step"].isin(steps[idx_test])

    X_train, X_val, X_test = (
        X.loc[m].drop(columns=["step"], errors="ignore") for m in (m_tr, m_va, m_te)
    )
    return Particion(
        X_train, y.loc[m_tr], X_val, y.loc[m_va], X_test, y.loc[m_te],
        m_tr, m_va, m_te,
        step_train=df.loc[X_train.index, "step"].to_numpy(),
    )


def resumen_particion(df, p: Particion):
    for nombre, X, y, mask in [
        ("Train", p.X_train, p.y_train, p.mask_train),
        ("Validación", p.X_val, p.y_val, p.mask_val),
        ("Test", p.X_test, p.y_test, p.mask_test),
    ]:
        print(f"\n{nombre}")
        print("Observaciones:", len(X))
        print("Step mínimo:", df.loc[mask, "step"].min())
        print("Step máximo:", df.loc[mask, "step"].max())
        print("Fraudes (%):", round(y.mean() * 100, 4))
