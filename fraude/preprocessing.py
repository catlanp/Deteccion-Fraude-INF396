"""Construcción de preprocesadores."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def inferir_columnas(X):
    num = X.select_dtypes(include=np.number).columns.tolist()
    cat = X.select_dtypes(exclude=np.number).columns.tolist()
    return num, cat


def crear_preprocesador(num_cols, cat_cols) -> ColumnTransformer:
    num = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([("num", num, num_cols), ("cat", cat, cat_cols)])


def transformar_particion(prep, p, columnas=None, dtype=None):
    """Ajusta el preprocesador con train y transforma train/val/test."""
    sel = (lambda X: X) if columnas is None else (lambda X: X[columnas])
    Xtr = prep.fit_transform(sel(p.X_train))
    Xv = prep.transform(sel(p.X_val))
    Xte = prep.transform(sel(p.X_test))
    if dtype is not None:
        Xtr, Xv, Xte = (a.astype(dtype) for a in (Xtr, Xv, Xte))
    return Xtr, Xv, Xte
