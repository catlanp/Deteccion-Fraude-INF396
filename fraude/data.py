"""Carga del dataset."""
import pandas as pd

from .config import COLUMNAS, DATA_PATH


def cargar_datos(path: str = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(
        path,
        header=None,
        names=COLUMNAS,
        dtype={"nameOrig": "string", "nameDest": "string"},
    )
