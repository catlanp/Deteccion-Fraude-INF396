"""Importancia de variables de modelos XGBoost."""
import matplotlib.pyplot as plt
import pandas as pd


def tabla_importancia(modelo, nombres, tipo="gain"):
    """tipo: 'gain' (agrega columna en %) o 'weight'."""
    score = modelo.get_booster().get_score(importance_type=tipo)
    col = tipo.capitalize()
    df = pd.DataFrame({
        "Variable": nombres,
        col: [score.get(f"f{i}", score.get(n, 0)) for i, n in enumerate(nombres)],
    })
    orden = col
    if tipo == "gain":
        df[f"{col} (%)"] = 100 * df[col] / df[col].sum()
        orden = f"{col} (%)"
    return df.sort_values(orden, ascending=False)


def plot_importancia(df, columna, titulo, xlabel, figsize=(11, 8), guardar_en=None):
    plt.figure(figsize=figsize)
    plt.barh(df["Variable"][::-1], df[columna][::-1])
    plt.xlabel(xlabel)
    plt.ylabel("Variables")
    plt.title(titulo)
    plt.tight_layout()
    if guardar_en:
        plt.savefig(guardar_en, dpi=300, bbox_inches="tight")
    plt.show()
