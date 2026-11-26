"""Gráficos del análisis exploratorio."""
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def plot_desbalance(df):
    ax = sns.countplot(data=df, x="isFraud", hue="isFraud", palette="pastel")
    plt.title("Cantidad de transacciones fraudulentas y no fraudulentas")
    ax.set_yscale("log")
    plt.xlabel("¿Es fraude?")
    plt.ylabel("Cantidad (log)")
    ax.set_xticklabels(["No", "Si"])
    plt.show()


def plot_tipos(df):
    ax = sns.countplot(data=df, x="type", hue="type", palette="pastel", legend=False)
    plt.title("Distribución de transacciones según tipo de movimiento")
    ax.set_yscale("log")
    plt.xlabel("Tipo de movimiento")
    plt.ylabel("Cantidad (escala logarítmica)")
    plt.show()


def plot_monto_vs_fraude(df):
    sns.boxplot(data=df, x="isFraud", y=np.log1p(df["amount"]))
    plt.title("Distribución de montos según presencia de fraude")
    plt.xlabel("Fraude")
    plt.ylabel("Logaritmo del monto")
    plt.show()


def plot_distribucion_montos(df):
    sns.histplot(data=df, x=np.log1p(df["amount"]), bins="fd", kde=True)
    plt.title("Distribución de los montos")
    plt.xlabel("Logaritmo del monto")
    plt.ylabel("Frecuencia")
    plt.show()


def plot_montos_por_tipo(df):
    sns.histplot(
        data=df, x=np.log1p(df["amount"]), hue="type",
        bins="fd", element="step", stat="density", common_norm=False,
    )
    plt.title("Distribución de montos por tipo de transacción")
    plt.xlabel("Logaritmo del monto")
    plt.ylabel("Densidad")
    plt.show()
