"""Variables derivadas de grafos de transacciones.

Para cada `step` se usa una ventana con las transacciones de las
`ventana` horas anteriores (sin incluir el step actual) para evitar
fuga de información del futuro.
"""
import networkx as nx
import numpy as np
import pandas as pd

from .config import EPSILON, VENTANA_STEPS


def _ventana(df: pd.DataFrame, step: int, ventana: int) -> pd.DataFrame:
    return df[(df["step"] >= step - ventana) & (df["step"] < step)]


def agregar_centralidades(df_grafo, ventana=VENTANA_STEPS, verbose=False):
    """PageRank, grados y betweenness sobre un MultiDiGraph por ventana."""
    for col in ["pageRankOrig", "pageRankDest", "betweennessOrig"]:
        df_grafo[col] = 0.0
    for col in ["inDegreeDest", "outDegreeDest", "inDegreeOrig", "outDegreeOrig"]:
        df_grafo[col] = 0

    for step, grupo in df_grafo.groupby("step", sort=True):
        if verbose:
            print(step)
        v = _ventana(df_grafo, step, ventana)
        if v.empty:
            continue

        G = nx.from_pandas_edgelist(
            v, source="nameOrig", target="nameDest",
            edge_attr=["amount"], create_using=nx.MultiDiGraph(),
        )
        pagerank = nx.pagerank(G, alpha=0.85, weight="amount")
        betweenness = nx.betweenness_centrality(
            G, k=min(100, G.number_of_nodes()), normalized=True, seed=42
        )
        in_deg = dict(G.in_degree())
        out_deg = dict(G.out_degree())

        asignaciones = {
            "pageRankOrig": ("nameOrig", pagerank),
            "pageRankDest": ("nameDest", pagerank),
            "inDegreeOrig": ("nameOrig", in_deg),
            "betweennessOrig": ("nameOrig", betweenness),
            "outDegreeOrig": ("nameOrig", out_deg),
            "inDegreeDest": ("nameDest", in_deg),
            "outDegreeDest": ("nameDest", out_deg),
        }
        for col, (nodo_col, metrica) in asignaciones.items():
            df_grafo.loc[grupo.index, col] = grupo[nodo_col].map(metrica).fillna(0)
    return df_grafo


def agregar_katz(df_grafo, ventana=VENTANA_STEPS, verbose=False):
    """Centralidad de Katz sobre un DiGraph con pesos normalizados."""
    df_grafo["katzOrig"] = np.nan
    df_grafo["katzDest"] = np.nan

    for step, grupo in df_grafo.groupby("step", sort=True):
        if verbose:
            print(step)
        v = _ventana(df_grafo, step, ventana)
        if v.empty:
            continue

        aristas = v.groupby(["nameOrig", "nameDest"], as_index=False)["amount"].sum()
        max_amount = aristas["amount"].max()
        aristas["peso"] = aristas["amount"] / max_amount if max_amount > 0 else 1.0

        G = nx.from_pandas_edgelist(
            aristas, source="nameOrig", target="nameDest",
            edge_attr="peso", create_using=nx.DiGraph(),
        )
        max_in = max(dict(G.in_degree(weight="peso")).values())
        alpha = min(0.01, 0.5 / max(1.0, max_in))
        try:
            katz = nx.katz_centrality(
                G, alpha=alpha, beta=1.0, max_iter=1000,
                weight="peso", normalized=True,
            )
        except nx.PowerIterationFailedConvergence:
            katz = None

        if katz is not None:
            df_grafo.loc[grupo.index, "katzOrig"] = grupo["nameOrig"].map(katz).fillna(0)
            df_grafo.loc[grupo.index, "katzDest"] = grupo["nameDest"].map(katz).fillna(0)
    return df_grafo


def _jaccard(origen, destino, vecinos) -> float:
    vo = vecinos.get(origen, set())
    vd = vecinos.get(destino, set())
    union = len(vo | vd)
    return len(vo & vd) / union if union else 0.0


def agregar_neighborhood_overlap(df_grafo, ventana=VENTANA_STEPS, verbose=False):
    """Jaccard de vecinos entre origen y destino (ventana y acumulado histórico)."""
    df_grafo["NeighborhoodOverlap24hr"] = 0.0
    df_grafo["NeighborhoodOverlapHist"] = 0.0
    G_hist = nx.Graph()

    for step, grupo in df_grafo.groupby("step", sort=True):
        if verbose:
            print(step)
        v = _ventana(df_grafo, step, ventana)
        G_win = nx.from_pandas_edgelist(
            v, source="nameOrig", target="nameDest", create_using=nx.Graph()
        )
        vec_win = {n: set(G_win.neighbors(n)) for n in G_win.nodes()}
        vec_hist = {n: set(G_hist.neighbors(n)) for n in G_hist.nodes()}

        pares = list(zip(grupo["nameOrig"], grupo["nameDest"]))
        df_grafo.loc[grupo.index, "NeighborhoodOverlap24hr"] = [
            _jaccard(o, d, vec_win) for o, d in pares
        ]
        df_grafo.loc[grupo.index, "NeighborhoodOverlapHist"] = [
            _jaccard(o, d, vec_hist) for o, d in pares
        ]
        G_hist.add_edges_from(
            grupo[["nameOrig", "nameDest"]].itertuples(index=False, name=None)
        )
    return df_grafo


def agregar_flow_ratio(df_grafo):
    df_grafo["flowRatioOrig"] = df_grafo["inDegreeOrig"] / (
        df_grafo["outDegreeOrig"] + EPSILON
    )
    return df_grafo


def construir_features_grafo(df, ventana=VENTANA_STEPS, verbose=False):
    """Calcula todas las variables de grafo y las une al dataset original."""
    df_grafo = df[["step", "amount", "nameOrig", "nameDest"]].copy()
    agregar_centralidades(df_grafo, ventana, verbose)
    agregar_katz(df_grafo, ventana, verbose)
    agregar_neighborhood_overlap(df_grafo, ventana, verbose)
    agregar_flow_ratio(df_grafo)

    columnas_nuevas = df_grafo.columns.difference(df.columns)
    return df.join(df_grafo[columnas_nuevas])
