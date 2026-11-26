"""Constantes y definiciones de variables del proyecto."""

DATA_PATH = "paysim4.csv"
RANDOM_STATE = 42
EPSILON = 1e-6
VENTANA_STEPS = 24  

COLUMNAS = [
    "step", "type", "amount",
    "nameOrig", "oldbalanceOrg", "newbalanceOrig",
    "nameDest", "oldbalanceDest", "newbalanceDest",
    "isFraud", "isFlaggedFraud", "isUnauthorizedOverdraft", "isSuccessful",
]

TARGET = "isFraud"

VARIABLES_MONTO = ["amount", "oldbalanceDest", "oldbalanceOrg", "type"]

VARIABLES_GRAFOS = [
    "NeighborhoodOverlap24hr", "NeighborhoodOverlapHist", "flowRatioOrig",
    "inDegreeDest", "inDegreeOrig", "katzDest", "katzOrig",
    "outDegreeDest", "outDegreeOrig", "pageRankDest", "pageRankOrig",
    "betweennessOrig",
]

VARIABLES_COMPLETAS = [
    "step", "type", "amount", "oldbalanceDest", "oldbalanceOrg",
    "NeighborhoodOverlap24hr", "NeighborhoodOverlapHist", "flowRatioOrig",
    "inDegreeDest", "inDegreeOrig", "katzDest", "katzOrig",
    "outDegreeDest", "outDegreeOrig", "pageRankDest", "pageRankOrig",
    "betweennessOrig",
]

XGB_PARAMS = dict(
    n_estimators=400,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    reg_alpha=0.1,
    reg_lambda=5,
    objective="binary:logistic",
    eval_metric="aucpr",
    tree_method="hist",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

OCSVM_PARAMS = dict(kernel="rbf", gamma="scale", nu=0.01, cache_size=1000)
OCSVM_MAX_MUESTRAS = 10_000
