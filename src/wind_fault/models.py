"""Anomaly-detection models and evaluation for turbine SCADA data."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from .simulator import FEATURES

def _metrics(y, score, threshold=0.5):
    pred = (score >= threshold).astype(int)
    return {"roc_auc": round(float(roc_auc_score(y, score)), 4),
            "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
            "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y, pred, zero_division=0)), 4)}

def train_evaluate(df: pd.DataFrame, seed: int = 42) -> dict:
    """Time-ordered split; compare PDI rule, IsolationForest, and an MLP."""
    split = int(len(df) * 0.7)
    train, test = df.iloc[:split], df.iloc[split:]
    Xtr, Xte = train[FEATURES].values, test[FEATURES].values
    ytr, yte = train["fault"].values, test["fault"].values
    results = {}
    # 1) Physics rule: PDI threshold (tuned on train by F1 over a small grid)
    best_t, best_f1 = 0.1, -1
    for t in np.linspace(0.02, 0.3, 29):
        f1 = f1_score(ytr, (train["power_deviation_index"].values > t).astype(int), zero_division=0)
        if f1 > best_f1: best_t, best_f1 = float(t), float(f1)
    results["pdi_rule"] = _metrics(yte, test["power_deviation_index"].values, best_t)
    results["pdi_rule"]["threshold"] = round(best_t, 3)
    # 2) Unsupervised IsolationForest (trained on healthy records only)
    iso = make_pipeline(StandardScaler(),
                        IsolationForest(n_estimators=300, contamination=0.1, random_state=seed))
    iso.fit(Xtr[ytr == 0])
    score = -iso.decision_function(Xte)
    score = (score - score.min()) / (score.max() - score.min() + 1e-9)
    results["isolation_forest"] = _metrics(yte, score, 0.5)
    # 3) Supervised MLP classifier
    mlp = make_pipeline(StandardScaler(),
                        MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=400, random_state=seed))
    mlp.fit(Xtr, ytr)
    results["mlp_classifier"] = _metrics(yte, mlp.predict_proba(Xte)[:, 1], 0.5)
    results["_test_scores"] = {"y": yte, "mlp": mlp.predict_proba(Xte)[:, 1]}
    results["n_train"], results["n_test"] = int(split), int(len(test))
    results["fault_rate_test"] = round(float(yte.mean()), 4)
    return results
