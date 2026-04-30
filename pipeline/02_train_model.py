# pipeline/02_train_model.py
# ============================================================
# ÉTAPE 2 : ENTRAÎNEMENT DU MODÈLE
# On utilise Isolation Forest — un algo non supervisé
# = il apprend ce qu'est "normal" sans avoir besoin de labels
# ============================================================

import pandas as pd
import numpy as np
import joblib
import json
import os
from datetime import datetime
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

print("=" * 50)
print("🤖 ÉTAPE 2 : Entraînement du modèle")
print("=" * 50)

# ── Charger les données ───────────────────────────────────
print("  → Chargement des données...")
data = pd.read_csv("data/dataset.csv")
features = ["volume", "volatilite", "spread", "position_nette", "nb_trades"]
X = data[features]
print(f"  → {len(X)} observations, {len(features)} features")

# ── Split train / test ────────────────────────────────────
# On entraîne sur les 80% premiers jours (données historiques)
# On teste sur les 20% derniers jours (données récentes)
split_idx = int(len(X) * 0.8)
X_train = X.iloc[:split_idx]
X_test  = X.iloc[split_idx:]
print(f"  → Train : {len(X_train)} jours | Test : {len(X_test)} jours")

# ── Créer le pipeline ML ──────────────────────────────────
# Pipeline = enchaîne automatiquement les étapes
# Étape 1 : StandardScaler  → met toutes les features à la même échelle
# Étape 2 : IsolationForest → détecte les anomalies
print("  → Construction du pipeline...")

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    # contamination = % d'anomalies qu'on s'attend à trouver
    # n_estimators = nombre d'arbres (plus = plus précis mais plus lent)
    ("model", IsolationForest(
        contamination=0.06,   # ~6% d'anomalies attendues
        n_estimators=100,
        random_state=42,
        n_jobs=-1             # utilise tous les coeurs CPU
    ))
])

# ── Entraînement ──────────────────────────────────────────
print("  → Entraînement en cours...")
pipeline.fit(X_train)
print("  → Entraînement terminé !")

# ── Prédictions ───────────────────────────────────────────
# IsolationForest retourne : -1 = anomalie, 1 = normal
# On convertit en : 1 = anomalie, 0 = normal
data["prediction"] = pipeline.predict(X)
data["prediction"] = (data["prediction"] == -1).astype(int)

# Score d'anomalie (plus c'est négatif, plus c'est anormal)
data["anomaly_score"] = pipeline.decision_function(X)

# ── Sauvegarder le modèle ─────────────────────────────────
# joblib = librairie pour sauvegarder des objets Python
model_path = "models/isolation_forest_v1.pkl"
joblib.dump(pipeline, model_path)
print(f"  ✅ Modèle sauvegardé : {model_path}")

# ── Sauvegarder les données avec prédictions ──────────────
data.to_csv("data/dataset_with_predictions.csv", index=False)

# ── Sauvegarder les infos du modèle ──────────────────────
model_info = {
    "version": "v1",
    "date_entrainement": datetime.now().isoformat(),
    "algorithme": "IsolationForest",
    "features": features,
    "n_train": len(X_train),
    "n_test": len(X_test),
    "contamination": 0.06,
    "n_estimators": 100,
    "model_path": model_path
}

with open("models/model_info.json", "w") as f:
    json.dump(model_info, f, indent=2)

print(f"  ✅ Infos modèle sauvegardées : models/model_info.json")
print(f"  📊 Anomalies détectées : {data['prediction'].sum()} / {len(data)}")
print()
