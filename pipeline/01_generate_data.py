# pipeline/01_generate_data.py
# ============================================================
# ÉTAPE 1 : GÉNÉRATION DES DONNÉES
# Dans un vrai projet, cette étape = connexion à une base de données
# Ici on simule des données de trading réalistes
# ============================================================

import pandas as pd
import numpy as np
import os
import json
from datetime import datetime

print("=" * 50)
print("📊 ÉTAPE 1 : Génération des données")
print("=" * 50)

# ── Créer les dossiers si nécessaire ──────────────────────
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# ── Paramètres de simulation ──────────────────────────────
np.random.seed(42)
n_jours = 500          # 500 jours de données
n_anomalies = 30       # 30 jours anormaux injectés

print(f"  → Génération de {n_jours} jours de données...")
print(f"  → Injection de {n_anomalies} anomalies...")

# ── Génération des données normales ──────────────────────
# On simule 5 features comme dans un vrai système de risk
dates = pd.bdate_range(start="2022-01-01", periods=n_jours)

data = pd.DataFrame({
    "date": dates,

    # Feature 1 : Volume de transactions (en millions)
    "volume": np.random.normal(loc=100, scale=15, size=n_jours),

    # Feature 2 : Volatilité journalière (en %)
    "volatilite": np.abs(np.random.normal(loc=1.5, scale=0.5, size=n_jours)),

    # Feature 3 : Spread bid-ask (en basis points)
    "spread": np.abs(np.random.normal(loc=5, scale=1.5, size=n_jours)),

    # Feature 4 : Position nette (en millions €)
    "position_nette": np.random.normal(loc=0, scale=3, size=n_jours),

    # Feature 5 : Nombre de trades
    "nb_trades": np.random.normal(loc=200, scale=30, size=n_jours).astype(int),
})

# ── Injection d'anomalies ─────────────────────────────────
# On choisit des jours aléatoires et on exagère les valeurs
idx_anomalies = np.random.choice(n_jours, n_anomalies, replace=False)

for idx in idx_anomalies:
    # Chaque anomalie perturbe 1 ou 2 features
    nb_features_perturbees = np.random.choice([1, 2])
    features_perturbees = np.random.choice(
        ["volume", "volatilite", "spread", "position_nette", "nb_trades"],
        nb_features_perturbees,
        replace=False
    )
    for feature in features_perturbees:
        # Multiplie par 3 à 5x la valeur normale
        data.loc[idx, feature] *= np.random.uniform(3, 5)

# ── Ajouter le label (pour évaluation seulement) ──────────
# En production, on n'a pas toujours les labels !
data["est_anomalie"] = 0
data.loc[idx_anomalies, "est_anomalie"] = 1

# ── Sauvegarder ──────────────────────────────────────────
data.to_csv("data/dataset.csv", index=False)

# Sauvegarder les métadonnées de génération
metadata = {
    "date_generation": datetime.now().isoformat(),
    "n_jours": n_jours,
    "n_anomalies": n_anomalies,
    "features": ["volume", "volatilite", "spread", "position_nette", "nb_trades"],
    "taux_anomalies": round(n_anomalies / n_jours * 100, 2)
}

with open("data/metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print(f"  ✅ Dataset sauvegardé : data/dataset.csv")
print(f"  ✅ Métadonnées sauvegardées : data/metadata.json")
print(f"  📈 Taux d'anomalies : {metadata['taux_anomalies']}%")
print()
