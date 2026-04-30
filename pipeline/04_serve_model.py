# pipeline/04_serve_model.py
# ============================================================
# ÉTAPE 4 : SERVIR LE MODÈLE
# On crée une fonction "predict" réutilisable
# En prod : cette étape devient une vraie API (Flask, FastAPI)
# Ici : version simplifiée pour débutant
# ============================================================

import pandas as pd
import numpy as np
import joblib
import json
from datetime import datetime

print("=" * 50)
print("🌐 ÉTAPE 4 : Serving du modèle")
print("=" * 50)

# ── Charger le modèle sauvegardé ─────────────────────────
print("  → Chargement du modèle...")
pipeline = joblib.load("models/isolation_forest_v1.pkl")

with open("models/model_info.json") as f:
    model_info = json.load(f)

features = model_info["features"]
print(f"  → Modèle chargé : version {model_info['version']}")
print(f"  → Entraîné le   : {model_info['date_entrainement'][:10]}")

# ── Fonction de prédiction ────────────────────────────────
# C'est le coeur du "serving" : une fonction propre et réutilisable
def predict(volume, volatilite, spread, position_nette, nb_trades):
    """
    Prédit si une observation est une anomalie.
    
    Retourne un dictionnaire avec :
    - est_anomalie (bool)
    - anomaly_score (float) — plus négatif = plus anormal
    - niveau_risque (str) — Normal / Warning / Critical
    - timestamp
    """
    # Créer le DataFrame avec les bonnes colonnes
    X_new = pd.DataFrame([{
        "volume":         volume,
        "volatilite":     volatilite,
        "spread":         spread,
        "position_nette": position_nette,
        "nb_trades":      nb_trades,
    }])
    
    # Prédiction : -1 = anomalie, 1 = normal
    pred  = pipeline.predict(X_new)[0]
    score = pipeline.decision_function(X_new)[0]
    
    est_anomalie = (pred == -1)
    
    # Niveau de risque basé sur le score
    if score > -0.05:
        niveau = "Normal"
    elif score > -0.1:
        niveau = "Warning"
    else:
        niveau = "Critical"
    
    return {
        "est_anomalie":   bool(est_anomalie),
        "anomaly_score":  round(float(score), 4),
        "niveau_risque":  niveau,
        "timestamp":      datetime.now().isoformat(),
    }

# ── Test avec quelques observations ──────────────────────
print()
print("  📋 Tests de la fonction predict :")
print()

cas_tests = [
    {
        "nom": "Jour normal",
        "data": dict(volume=100, volatilite=1.5, spread=5,
                     position_nette=1, nb_trades=200)
    },
    {
        "nom": "Volume anormal (x4)",
        "data": dict(volume=400, volatilite=1.5, spread=5,
                     position_nette=1, nb_trades=200)
    },
    {
        "nom": "Plusieurs features anormales",
        "data": dict(volume=350, volatilite=8.0, spread=20,
                     position_nette=15, nb_trades=800)
    },
    {
        "nom": "Spread suspect",
        "data": dict(volume=105, volatilite=1.6, spread=25,
                     position_nette=0.5, nb_trades=195)
    },
]

resultats = []
for cas in cas_tests:
    result = predict(**cas["data"])
    resultats.append({**cas, "result": result})
    
    emoji = "🚨" if result["est_anomalie"] else "✅"
    print(f"  {emoji} {cas['nom']}")
    print(f"     Score : {result['anomaly_score']:.4f}")
    print(f"     Niveau: {result['niveau_risque']}")
    print()

# ── Sauvegarder les résultats de test ─────────────────────
test_results = [
    {
        "nom": r["nom"],
        "est_anomalie": r["result"]["est_anomalie"],
        "score": r["result"]["anomaly_score"],
        "niveau": r["result"]["niveau_risque"],
    }
    for r in resultats
]

with open("reports/serving_tests.json", "w") as f:
    json.dump(test_results, f, indent=2)

print(f"  ✅ Tests sauvegardés : reports/serving_tests.json")
print()

# ── Rendre la fonction importable ─────────────────────────
# Si un autre script fait "from pipeline.04_serve_model import predict"
# il peut utiliser directement cette fonction
print("  💡 La fonction predict() est prête à être utilisée")
print("     depuis dashboard.py ou une API externe")
print()
