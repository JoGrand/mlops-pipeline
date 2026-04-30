# pipeline/03_evaluate_model.py
# ============================================================
# ÉTAPE 3 : ÉVALUATION DU MODÈLE
# On mesure la qualité des prédictions vs les vraies anomalies
# Métriques clés : Precision, Recall, F1-Score
# ============================================================

import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

print("=" * 50)
print("📏 ÉTAPE 3 : Évaluation du modèle")
print("=" * 50)

# ── Charger les données avec prédictions ─────────────────
data = pd.read_csv("data/dataset_with_predictions.csv")
data["date"] = pd.to_datetime(data["date"])

y_true = data["est_anomalie"]     # Vraies anomalies (qu'on a injectées)
y_pred = data["prediction"]       # Prédictions du modèle

# ── Calcul des métriques ──────────────────────────────────
# Precision : parmi les alertes levées, combien sont vraies ?
# Recall    : parmi les vraies anomalies, combien on a trouvé ?
# F1        : moyenne harmonique de Precision et Recall

precision = precision_score(y_true, y_pred)
recall    = recall_score(y_true, y_pred)
f1        = f1_score(y_true, y_pred)
cm        = confusion_matrix(y_true, y_pred)

print(f"  📊 Precision  : {precision:.2%}")
print(f"  📊 Recall     : {recall:.2%}")
print(f"  📊 F1-Score   : {f1:.2%}")
print()

# ── Matrice de confusion ──────────────────────────────────
print("  Matrice de confusion :")
print(f"  ┌──────────────┬─────────────┬─────────────┐")
print(f"  │              │ Prédit: OK  │ Prédit: ANO │")
print(f"  ├──────────────┼─────────────┼─────────────┤")
print(f"  │ Réel: OK     │ {cm[0][0]:^11} │ {cm[0][1]:^11} │")
print(f"  │ Réel: ANOMAL │ {cm[1][0]:^11} │ {cm[1][1]:^11} │")
print(f"  └──────────────┴─────────────┴─────────────┘")

# ── Seuils de qualité ─────────────────────────────────────
# On définit des seuils minimaux pour valider le modèle
SEUIL_PRECISION = 0.50
SEUIL_RECALL    = 0.50
SEUIL_F1        = 0.50

model_valide = (
    precision >= SEUIL_PRECISION and
    recall    >= SEUIL_RECALL    and
    f1        >= SEUIL_F1
)

print()
if model_valide:
    print("  ✅ MODÈLE VALIDÉ — Les métriques passent les seuils minimaux")
else:
    print("  ❌ MODÈLE REJETÉ — Les métriques sont insuffisantes")
    print("     → En prod : on garde l'ancien modèle, on envoie une alerte")

# ── Créer le rapport ──────────────────────────────────────
rapport = {
    "date_evaluation": pd.Timestamp.now().isoformat(),
    "metriques": {
        "precision": round(precision, 4),
        "recall":    round(recall, 4),
        "f1_score":  round(f1, 4),
    },
    "seuils": {
        "precision": SEUIL_PRECISION,
        "recall":    SEUIL_RECALL,
        "f1":        SEUIL_F1,
    },
    "model_valide": model_valide,
    "confusion_matrix": cm.tolist(),
    "n_vraies_anomalies":   int(y_true.sum()),
    "n_anomalies_detectees": int(y_pred.sum()),
}

with open("reports/evaluation_report.json", "w") as f:
    json.dump(rapport, f, indent=2)

print(f"  ✅ Rapport sauvegardé : reports/evaluation_report.json")

# ── Graphique d'évaluation ────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(14, 8))
fig.suptitle("📏 Évaluation du Modèle MLOps", fontsize=14, fontweight="bold")

# Graph 1 : Anomaly score dans le temps
ax1 = axes[0]
ax1.plot(data["date"], data["anomaly_score"],
         color="steelblue", linewidth=0.8, alpha=0.7, label="Anomaly Score")
ax1.axhline(0, color="red", linestyle="--", linewidth=1, label="Seuil (0)")

# Marquer les vraies anomalies
vraies = data[data["est_anomalie"] == 1]
ax1.scatter(vraies["date"], vraies["anomaly_score"],
            color="red", s=40, zorder=5, label=f"Vraies anomalies ({len(vraies)})")

# Marquer les faux positifs
fp = data[(data["prediction"] == 1) & (data["est_anomalie"] == 0)]
ax1.scatter(fp["date"], fp["anomaly_score"],
            color="orange", s=40, marker="x", zorder=5,
            label=f"Faux positifs ({len(fp)})")

ax1.set_title("Anomaly Score dans le temps")
ax1.legend(fontsize=8)
ax1.grid(True, alpha=0.3)
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax1.tick_params(axis='x', rotation=30)

# Graph 2 : Barres métriques
ax2 = axes[1]
metriques_noms   = ["Precision", "Recall", "F1-Score"]
metriques_valeurs = [precision, recall, f1]
couleurs = ["green" if v >= 0.5 else "red" for v in metriques_valeurs]

bars = ax2.bar(metriques_noms, metriques_valeurs,
               color=couleurs, alpha=0.7, edgecolor="black")
ax2.axhline(0.5, color="red", linestyle="--", linewidth=1.5, label="Seuil minimal (50%)")
ax2.set_ylim(0, 1)
ax2.set_title("Métriques de qualité du modèle")
ax2.legend()

for bar, val in zip(bars, metriques_valeurs):
    ax2.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + 0.02,
             f"{val:.1%}", ha="center", fontweight="bold")

plt.tight_layout()
plt.savefig("reports/evaluation_chart.png", dpi=150, bbox_inches="tight")
plt.close()

print(f"  ✅ Graphique sauvegardé : reports/evaluation_chart.png")
print()
