# ============================================================
# ÉTAPE 5 : MONITORING DU MODÈLE
# On simule un split temporel : 
#   - 1ère moitié  → référence (train)
#   - 2ème moitié  → production
# ============================================================

import pandas as pd
import numpy as np
import joblib
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

print("=" * 50)
print("🔭 ÉTAPE 5 : Monitoring du modèle")
print("=" * 50)

# ── Vérifications préalables ──────────────────────────────
for f in ["data/dataset_with_predictions.csv", "models/isolation_forest_v1.pkl"]:
    if not os.path.exists(f):
        print(f"❌ Fichier manquant : {f}")
        print("   Lance les étapes précédentes d'abord !")
        exit()

os.makedirs("reports", exist_ok=True)

# ── Chargement ────────────────────────────────────────────
print("\n📂 Chargement des données...")

df = pd.read_csv("data/dataset_with_predictions.csv")
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

model = joblib.load("models/isolation_forest_v1.pkl")

print(f"   ✅ Dataset chargé : {len(df)} lignes")

# ── Split temporel 50/50 ──────────────────────────────────
milieu = len(df) // 2
df_train = df.iloc[:milieu].copy()
df_prod  = df.iloc[milieu:].copy()

print(f"   📅 Référence (train) : {df_train['date'].min().date()} → {df_train['date'].max().date()} ({len(df_train)} lignes)")
print(f"   📅 Production        : {df_prod['date'].min().date()} → {df_prod['date'].max().date()} ({len(df_prod)} lignes)")

# ── Features ──────────────────────────────────────────────
FEATURES = ["volume", "volatilite", "spread", "position_nette", "nb_trades"]

# Vérifie que les colonnes existent
cols_manquantes = [f for f in FEATURES if f not in df.columns]
if cols_manquantes:
    print(f"❌ Colonnes manquantes : {cols_manquantes}")
    print(f"   Colonnes disponibles : {list(df.columns)}")
    exit()

X_train = df_train[FEATURES].values
X_prod  = df_prod[FEATURES].values

# ── Prédictions ───────────────────────────────────────────
print("\n🤖 Calcul des prédictions...")

preds_train = model.predict(X_train)
preds_prod  = model.predict(X_prod)

# Isolation Forest : -1 = anomalie, 1 = normal
anomalies_train = (preds_train == -1)
anomalies_prod  = (preds_prod  == -1)

taux_train = round(float(anomalies_train.mean() * 100), 2)
taux_prod  = round(float(anomalies_prod.mean()  * 100), 2)
delta      = round(taux_prod - taux_train, 2)
alerte     = abs(delta) > 5.0

print(f"   📊 Taux anomalies référence  : {taux_train}%")
print(f"   📊 Taux anomalies production : {taux_prod}%")
print(f"   📊 Delta                     : {delta:+.2f}%")
print(f"   🚨 Alerte drift              : {'OUI' if alerte else 'NON'}")

# ── Data Drift par feature (test KS) ─────────────────────
print("\n🌊 Calcul du data drift (test KS)...")

data_drift = {}
for feat in FEATURES:
    ks_stat, p_val = stats.ks_2samp(
        df_train[feat].values,
        df_prod[feat].values
    )
    drift_detecte = bool(p_val < 0.05)
    data_drift[feat] = {
        "ks_statistic": round(float(ks_stat), 4),
        "p_value":      round(float(p_val),   4),
        "drift_detecte": drift_detecte
    }
    statut = "🚨 DRIFT" if drift_detecte else "✅ OK"
    print(f"   {statut} {feat:15s} | KS={ks_stat:.4f} | p={p_val:.4f}")

nb_drifts = sum(1 for v in data_drift.values() if v["drift_detecte"])
print(f"\n   📊 Features en drift : {nb_drifts}/{len(FEATURES)}")

# ── Statistiques descriptives ─────────────────────────────
print("\n📐 Calcul des statistiques descriptives...")

stats_train = {}
stats_prod  = {}

for feat in FEATURES:
    stats_train[feat] = {
        "mean":   round(float(df_train[feat].mean()),  4),
        "std":    round(float(df_train[feat].std()),   4),
        "min":    round(float(df_train[feat].min()),   4),
        "max":    round(float(df_train[feat].max()),   4),
        "median": round(float(df_train[feat].median()), 4),
    }
    stats_prod[feat] = {
        "mean":   round(float(df_prod[feat].mean()),  4),
        "std":    round(float(df_prod[feat].std()),   4),
        "min":    round(float(df_prod[feat].min()),   4),
        "max":    round(float(df_prod[feat].max()),   4),
        "median": round(float(df_prod[feat].median()), 4),
    }

print("   ✅ Statistiques calculées")

# ── Graphique distributions ───────────────────────────────
print("\n📊 Génération du graphique...")

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle("Distributions : Référence vs Production", fontsize=14, fontweight="bold")
axes = axes.flatten()

for i, feat in enumerate(FEATURES):
    ax = axes[i]
    ax.hist(df_train[feat], bins=40, alpha=0.6, color="steelblue", label="Référence", density=True)
    ax.hist(df_prod[feat],  bins=40, alpha=0.6, color="tomato",    label="Production", density=True)
    
    drift_info = data_drift[feat]
    titre_couleur = "red" if drift_info["drift_detecte"] else "green"
    statut = "🚨 DRIFT" if drift_info["drift_detecte"] else "✅ OK"
    
    ax.set_title(f"{feat} — {statut}\np={drift_info['p_value']}", 
                 color=titre_couleur, fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

# Cache le 6ème subplot inutilisé
axes[5].set_visible(False)

plt.tight_layout()
chart_path = "reports/monitoring_chart.png"
plt.savefig(chart_path, dpi=100, bbox_inches="tight")
plt.close()
print(f"   ✅ Graphique sauvegardé : {chart_path}")

# ── Rapport JSON ──────────────────────────────────────────
print("\n💾 Sauvegarde du rapport...")

monitoring_report = {
    "taux_anomalies_train": taux_train,
    "taux_anomalies_prod":  taux_prod,
    "delta":                delta,
    "alerte":               bool(alerte),
    "nb_features_en_drift": int(nb_drifts),
    "nb_features_total":    int(len(FEATURES)),
    "data_drift":           data_drift,
    "stats_train":          stats_train,
    "stats_prod":           stats_prod,
    "periode_train": {
        "debut": str(df_train["date"].min().date()),
        "fin":   str(df_train["date"].max().date()),
        "nb_lignes": int(len(df_train))
    },
    "periode_prod": {
        "debut": str(df_prod["date"].min().date()),
        "fin":   str(df_prod["date"].max().date()),
        "nb_lignes": int(len(df_prod))
    }
}

# Validation avant écriture
output_path = "reports/monitoring_report.json"
try:
    json_str = json.dumps(monitoring_report, indent=2, ensure_ascii=False)
    json.loads(json_str)  # ← test de validation

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(json_str)

    print(f"   ✅ Rapport sauvegardé : {output_path} ({len(json_str)} caractères)")

except Exception as e:
    print(f"   ❌ Erreur sauvegarde JSON : {e}")
    exit()

# ── Résumé final ──────────────────────────────────────────
print()
print("=" * 50)
print("📋 RÉSUMÉ MONITORING")
print("=" * 50)
print(f"  Taux anomalies référence  : {taux_train}%")
print(f"  Taux anomalies production : {taux_prod}%")
print(f"  Delta                     : {delta:+.2f}%")
print(f"  Alerte drift taux         : {'🚨 OUI' if alerte else '✅ NON'}")
print(f"  Features en drift         : {nb_drifts}/{len(FEATURES)}")
print()
print("  Fichiers générés :")
print(f"    📄 {output_path}")
print(f"    📊 {chart_path}")
print()
print("✅ Étape 5 terminée — Lance maintenant : streamlit run dashboard.py")
