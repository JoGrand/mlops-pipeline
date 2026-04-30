# ============================================================
# DASHBOARD STREAMLIT — PAGE MONITORING
# lancer avec streamlit run dashboard.py
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import json
import os

# ── Fonction de chargement sécurisé ──────────────────────
def load_json_safe(path):
    """Charge un JSON avec gestion d'erreurs complète"""
    if not os.path.exists(path):
        st.error(f"❌ Fichier introuvable : `{path}`")
        st.info("👉 Lance d'abord : `python pipeline/05_monitor_model.py`")
        return None

    if os.path.getsize(path) == 0:
        st.error(f"❌ Fichier vide : `{path}`")
        st.info("👉 Relance : `python pipeline/05_monitor_model.py`")
        return None

    try:
        with open(path, "r", encoding="utf-8") as f:
            contenu = f.read().strip()
        return json.loads(contenu)
    except json.JSONDecodeError as e:
        st.error(f"❌ JSON invalide : {e}")
        st.code(contenu[:500], language="json")
        return None

# ============================================================
# PAGE MONITORING
# ============================================================
def page_monitoring():
    st.title("🔭 Monitoring du modèle")
    st.markdown("""
    Surveillance du modèle en production :
    comparaison **référence (1ère moitié)** vs **production (2ème moitié)**
    """)

    # ── Chargement ────────────────────────────────────────
    report = load_json_safe("reports/monitoring_report.json")
    if report is None:
        st.stop()

    # ── Périodes ──────────────────────────────────────────
    st.markdown("### 📅 Périodes analysées")
    col1, col2 = st.columns(2)

    with col1:
        p = report.get("periode_train", {})
        st.info(f"""
        **📚 Référence**
        - Du : `{p.get('debut', 'N/A')}`
        - Au : `{p.get('fin', 'N/A')}`
        - Lignes : `{p.get('nb_lignes', 'N/A')}`
        """)

    with col2:
        p = report.get("periode_prod", {})
        st.warning(f"""
        **🏭 Production**
        - Du : `{p.get('debut', 'N/A')}`
        - Au : `{p.get('fin', 'N/A')}`
        - Lignes : `{p.get('nb_lignes', 'N/A')}`
        """)

    st.divider()

    # ── Métriques principales ─────────────────────────────
    st.markdown("### 📊 Taux d'anomalies")

    taux_train = report.get("taux_anomalies_train", 0)
    taux_prod  = report.get("taux_anomalies_prod",  0)
    delta      = report.get("delta", 0)
    alerte     = report.get("alerte", False)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("📚 Référence", f"{taux_train}%")
    with col2:
        st.metric("🏭 Production", f"{taux_prod}%",
                  delta=f"{delta:+.2f}%",
                  delta_color="inverse")
    with col3:
        nb_drift = report.get("nb_features_en_drift", 0)
        nb_total = report.get("nb_features_total", 5)
        st.metric("🌊 Features en drift", f"{nb_drift}/{nb_total}")
    with col4:
        if alerte:
            st.metric("🚨 Alerte", "OUI", delta="⚠️ Action requise",
                      delta_color="inverse")
        else:
            st.metric("✅ Alerte", "NON", delta="Modèle stable",
                      delta_color="normal")

    # Bannière alerte
    if alerte:
        st.error("🚨 **ALERTE** : Le taux d'anomalies a dévié de plus de 5% — Réentraînement recommandé !")
    else:
        st.success("✅ Le modèle est stable — Pas de dérive significative détectée")

    st.divider()

    # ── Data Drift par feature ────────────────────────────
    st.markdown("### 🌊 Data Drift par feature")
    st.markdown("""
    > **Test KS (Kolmogorov-Smirnov)**
    > - `p_value < 0.05` → distributions différentes → 🚨 **DRIFT**
    > - `KS statistic` proche de 0 → distributions similaires → ✅ **OK**
    """)

    drift = report.get("data_drift", {})

    if drift:
        rows = []
        for feat, vals in drift.items():
            rows.append({
                "Feature":       feat,
                "KS Statistic":  vals.get("ks_statistic", "N/A"),
                "P-Value":       vals.get("p_value", "N/A"),
                "Statut":        "🚨 DRIFT" if vals.get("drift_detecte") else "✅ OK"
            })

        drift_df = pd.DataFrame(rows)
        st.dataframe(drift_df, use_container_width=True, hide_index=True)
    else:
        st.info("Aucune donnée de drift disponible")

    st.divider()

    # ── Statistiques comparatives ─────────────────────────
    st.markdown("### 📐 Statistiques comparatives")

    stats_train = report.get("stats_train", {})
    stats_prod  = report.get("stats_prod",  {})

    if stats_train and stats_prod:
        tab1, tab2 = st.tabs(["📚 Référence", "🏭 Production"])

        with tab1:
            st.dataframe(
                pd.DataFrame(stats_train).T.round(4),
                use_container_width=True
            )
        with tab2:
            st.dataframe(
                pd.DataFrame(stats_prod).T.round(4),
                use_container_width=True
            )

    st.divider()

    # ── Graphique ─────────────────────────────────────────
    st.markdown("### 📈 Distributions Référence vs Production")

    chart_path = "reports/monitoring_chart.png"
    if os.path.exists(chart_path):
        st.image(chart_path, use_column_width=True)
    else:
        st.info("📊 Graphique non disponible — relance l'étape 5")

    st.divider()

    # ── JSON brut ─────────────────────────────────────────
    with st.expander("🔍 JSON brut (debug)"):
        st.json(report)

# ── Navigation ────────────────────────────────────────────
st.set_page_config(page_title="MLOps Dashboard", layout="wide")

page = st.sidebar.selectbox("📌 Navigation", [
    "🔭 Monitoring"
])

if page == "🔭 Monitoring":
    page_monitoring()

# ── Point d'entrée ────────────────────────────────────────
# Si dashboard.py utilise un menu latéral, appelle page_monitoring()
# dans la section correspondante. Exemple :
#
# if page == "🔭 Monitoring":
#     page_monitoring()
