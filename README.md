<div align="center">

# 🤖 MLOps Pipeline
### Détection d'anomalies sur données de trading avec Isolation Forest

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.x-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Status](https://img.shields.io/badge/Status-Active-00C853?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

<br/>

> **Pipeline MLOps end-to-end** : de la simulation de données de trading  
> jusqu'au monitoring en production — entièrement automatisé.

<br/>
Simulation → Entraînement → Évaluation → Serving → Monitoring → Dashboard
</div>

---

## 🎯 À propos du projet

**MLOps Pipeline** implémente un cycle de vie ML complet pour la **détection d'anomalies sur des données de marché simulées**.  

Le modèle **Isolation Forest** analyse en continu les flux de trading pour identifier les comportements suspects : pics de volume, mouvements de prix anormaux, volatilité excessive.

### 🧠 Pourquoi Isolation Forest ?

Voici ton README complet et sexy :

<div align="center">

# 🤖 MLOps Pipeline
### Détection d'anomalies sur données de trading avec Isolation Forest

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.x-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Status](https://img.shields.io/badge/Status-Active-00C853?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

<br/>

> **Pipeline MLOps end-to-end** : de la simulation de données de trading  
> jusqu'au monitoring en production — entièrement automatisé.

<br/>

Simulation → Entraînement → Évaluation → Serving → Monitoring → Dashboard


</div>

---

## 🎯 À propos du projet

**MLOps Pipeline** implémente un cycle de vie ML complet pour la **détection d'anomalies sur des données de marché simulées**.  

Le modèle **Isolation Forest** analyse en continu les flux de trading pour identifier les comportements suspects : pics de volume, mouvements de prix anormaux, volatilité excessive.

### 🧠 Pourquoi Isolation Forest ?

✅ Aucun label nécessaire       → Apprentissage non supervisé
✅ Efficace sur données rares   → Les anomalies sont par définition rares
✅ Rapide à entraîner           → Idéal pour des données temps réel
✅ Interprétable                → Anomaly score entre -1 et 1


---

## 📁 Structure du projet

mlops-pipeline/
│
├── 📂 pipeline/
│   ├── 01_generate_data.py     # 🏭 Simulation de données de trading
│   ├── 02_train_model.py       # 🧠 Entraînement Isolation Forest
│   ├── 03_evaluate_model.py    # 📊 Évaluation & métriques
│   ├── 04_serve_model.py       # 🚀 Serving du modèle (API)
│   └── 05_monitor_model.py     # 🔍 Monitoring en production
│
├── 📂 data/
│   └── trading_data.csv        # Données simulées
│
├── 📂 models/
│   └── isolation_forest.pkl    # Modèle sérialisé
│
├── 📂 reports/
│   ├── evaluation_chart.png    # 📈 Graphique d'évaluation
│   └── monitoring_chart.png    # 📉 Graphique de monitoring
│
├── dashboard.py                # 🖥️ Dashboard Streamlit
├── requirements.txt
└── README.md


---

## ⚡ Quickstart

### 1️⃣ Cloner le projet

```bash
git clone https://github.com/JoGrand/mlops-pipeline.git
cd mlops-pipeline

2️⃣ Installer les dépendances

pip install -r requirements.txt

3️⃣ Lancer le pipeline complet

# Étape par étape
python pipeline/01_generate_data.py
python pipeline/02_train_model.py
python pipeline/03_evaluate_model.py
python pipeline/04_serve_model.py
python pipeline/05_monitor_model.py

# Puis le dashboard
streamlit run dashboard.py

🔄 Pipeline détaillé

┌──────────────────────────────────────────────────────────────────┐
│                        MLOPS PIPELINE                            │
│                                                                  │
│  ┌─────────────┐                                                 │
│  │  01 · DATA  │  Simulation OHLCV, volumes, spreads,           │
│  │  GENERATION │  events aléatoires, injection d'anomalies       │
│  └──────┬──────┘                                                 │
│         │  trading_data.csv                                      │
│         ▼                                                        │
│  ┌─────────────┐                                                 │
│  │  02 · TRAIN │  Isolation Forest · contamination=0.05         │
│  │   MODEL     │  Features: prix, volume, volatilité, rendement  │
│  └──────┬──────┘                                                 │
│         │  isolation_forest.pkl                                  │
│         ▼                                                        │
│  ┌─────────────┐                                                 │
│  │  03 · EVAL  │  Anomaly scores · Precision / Recall           │
│  │   MODEL     │  ──────────────────────────────────────────    │
│  └──────┬──────┘       📊 evaluation_chart.png                  │
│         │                                                        │
│         ▼                                                        │
│  ┌─────────────┐                                                 │
│  │  04 · SERVE │  Chargement du modèle · Prédictions            │
│  │   MODEL     │  Scoring en temps réel sur nouveaux points      │
│  └──────┬──────┘                                                 │
│         │                                                        │
│         ▼                                                        │
│  ┌─────────────┐                                                 │
│  │  05 · MONI  │  Drift détection · Alertes · Logs              │
│  │   TORING    │  ──────────────────────────────────────────    │
│  └──────┬──────┘       📉 monitoring_chart.png                  │
│         │                                                        │
│         ▼                                                        │
│  ┌─────────────┐                                                 │
│  │  DASHBOARD  │  Interface Streamlit · KPIs · Graphiques        │
│  │  Streamlit  │  → http://localhost:8501                        │
│  └─────────────┘                                                 │
└──────────────────────────────────────────────────────────────────┘

📊 Évaluation du modèle

    Résultats obtenus sur les données de trading simulées

<img src="reports/evaluation_chart.png" alt="Evaluation Chart" />
Métrique 	Description
🔴 Points rouges 	Anomalies détectées par le modèle
🟢 Points verts 	Observations normales
📉 Anomaly Score 	Score entre -1 (anomalie) et 1 (normal)
🎯 Contamination 	5% des points considérés comme anormaux
🔍 Monitoring en production

    Surveillance continue du comportement du modèle après déploiement

<img src="reports/monitoring_chart.png" alt="Monitoring Chart" />
Indicateur 	Signification
📈 Drift score 	Dérive des données d'entrée dans le temps
🚨 Alert threshold 	Seuil de déclenchement d'une alerte
🔁 Retrain trigger 	Signal automatique de ré-entraînement
🖥️ Dashboard Streamlit

Le dashboard centralise tout le pipeline en une interface visuelle :

┌─────────────────────────────────────────────┐
│  📊 MLOps Dashboard                          │
│  ─────────────────────────────────────────  │
│                                             │
│  KPIs ──────────────────────────────────── │
│  [ 1,247 points ]  [ 62 anomalies ]        │
│  [ Score moyen: -0.23 ]  [ Drift: OK ✅ ]  │
│                                             │
│  Timeline des anomalies ──────────────────  │
│  █░░░░░░█░░░░░░░░░░░█░░░░░░░░░░░░░░░░█░░  │
│                                             │
│  Distribution des scores ─────────────────  │
│  ████████████▒▒▒░░░░░░░░░░░░              │
│                                             │
│  Table des événements ────────────────────  │
│  Date       │ Score │ Type    │ Sévérité   │
│  2024-01-03 │ -0.87 │ Volume  │ 🔴 HAUTE   │
│  2024-01-07 │ -0.61 │ Prix    │ 🟡 MOYENNE │
│                                             │
└─────────────────────────────────────────────┘

streamlit run dashboard.py
# → http://localhost:8501

🧪 Données simulées

Le script 01_generate_data.py génère des données réalistes de trading :

Features générées :
├── 💰 Prix OHLCV         → Open, High, Low, Close, Volume
├── 📊 Rendements          → Daily returns, log-returns
├── 📉 Volatilité          → Rolling std sur N jours
├── 📈 Momentum            → RSI, moving averages
└── 🚨 Anomalies injectées → Pics, crashes, volume spikes

📦 Requirements

pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
matplotlib>=3.7
streamlit>=1.28
joblib>=1.3
scipy>=1.11

🚨 Niveaux d'alerte
Anomaly Score 	Niveau 	Action
> -0.2 	✅ Normal 	Aucune action
-0.2 à -0.5 	⚠️ Suspect 	Surveillance renforcée
-0.5 à -0.8 	🟠 Anormal 	Investigation requise
< -0.8 	🔴 Critique 	Alerte immédiate
🤝 Contribution

    Fork le projet
    Crée ta branche (git checkout -b feature/amelioration)
    Commit (git commit -m '✨ Ajout nouvelle feature')
    Push (git push origin feature/amelioration)
    Ouvre une Pull Request

📄 Licence

MIT License — libre d'utilisation, de modification et de distribution.
<div align="center">

⭐ Star le projet si il t'a été utile !
<br/>

Fait avec ❤️ et ☕ par JoGrand
<br/>

<img src="https://img.shields.io/badge/GitHub-JoGrand-181717?style=for-the-badge&logo=github" alt="GitHub" />
</div> ``` 