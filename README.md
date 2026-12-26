# Détection d’Anomalies Comportementales dans les Jeux Multijoueurs (ML Non Supervisé)

Projet de mémoire de fin d’études en Ingénierie Électronique et Informatique (Università degli Studi della Campania Luigi Vanvitelli, A.A. 2024/2025).

L’objectif est de dépasser les limites des systèmes anti-cheat classiques basés sur des signatures (signature-based, vulnérables aux attaques Zero-Day et à l’offuscation) en modélisant le comportement légitime des joueurs par Machine Learning non supervisionné afin d’isoler les anomalies économiques (Market Bots sur FIFA / EA Sports FC) et cinématiques (Aimbot sur jeux FPS / GTA Online).

> Support de présentation : les slides de soutenance sont disponibles dans [`docs/presentation_these.pdf`](./docs/presentation_these.pdf) (version originale en italien).

## 1. Méthodologie (Pipeline KDD)
1. Sélection & ingestion des données : appui sur deux jeux de données publics Kaggle (EA Sports FC 24 Complete Player Dataset et CS:GO Cheating Dataset) et construction de jeux d’exemple représentatifs pour la démonstration en Python.
2. Preprocessing : nettoyage des valeurs manquantes (`NaN`), filtrage du bruit réseau (lag spikes, packet loss) et standardisation Z-Score (`StandardScaler`).
3. Feature Engineering :
   - Cas FIFA (économie in-game) : `Transazioni_minuto`, `Rapporto_Aste_Vinte`, `Crediti_24h`, `IP_diversi_24h`.
   - Cas Shooter / GTA V (télémétrie) : `Tempo_reazione (ms)`, `Precisione_headshot (%)`, `Curvatura_Traiettoria`, `Movimenti_correttivi`.
4. Modélisation & validation :
   - K-Means (`K=2`, `k-means++`, `n_init=10`, `max_iter=300`) + projection PCA 2D pour la visualisation.
   - Validation mathématique par Coefficient de Silhouette.
   - Benchmarking avec Isolation Forest (`n_estimators=100`, ensemble d’arbres décisionnels).

## 2. Résultats obtenus
- Cas FIFA (Market Bots) : Coefficient de Silhouette de 0.883 — séparation nette entre utilisateurs légitimes et comportements automatisés (ex. ~48–52 transactions/min, >95 % d’enchères remportées).
- Cas Shooter / GTA V (Aimbot) : Coefficient de Silhouette de 0.809 — isolement des profils incompatibles avec les limites physiologiques humaines (temps de réaction < 15 ms, trajectoire linéaire, 0 mouvement correctif).
- Validation croisée : `K-Means` et `Isolation Forest` isolent exactement les mêmes anomalies sur les deux scénarios.

## 3. Comparatif K-Means vs Isolation Forest

| Critère | K-Means | Isolation Forest |
| :--- | :--- | :--- |
| Sensibilité aux outliers extrêmes | Élevée (déplace les centroïdes) | Faible (longueur de chemin) |
| Scalabilité Big Data | $O(n \cdot k \cdot d \cdot i)$ | $O(n)$ (linéaire) |
| Interprétabilité (XAI) | Boîte noire (distance opaque) | Plus interprétable (arbres de décision) |
| Hyperparamètre `K` requis | Oui (`n_clusters`) | Non (`contamination`) |

## 4. Stack technique
- Langage : Python 3
- Bibliothèques : `pandas`, `scikit-learn` (`StandardScaler`, `KMeans`, `IsolationForest`, `PCA`, `silhouette_score`), `matplotlib`, `seaborn`
- Environnement : Google Colab / Notebooks Jupyter

## 5. Structure du dépôt
- `docs/presentation_these.pdf` : présentation de soutenance.
- `src/` : scripts Python issus de l’annexe technique (cas FIFA, validation Silhouette et benchmark Isolation Forest sur données Shooter).

## 6. Sources des datasets
- EA Sports FC 24 Complete Player Dataset (Kaggle)
- CS:GO Cheating Dataset (Kaggle)

---
Mémoire encadré par le Prof. Antonio Esposito et l’Ing. Raffaele Maddaloni.

