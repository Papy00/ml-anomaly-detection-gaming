import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from matplotlib.lines import Line2D

# Configurazione grafica
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

# 1. Dataset economico (esempio rappresentativo - Caso Studio FIFA)
data_fifa = {
    "ID_GIOCATORE": ["U_1042", "U_8831", "U_2311", "U_5521", "U_8899", "U_1101", "U_9901", "U_9902"],
    "Transazioni_minuto": [2.5, 1.2, 3.1, 1.8, 2.2, 1.5, 48.7, 52.1],
    "Rapporto_Aste_Vinte": [0.35, 0.40, 0.22, 0.30, 0.45, 0.38, 0.95, 0.98],
    "Crediti_24h": [45000, 12500, 8000, 22000, 31000, 15000, 1250000, 1350000],
    "IP_diversi_24h": [1, 1, 2, 1, 1, 1, 4, 5],
}
df_fifa = pd.DataFrame(data_fifa)

# 2. Preprocessing e standardizzazione Z-Score
features_fifa = df_fifa.drop(["ID_GIOCATORE"], axis=1)
scaler = StandardScaler()
df_scaled = pd.DataFrame(scaler.fit_transform(features_fifa), columns=features_fifa.columns)

# 3. Addestramento (Fit) K-Means
kmeans_model = KMeans(n_clusters=2, random_state=42, n_init=10, max_iter=300)
kmeans_model.fit(df_scaled)
cluster_labels = kmeans_model.labels_

# 4. Proiezione PCA 2D e visualizzazione
pca = PCA(n_components=2)
principal_components = pca.fit_transform(df_scaled)
df_pca = pd.DataFrame(data=principal_components, columns=["PC1", "PC2"])
df_pca["Cluster"] = cluster_labels
df_pca["ID_GIOCATORE"] = df_fifa["ID_GIOCATORE"]

plt.figure(figsize=(10, 6))
sns.scatterplot(
    x="PC1",
    y="PC2",
    hue="Cluster",
    data=df_pca,
    palette=["#2ca02c", "#d62728"],
    s=150,
    edgecolor="black",
    legend=False,
)

for i in range(df_pca.shape[0]):
    plt.text(
        df_pca.PC1[i] + 0.1,
        df_pca.PC2[i],
        df_pca.ID_GIOCATORE[i],
        horizontalalignment="left",
        color="black",
        weight="semibold",
    )

elementi_legenda = [
    Line2D([0], [0], marker="o", color="w", label="Utenti Legittimi", markerfacecolor="#2ca02c", markersize=10, markeredgecolor="black"),
    Line2D([0], [0], marker="o", color="w", label="Anomalie (Bot)", markerfacecolor="#d62728", markersize=10, markeredgecolor="black"),
]

plt.title("Dimostrazione Pratica: K-Means su Market Bots FIFA", fontweight="bold")
plt.xlabel("Componente Principale 1 (Volume Attività)")
plt.ylabel("Componente Principale 2 (Efficienza)")
plt.legend(handles=elementi_legenda, title="Gruppo Assegnato", loc="upper right")
plt.show()
```[cite: 81, 82]

---

### File 2: `src/silhouette_validation.py`

```python
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# Dataset FIFA
data_fifa = {
    "ID_GIOCATORE": ["U_1042", "U_8831", "U_2311", "U_5521", "U_8899", "U_1101", "U_9901", "U_9902"],
    "Transazioni_minuto": [2.5, 1.2, 3.1, 1.8, 2.2, 1.5, 48.7, 52.1],
    "Rapporto_Aste_Vinte": [0.35, 0.40, 0.22, 0.30, 0.45, 0.38, 0.95, 0.98],
    "Crediti_24h": [45000, 12500, 8000, 22000, 31000, 15000, 1250000, 1350000],
    "IP_diversi_24h": [1, 1, 2, 1, 1, 1, 4, 5],
}
df_fifa = pd.DataFrame(data_fifa)
features_fifa = df_fifa.drop(["ID_GIOCATORE"], axis=1)

# Standardizzazione e K-Means
scaler = StandardScaler()
df_scaled = pd.DataFrame(scaler.fit_transform(features_fifa), columns=features_fifa.columns)
kmeans_model = KMeans(n_clusters=2, random_state=42, n_init=10, max_iter=300)
cluster_labels = kmeans_model.fit_predict(df_scaled)

# Calcolo Silhouette Score
score_fifa = silhouette_score(df_scaled, cluster_labels)
print("=====================================================")
print(" VALIDAZIONE MATEMATICA DEI MODELLI (K-MEANS K=2)")
print("=====================================================")
print(f"Caso Studio FIFA - Coefficiente di Silhouette: {score_fifa:.3f}")
print("=====================================================")
```[cite: 81, 82, 83]

---

### File 3: `src/isolation_forest_shooter_aimbot.py`

```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

sns.set_theme(style="whitegrid")

# 1. Dataset cinematico (esempio rappresentativo - Caso Studio Shooter / GTA V)
data_shooter = {
    "ID_GIOCATORE": ["U_1120", "U_3341", "U_4099", "U_8821", "U_9911", "U_7712", "U_7713"],
    "Tempo_reazione (ms)": [245, 198, 280, 210, 260, 12, 8],
    "Precisione_headshot (%)": [42.5, 55.0, 38.0, 48.0, 40.0, 98.5, 99.0],
    "Curvatura_Traiettoria": [3, 2, 3, 2, 3, 0, 0],
    "Movimenti_correttivi": [3, 2, 4, 2, 3, 0, 0],
}
df_shooter = pd.DataFrame(data_shooter)

# Preprocessing e PCA
features_shooter = df_shooter.drop(["ID_GIOCATORE"], axis=1)
scaler_shooter = StandardScaler()
df_scaled_shooter = pd.DataFrame(scaler_shooter.fit_transform(features_shooter), columns=features_shooter.columns)

pca_shooter = PCA(n_components=2)
df_pca_shooter = pd.DataFrame(data=pca_shooter.fit_transform(df_scaled_shooter), columns=["PC1", "PC2"])
df_pca_shooter["ID_GIOCATORE"] = df_shooter["ID_GIOCATORE"]

# 2. Addestramento (Fit) Isolation Forest
iso_forest_shooter = IsolationForest(n_estimators=100, contamination=0.28, random_state=42)
iso_forest_shooter.fit(df_scaled_shooter)

# 3. Predizione (Predict)
iso_labels_shooter = iso_forest_shooter.predict(df_scaled_shooter)
df_pca_shooter["Iso_Cluster"] = [
    "Anomalia (Aimbot)" if label == -1 else "Input Umano" for label in iso_labels_shooter
]

# 4. Grafico comparativo
plt.figure(figsize=(10, 6))
sns.scatterplot(
    x="PC1",
    y="PC2",
    data=df_pca_shooter,
    hue="Iso_Cluster",
    palette={"Input Umano": "#2ca02c", "Anomalia (Aimbot)": "#d62728"},
    s=150,
    edgecolor="black",
)

for i in range(df_pca_shooter.shape[0]):
    plt.text(
        df_pca_shooter.PC1[i] + 0.1,
        df_pca_shooter.PC2[i],
        df_pca_shooter.ID_GIOCATORE[i],
        horizontalalignment="left",
        color="black",
        weight="semibold",
    )

plt.title("Dimostrazione Pratica: Isolation Forest su Aimbot", fontweight="bold")
plt.xlabel("Componente 1 (Cinematica e Correzioni)")
plt.ylabel("Componente 2 (Tempi di Reazione)")
plt.legend(title="Verdetto Algoritmo", loc="upper right")
plt.show()
```[cite: 76, 83, 84]

---
