# ------------------------------------------------------------
# MIS – Rural Housing Development
# Full Unsupervised Analysis in ONE Python File
# Run using:  python mis_unsupervised_analysis.py
# ------------------------------------------------------------

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans


# ================================
# 1️⃣ LOAD DATA
# ================================
print("\nLoading dataset...")
df = pd.read_csv("mixed_rural_housing_10000.csv")
print("Dataset Shape:", df.shape)
print(df.head())


# ================================
# 2️⃣ DEFINE NUMERICAL COLUMNS
# ================================
num_cols = [
    "house_age_years", "rooms", "monthly_income_INR",
    "distance_to_road_km", "population_density_per_km2",
    "glcm_entropy", "glcm_energy", "glcm_contrast",
    "glcm_homogeneity", "vulnerability_score"
]

df_num = df[num_cols]


# ================================
# 3️⃣ MISSING VALUE CHECK
# ================================
print("\nMissing Values:\n", df.isnull().sum())


# ================================
# 4️⃣ HISTOGRAMS
# ================================
print("\nGenerating Histograms...")
df_num.hist(figsize=(14, 10), bins=25, color="royalblue")
plt.suptitle("Distribution of Numerical Features", fontsize=16)
plt.savefig("output_histograms.png")
plt.close()


# ================================
# 5️⃣ KDE DENSITY PLOTS
# ================================
print("\nGenerating Density Plots...")
for col in num_cols:
    plt.figure(figsize=(6,4))
    sns.kdeplot(df[col], shade=True, color="navy")
    plt.title(f"Density Plot: {col}")
    plt.savefig(f"density_{col}.png")
    plt.close()


# ================================
# 6️⃣ CORRELATION HEATMAP
# ================================
print("\nGenerating Correlation Heatmap...")
plt.figure(figsize=(10,8))
sns.heatmap(df_num.corr(), annot=True, cmap="viridis")
plt.title("Correlation Heatmap – Rural Housing Numerical Features")
plt.savefig("correlation_heatmap.png")
plt.close()


# ================================
# 7️⃣ SCALING
# ================================
print("\nScaling data...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_num)


# ================================
# 8️⃣ PCA (2 COMPONENTS)
# ================================
print("\nApplying PCA...")
pca = PCA(n_components=2)
pca_2d = pca.fit_transform(X_scaled)
df["PCA1"] = pca_2d[:, 0]
df["PCA2"] = pca_2d[:, 1]

print("Explained Variance:", pca.explained_variance_ratio_)


# ================================
# 9️⃣ K-MEANS CLUSTERING
# ================================
print("\nRunning K-Means Clustering...")
kmeans = KMeans(n_clusters=3, random_state=42)
df["cluster"] = kmeans.fit_predict(X_scaled)

print("\nSample Clustered Data:")
print(df[["house_age_years","rooms","monthly_income_INR",
          "vulnerability_score","cluster"]].head())


# ================================
# 🔟 PCA CLUSTER VISUALIZATION
# ================================
print("\nGenerating PCA Cluster Plot...")
plt.figure(figsize=(8,6))
sns.scatterplot(x=df["PCA1"], y=df["PCA2"], hue=df["cluster"], palette="Set1")
plt.title("Cluster Visualization (PCA 2D)")
plt.savefig("pca_cluster_plot.png")
plt.close()


# ================================
# 1️⃣1️⃣ BIN VULNERABILITY SCORE
# ================================
print("\nCreating Vulnerability Classes...")
df["vuln_class"] = pd.qcut(df["vulnerability_score"], q=3,
                           labels=["Low","Medium","High"])


# ================================
# 1️⃣2️⃣ CLUSTER vs VULNERABILITY MATRIX
# ================================
print("\nGenerating Cluster vs Vulnerability Matrix...")
cross_tab = pd.crosstab(df["vuln_class"], df["cluster"])
print("\nCross-Tabulation:\n", cross_tab)

plt.figure(figsize=(7,5))
sns.heatmap(cross_tab, annot=True, cmap="RdYlGn", fmt="d")
plt.title("Cluster vs Vulnerability Severity")
plt.xlabel("Cluster")
plt.ylabel("Vulnerability Class")
plt.savefig("cluster_vs_vuln_heatmap.png")
plt.close()


# ================================
# 1️⃣3️⃣ SAVE FINAL DATASET
# ================================
df.to_csv("rural_housing_clustered_output.csv", index=False)
print("\nFinal clustered data saved as rural_housing_clustered_output.csv")

print("\n🎉 ANALYSIS COMPLETE! All graphs saved in the current folder.")
