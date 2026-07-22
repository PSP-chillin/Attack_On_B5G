import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ── Load ──────────────────────────────────────────────────────────────────────
CSV_PATH = r"C:\Users\prith\Datasets\CICIDS2017\CSVs\GeneratedLabelledFlows\TrafficLabelling\Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"

print("Loading dataset...")
df = pd.read_csv(CSV_PATH, low_memory=False)

# CICIDS2017 columns have leading/trailing spaces — strip them
df.columns = df.columns.str.strip()
print(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns\n")

# ── Basic info ────────────────────────────────────────────────────────────────
print("=== Data Types ===")
print(df.dtypes.value_counts(), "\n")

print("=== Label Distribution ===")
print(df["Label"].value_counts(), "\n")
print(df["Label"].value_counts(normalize=True).mul(100).round(2).astype(str) + "%", "\n")

# ── Missing & Infinite values ─────────────────────────────────────────────────
print("=== Missing Values ===")
missing = df.isnull().sum()
print(missing[missing > 0] if missing.any() else "None", "\n")

print("=== Infinite Values ===")
numeric_cols = df.select_dtypes(include=[np.number]).columns
inf_counts = np.isinf(df[numeric_cols]).sum()
print(inf_counts[inf_counts > 0] if inf_counts.any() else "None", "\n")

# ── Descriptive stats ─────────────────────────────────────────────────────────
print("=== Descriptive Statistics (numeric) ===")
print(df[numeric_cols].describe().T.to_string(), "\n")

# ── Correlation heatmap (top 20 features) ────────────────────────────────────
top_features = df[numeric_cols].var().nlargest(20).index
plt.figure(figsize=(14, 10))
sns.heatmap(df[top_features].corr(), annot=False, cmap="coolwarm", linewidths=0.5)
plt.title("Correlation Heatmap — Top 20 High-Variance Features")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=150)
plt.show()
print("Saved: correlation_heatmap.png")

# ── Label distribution plot ───────────────────────────────────────────────────
plt.figure(figsize=(8, 4))
df["Label"].value_counts().plot(kind="bar", color=["steelblue", "tomato"])
plt.title("Traffic Label Distribution")
plt.ylabel("Count")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("label_distribution.png", dpi=150)
plt.show()
print("Saved: label_distribution.png")

# ── Feature distributions by label ───────────────────────────────────────────
key_features = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets",
                "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean"]

# Keep only features that exist in this file
key_features = [f for f in key_features if f in df.columns]

fig, axes = plt.subplots(2, 3, figsize=(16, 8))
axes = axes.flatten()
for i, feat in enumerate(key_features):
    for label in df["Label"].unique():
        subset = df[df["Label"] == label][feat].replace([np.inf, -np.inf], np.nan).dropna()
        axes[i].hist(subset, bins=60, alpha=0.6, label=label, density=True)
    axes[i].set_title(feat)
    axes[i].legend(fontsize=7)
plt.suptitle("Feature Distributions by Label")
plt.tight_layout()
plt.savefig("feature_distributions.png", dpi=150)
plt.show()
print("Saved: feature_distributions.png")

# ── Outlier summary ───────────────────────────────────────────────────────────
print("=== Outlier Summary (IQR method, top 10 features) ===")
outlier_counts = {}
for col in numeric_cols:
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR = Q3 - Q1
    outliers = ((df[col] < Q1 - 1.5 * IQR) | (df[col] > Q3 + 1.5 * IQR)).sum()
    outlier_counts[col] = outliers

outlier_series = pd.Series(outlier_counts).sort_values(ascending=False)
print(outlier_series.head(10).to_string())
