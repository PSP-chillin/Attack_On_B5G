import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

def process_and_plot_iscx(file_path):
    print(" Stage 1: Ingesting and Cleaning Data...")
    df = pd.read_csv(file_path, skipinitialspace=True)
    df.columns = df.columns.str.strip()
    
    # Mathematical sanitization
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    
    # Save the cleaned class frequencies for plotting before dropping target label
    # This uses pandas value_counts to get the distribution
    class_counts = df['Label'].value_counts()
    
    # Feature matrix extraction
    cols_to_drop = ['Flow ID', 'Source IP', 'Destination IP', 'Timestamp']
    existing_drops = [col for col in cols_to_drop if col in df.columns]
    df.drop(columns=existing_drops, inplace=True)
    
    X = df.drop(columns=['Label'])
    y = df['Label']
    
    # Numeric Label conversion
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # Partition and Scale
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(" Stage 2: Training Machine Learning Brain...")
    # Using n_jobs=-1 uses all CPU cores to calculate faster
    model = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
    model.fit(X_train_scaled, y_train)
    
    # ==========================================
    # 📊 STAGE 3: DATA VISUALIZATION DASHBOARD
    # ==========================================
    print(" Stage 3: Rendering Visual Graphs...")
    
    # Create a 1-row, 2-column figure layout
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sns.set_theme(style="whitegrid") # Set aesthetics via Seaborn
    
    # ---- GRAPH 1: Class Balance/Imbalance ----
    sns.barplot(
        x=class_counts.values, 
        y=class_counts.index, 
        ax=axes[0], 
        palette="viridis",
        hue=class_counts.index,
        legend=False
    )
    axes[0].set_title("Network Traffic Class Distribution", fontsize=14, fontweight='bold')
    axes[0].set_xlabel("Logarithmic Packet Count (Log Scale Recommended for Imbalance)")
    axes[0].set_xscale('log') # Log scale prevents benign traffic from flattening attack metrics
    axes[0].set_ylabel("Traffic Type")
    
    # ---- GRAPH 2: Random Forest Feature Importance ----
    importances = model.feature_importances_
    feature_names = X.columns
    
    # Create a clean DataFrame sorted by mathematical importance weights
    feat_importances = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
    feat_importances = feat_importances.sort_values(by='Importance', ascending=False).head(10)
    
    sns.barplot(
        x='Importance', 
        y='Feature', 
        data=feat_importances, 
        ax=axes[1], 
        palette="magma",
        hue='Feature',
        legend=False
    )
    axes[1].set_title("Top 10 Most Predictive Network Features", fontsize=14, fontweight='bold')
    axes[1].set_xlabel("Gini Importance Score")
    axes[1].set_ylabel("Statistical Metric")
    
    # Final Presentation Adjustments
    plt.tight_layout()
    print(" Displaying plots... (Close the graphic window to finish script execution)")
    plt.show()

# --- Run Pipeline ---
file_path = "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv" 
try:
    process_and_plot_iscx(file_path)
except FileNotFoundError:
    print(f" Error: Could not locate '{file_path}'. Check your local directory.")
