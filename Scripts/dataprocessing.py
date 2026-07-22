import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

def process_iscx_csv(file_path):
    print("Loading...")
    df = pd.read_csv(file_path, skipinitialspace=True)
    
    df.columns = df.columns.str.strip()
    
    print("Removing the infinite and NaN values")
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True) 
    
    cols_to_drop = ['Flow ID', 'Source IP', 'Destination IP', 'Timestamp']
    existing_drops = [col for col in cols_to_drop if col in df.columns]
    df.drop(columns=existing_drops, inplace=True)
    
    X = df.drop(columns=['Label'])
    y = df['Label']
    
    print("Encoding the values")
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    for index, class_name in enumerate(label_encoder.classes_):
        print(f"   Class {index}: {class_name}")
        
    return X, y_encoded, label_encoder

file_path = "Friday-WorkingHours-Morning.pcap_ISCX.csv" 

try:
    X, y, encoder = process_iscx_csv(file_path)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("\n The Process is Complete")
    print(f"Training Shape: {X_train_scaled.shape}")
    print(f"Testing Shape:  {X_test_scaled.shape}")

except FileNotFoundError:
    print(f" Error: Could not find the file '{file_path}'. Please check the path.")


