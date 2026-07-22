import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

def plot_attack_timeline(file_path):
    print("⏳ Loading network data...")
    # Read file and auto-strip column names
    df = pd.read_csv(file_path, skipinitialspace=True)
    df.columns = df.columns.str.strip()
    
    if 'Timestamp' not in df.columns or 'Label' not in df.columns:
        raise KeyError(" Missing required 'Timestamp' or 'Label' columns in this CSV file.")
    
    print(" Cleaning and transforming timeline variables...")
    # Clean the Label column values from trailing spaces
    df['Label'] = df['Label'].astype(str).str.strip()
    
    # 1. Map to Binary (0 = Benign, 1 = Attack)
    # This turns any variant of DDoS, Bot, or Malware into a square wave peak
    df['Attack_State'] = df['Label'].apply(lambda x: 0 if x.upper() == 'BENIGN' else 1)
    
    # 2. Parse and Sort Chronologically
    # The raw CSV rows can be mixed out of order; sorting establishes the true timeline
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    df.dropna(subset=['Timestamp'], inplace=True)
    df = df.sort_values(by='Timestamp').reset_index(drop=True)
    
    print("🎨 Generating Square Wave Timeline...")
    plt.figure(figsize=(15, 5))
    
    # plt.step(where='post') makes sharp vertical transitions like an oscilloscope
    plt.step(
        df['Timestamp'], 
        df['Attack_State'], 
        where='post', 
        color='#e63946', 
        linewidth=2, 
        label='Network State'
    )
    
    # Fill the active attack regions with translucent red to highlight duration
    plt.fill_between(
        df['Timestamp'], 
        df['Attack_State'], 
        step="post", 
        alpha=0.15, 
        color='#00FF00'
    )
    
    # 3. Configure Binary Y-Axis Labels
    plt.ylim(-0.5, 1.5)
    plt.yticks([0, 1], ['0\n(BENIGN Traffic)', '1\n(MALICIOUS Attack)'], fontsize=14, fontweight='bold')
    
    # 4. Format X-Axis Time Ticks smoothly
    ax = plt.gca()
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    plt.gcf().autofmt_xdate() # Auto-rotates timestamps so they do not overlap
    
    # Titles and Context Labels
    plt.title("Cyberattack Timeline Profile (CICIDS2017 Simulation)", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Execution Time (HH:MM)", fontsize=12, labelpad=10)
    plt.ylabel("System Status State", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    print(" Rendering graph... (Look for the popping display window)")
    plt.show()

# --- Run Graph ---
# Use your specific file (e.g., 'Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv')
file_path = "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"

try:
    plot_attack_timeline(file_path)
except FileNotFoundError:
    print(f" Error: Could not locate '{file_path}'. Verify file location.")
except KeyError as e:
    print(e)
