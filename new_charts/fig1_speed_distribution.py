#!/usr/bin/env python3
"""
Figure 1: Speed Distribution by Congestion Level
Histogram showing average speed distribution across different congestion classes
"""
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

plt.style.use('seaborn-v0_8-whitegrid')

# Load data
df = pd.read_csv('data/final_dataset.csv')

# Create figure
fig, ax = plt.subplots(figsize=(10, 6))

# Plot histogram for each congestion level
colors = {0: '#2ecc71', 1: '#f39c12', 2: '#e74c3c'}
labels = {0: 'Free Flow', 1: 'Moderate', 2: 'Heavy Congestion'}

for level in sorted(df['congestion'].unique()):
    data = df[df['congestion'] == level]['avg_speed'].dropna()
    ax.hist(data, bins=30, alpha=0.6, color=colors[level], label=f'{labels[level]} (n={len(data)})')

ax.set_xlabel('Average Speed (mph)', fontsize=12)
ax.set_ylabel('Frequency', fontsize=12)
ax.set_title('Figure 1: Speed Distribution by Congestion Level', fontsize=14, fontweight='bold')
ax.legend(loc='upper right', fontsize=10)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('new_charts/fig1_speed_distribution.png', dpi=150, bbox_inches='tight')
plt.close()

print("Figure 1 saved: new_charts/fig1_speed_distribution.png")