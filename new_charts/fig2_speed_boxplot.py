#!/usr/bin/env python3
"""
Figure 2: Speed Distribution Boxplot by Congestion Level
Boxplot showing speed distribution across congestion classes
"""
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

plt.style.use('seaborn-v0_8-whitegrid')

df = pd.read_csv('data/final_dataset.csv')

fig, ax = plt.subplots(figsize=(10, 6))

# Prepare data
labels_map = {0: 'Free Flow\n(0)', 1: 'Moderate\n(1)', 2: 'Heavy\n(2)'}
colors = ['#2ecc71', '#f39c12', '#e74c3c']
data = [df[df['congestion'] == i]['avg_speed'].dropna() for i in range(3)]

bp = ax.boxplot(data, patch_artist=True, labels=[labels_map[i] for i in range(3)])

for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

ax.set_xlabel('Congestion Level', fontsize=12)
ax.set_ylabel('Average Speed (mph)', fontsize=12)
ax.set_title('Figure 2: Speed Distribution by Congestion Level (Boxplot)', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('new_charts/fig2_speed_boxplot.png', dpi=150, bbox_inches='tight')
plt.close()

print("Figure 2 saved: new_charts/fig2_speed_boxplot.png")