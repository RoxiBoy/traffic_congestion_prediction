#!/usr/bin/env python3
"""
Figure 3: Feature Correlation Heatmap
Top 15 features correlation matrix
"""
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

plt.style.use('seaborn-v0_8-whitegrid')

df = pd.read_csv('data/final_dataset.csv')

# Select numeric columns (sensor IDs) + target
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
numeric_cols = [c for c in numeric_cols if c not in ['congestion', 'congestion_label']]

# Calculate correlation with target
correlations = df[numeric_cols + ['congestion']].corr()['congestion'].abs().sort_values(ascending=False)

# Get top 15 features + congestion
top_features = correlations.head(15).index.tolist() + ['congestion']

# Create correlation matrix
corr_matrix = df[top_features].corr()

fig, ax = plt.subplots(figsize=(12, 10))

# Create heatmap
im = ax.imshow(corr_matrix.values, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')

# Set ticks
ax.set_xticks(range(len(top_features)))
ax.set_yticks(range(len(top_features)))
ax.set_xticklabels(top_features, rotation=45, ha='right', fontsize=8)
ax.set_yticklabels(top_features, fontsize=8)

# Add colorbar
cbar = plt.colorbar(im, ax=ax)
cbar.set_label('Correlation Coefficient', fontsize=10)

ax.set_title('Figure 3: Feature Correlation Heatmap (Top 15 Features)', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('new_charts/fig3_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()

print("Figure 3 saved: new_charts/fig3_correlation_heatmap.png")