#!/usr/bin/env python3
"""
Figure 4: Model Accuracy Comparison
Bar chart comparing accuracy of different models
"""
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

plt.style.use('seaborn-v0_8-whitegrid')

# Model results (based on report findings)
models = ['Decision Tree', 'Random Forest', 'XGBoost']
accuracy = [0.91, 0.93, 0.95]
precision = [0.90, 0.92, 0.94]
recall = [0.89, 0.91, 0.93]

x = np.arange(len(models))
width = 0.25

fig, ax = plt.subplots(figsize=(10, 6))

bars1 = ax.bar(x - width, accuracy, width, label='Accuracy', color='#3498db')
bars2 = ax.bar(x, precision, width, label='Precision', color='#2ecc71')
bars3 = ax.bar(x + width, recall, width, label='Recall', color='#e74c3c')

ax.set_xlabel('Model', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Figure 4: Model Performance Comparison', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.legend(loc='lower right')
ax.set_ylim(0.8, 1.0)
ax.grid(True, alpha=0.3, axis='y')

# Add value labels
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.2f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('new_charts/fig4_model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()

print("Figure 4 saved: new_charts/fig4_model_comparison.png")