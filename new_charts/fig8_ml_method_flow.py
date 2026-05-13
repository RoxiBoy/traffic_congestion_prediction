#!/usr/bin/env python3
"""
Figure 8: ML Methods Decision Flow
Flowchart showing ML method selection for traffic prediction
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

fig, ax = plt.subplots(figsize=(12, 10))
ax.set_xlim(0, 12)
ax.set_ylim(0, 10)
ax.axis('off')

ax.text(6, 9.5, 'Figure 8: ML Method Selection for Traffic Prediction', fontsize=14, fontweight='bold', ha='center')

# Start box
start = mpatches.FancyBboxPatch((4.5, 8), 3, 0.8, boxstyle="round,pad=0.1",
                                facecolor='#3498db', edgecolor='black', alpha=0.8)
ax.add_patch(start)
ax.text(6, 8.4, 'START: Traffic Data', fontsize=11, ha='center', va='center', color='white', fontweight='bold')

# Arrow down
ax.annotate('', xy=(6, 7.5), xytext=(6, 8), xycoords='data', textcoords='data',
            arrowprops=dict(arrowstyle='->', color='black', lw=2))

# First decision
dec1 = mpatches.FancyBboxPatch((3.5, 5.5), 5, 1, boxstyle="round,pad=0.1",
                                 facecolor='#f39c12', edgecolor='black', alpha=0.8)
ax.add_patch(dec1)
ax.text(6, 6, 'Linear Relationship?', fontsize=11, ha='center', va='center', color='white', fontweight='bold')

# Yes branch
ax.text(4, 5.2, 'YES', fontsize=9, color='green', fontweight='bold')
ax.annotate('', xy=(4, 5.5), xytext=(4, 5.2), xycoords='data', textcoords='data',
            arrowprops=dict(arrowstyle='->', color='green', lw=2))

# Linear regression box
lin_box = mpatches.FancyBboxPatch((1.5, 3.5), 2.5, 1, boxstyle="round,pad=0.1",
                                    facecolor='#2ecc71', edgecolor='black', alpha=0.7)
ax.add_patch(lin_box)
ax.text(2.75, 4, 'Linear\nRegression', fontsize=10, ha='center', va='center', color='white')

# No branch
ax.text(8, 5.2, 'NO', fontsize=9, color='red', fontweight='bold')
ax.annotate('', xy=(8, 5.5), xytext=(8, 5.2), xycoords='data', textcoords='data',
            arrowprops=dict(arrowstyle='->', color='red', lw=2))

# Second decision
dec2 = mpatches.FancyBboxPatch((7, 4), 4, 1, boxstyle="round,pad=0.1",
                                 facecolor='#f39c12', edgecolor='black', alpha=0.8)
ax.add_patch(dec2)
ax.text(9, 4.5, 'Interpretability?', fontsize=11, ha='center', va='center', color='white', fontweight='bold')

# Tree-based box
tree_box = mpatches.FancyBboxPatch((7.5, 2), 3.5, 1.2, boxstyle="round,pad=0.1",
                                  facecolor='#9b59b6', edgecolor='black', alpha=0.7)
ax.add_patch(tree_box)
ax.text(9.25, 2.6, 'XGBoost/Random\nForest (SHAP)', fontsize=10, ha='center', va='center', color='white')

# Deep learning
deep_box = mpatches.FancyBboxPatch((2, 1), 3, 1, boxstyle="round,pad=0.1",
                                   facecolor='#e74c3c', edgecolor='black', alpha=0.7)
ax.add_patch(deep_box)
ax.text(3.5, 1.5, 'LSTM/RNN\n(Sequential)', fontsize=10, ha='center', va='center', color='white')

# Arrows to outputs
ax.annotate('', xy=(3.5, 2), xytext=(4, 3.5), xycoords='data', textcoords='data',
            arrowprops=dict(arrowstyle='->', color='gray', lw=1.5))
ax.annotate('', xy=(9.25, 2), xytext=(8, 4), xycoords='data', textcoords='data',
            arrowprops=dict(arrowstyle='->', color='gray', lw=1.5))

# Key legend
ax.text(0.5, 0.5, 'Key:', fontsize=10, fontweight='bold')
ax.text(0.5, 0.2, '■ Green: Baseline methods\n■ Purple: Tree-based (SHAP compatible)\n■ Red: Deep learning', fontsize=8)

plt.tight_layout()
plt.savefig('new_charts/fig8_ml_method_flow.png', dpi=150, bbox_inches='tight')
plt.close()

print("Figure 8 saved: new_charts/fig8_ml_method_flow.png")