#!/usr/bin/env python3
"""
Figure 9: SHAP Value Explanation Diagram
Conceptual diagram showing how SHAP explains model predictions
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

fig, ax = plt.subplots(figsize=(12, 8))
ax.set_xlim(0, 12)
ax.set_ylim(0, 8)
ax.axis('off')

ax.text(6, 7.5, 'Figure 9: SHAP Explanation Framework', fontsize=14, fontweight='bold', ha='center')

# Input box
input_box = mpatches.FancyBboxPatch((0.5, 5.5), 3, 1.2, boxstyle="round,pad=0.1",
                                     facecolor='#3498db', edgecolor='black', alpha=0.8)
ax.add_patch(input_box)
ax.text(2, 6.1, 'INPUT\n(Speed, Sensors)', fontsize=10, ha='center', va='center', color='white')

# Model box  
model_box = mpatches.FancyBboxPatch((4.5, 5.5), 3, 1.2, boxstyle="round,pad=0.1",
                                    facecolor='#9b59b6', edgecolor='black', alpha=0.8)
ax.add_patch(model_box)
ax.text(6, 6.1, 'ML MODEL\n(XGBoost)', fontsize=10, ha='center', va='center', color='white')

# Output box
output_box = mpatches.FancyBboxPatch((8.5, 5.5), 3, 1.2, boxstyle="round,pad=0.1",
                                     facecolor='#2ecc71', edgecolor='black', alpha=0.8)
ax.add_patch(output_box)
ax.text(10, 6.1, 'OUTPUT\n(Congestion Label)', fontsize=10, ha='center', va='center', color='white')

# Arrows
ax.annotate('', xy=(4.5, 6.1), xytext=(3.5, 6.1), xycoords='data', textcoords='data',
            arrowprops=dict(arrowstyle='->', color='gray', lw=2))
ax.annotate('', xy=(8.5, 6.1), xytext=(7.5, 6.1), xycoords='data', textcoords='data',
            arrowprops=dict(arrowstyle='->', color='gray', lw=2))

# SHAP explanation box
shap_box = mpatches.FancyBboxPatch((4, 3), 4, 1.5, boxstyle="round,pad=0.1",
                                   facecolor='#e74c3c', edgecolor='black', alpha=0.8)
ax.add_patch(shap_box)
ax.text(6, 4.25, 'SHAP VALUES\n(Feature Contributions)', fontsize=11, ha='center', va='center', color='white')

# Arrow to SHAP
ax.annotate('', xy=(6, 3), xytext=(6, 5.5), xycoords='data', textcoords='data',
            arrowprops=dict(arrowstyle='->', color='gray', lw=1.5, ls='--'))

# Feature contributions
ax.text(1, 2, 'Feature Contributions:', fontsize=11, fontweight='bold')
ax.text(0.5, 1.5, 'avg_speed: +0.45', fontsize=10, color='#27ae60', fontweight='bold')
ax.text(0.5, 1.1, 'hour: +0.32', fontsize=10, color='#27ae60')
ax.text(0.5, 0.7, 'sensor_767541: -0.18', fontsize=10, color='#e74c3c')
ax.text(0.5, 0.3, 'weather: -0.05', fontsize=10, color='#95a5a6')

# Base value explanation
ax.text(7, 2, 'Base Value (Expected):', fontsize=10, fontweight='bold')
ax.text(7, 1.5, 'E[congestion] = 0.38', fontsize=10, style='italic')
ax.text(7, 1.1, 'Sum of SHAP values = +0.54', fontsize=10, style='italic')
ax.text(7, 0.7, 'Final prediction = 0.92', fontsize=10, fontweight='bold')

# Key formulas
ax.text(11, 2.5, 'Formula:', fontsize=10, fontweight='bold')
ax.text(10.5, 2, 'prediction =', fontsize=9)
ax.text(10.5, 1.5, 'base_value +', fontsize=9, fontfamily='monospace')
ax.text(10.8, 1.0, 'Σ SHAP_i', fontsize=9, fontfamily='monospace')

plt.tight_layout()
plt.savefig('new_charts/fig9_shap_framework.png', dpi=150, bbox_inches='tight')
plt.close()

print("Figure 9 saved: new_charts/fig9_shap_framework.png")