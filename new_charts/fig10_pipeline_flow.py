#!/usr/bin/env python3
"""
Figure 10: Complete Research Pipeline Diagram
End-to-end visualization of the traffic congestion prediction system
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

fig, ax = plt.subplots(figsize=(14, 10))
ax.set_xlim(0, 14)
ax.set_ylim(0, 10)
ax.axis('off')

ax.text(7, 9.5, 'Figure 10: Complete Traffic Congestion Prediction Pipeline', fontsize=14, fontweight='bold', ha='center')

# Stage 1: Data Collection
stage1 = mpatches.FancyBboxPatch((0.5, 7.5), 3, 1.5, boxstyle="round,pad=0.1",
                                 facecolor='#3498db', edgecolor='black', alpha=0.8)
ax.add_patch(stage1)
ax.text(2, 8.25, 'DATA\nCOLLECTION', fontsize=11, ha='center', va='center', color='white', fontweight='bold')
ax.text(2, 7.8, '• Traffic sensors', fontsize=9)
ax.text(2, 7.5, '• Speed readings', fontsize=9)

# Stage 2: Preprocessing
stage2 = mpatches.FancyBboxPatch((4, 7.5), 3, 1.5, boxstyle="round,pad=0.1",
                                 facecolor='#f39c12', edgecolor='black', alpha=0.8)
ax.add_patch(stage2)
ax.text(5.5, 8.25, 'PREPROCESSING', fontsize=11, ha='center', va='center', color='white', fontweight='bold')
ax.text(5.5, 7.8, '• Missing value removal', fontsize=9)
ax.text(5.5, 7.5, '• Feature engineering', fontsize=9)

# Arrow
ax.annotate('', xy=(4, 8.25), xytext=(3.5, 8.25), xycoords='data', textcoords='data',
            arrowprops=dict(arrowstyle='->', color='gray', lw=2))

# Stage 3: Model Training  
stage3 = mpatches.FancyBboxPatch((7.5, 7.5), 3, 1.5, boxstyle="round,pad=0.1",
                                 facecolor='#9b59b6', edgecolor='black', alpha=0.8)
ax.add_patch(stage3)
ax.text(9, 8.25, 'MODEL\nTRAINING', fontsize=11, ha='center', va='center', color='white', fontweight='bold')
ax.text(9, 7.8, '• XGBoost training', fontsize=9)
ax.text(9, 7.5, '• Hyperparameter tuning', fontsize=9)

# Arrow
ax.annotate('', xy=(7.5, 8.25), xytext=(7, 8.25), xycoords='data', textcoords='data',
            arrowprops=dict(arrowstyle='->', color='gray', lw=2))

# Stage 4: Explainability
stage4 = mpatches.FancyBboxPatch((11, 7.5), 2.5, 1.5, boxstyle="round,pad=0.1",
                                  facecolor='#e74c3c', edgecolor='black', alpha=0.8)
ax.add_patch(stage4)
ax.text(12.25, 8.25, 'SHAP\nEXPLAIN', fontsize=11, ha='center', va='center', color='white', fontweight='bold')
ax.text(12.25, 7.8, '• Feature importance', fontsize=9)

# Arrow
ax.annotate('', xy=(11, 8.25), xytext=(10.5, 8.25), xycoords='data', textcoords='data',
            arrowprops=dict(arrowstyle='->', color='gray', lw=2))

# Down arrow
ax.annotate('', xy=(7, 7.5), xytext=(7, 6.5), xycoords='data', textcoords='data',
            arrowprops=dict(arrowstyle='->', color='gray', lw=2))

# Output Stage 1: Prediction
pred1 = mpatches.FancyBboxPatch((5, 5.5), 4, 1.2, boxstyle="round,pad=0.1",
                                facecolor='#2ecc71', edgecolor='black', alpha=0.8)
ax.add_patch(pred1)
ax.text(7, 6.1, 'PREDICTION', fontsize=11, ha='center', va='center', color='white', fontweight='bold')
ax.text(7, 5.7, 'Congestion Level: 0/1/2', fontsize=9)

# Output Stage 2: Dashboard
dash = mpatches.FancyBboxPatch((5, 3.5), 4, 1.2, boxstyle="round,pad=0.1",
                               facecolor='#1abc9c', edgecolor='black', alpha=0.8)
ax.add_patch(dash)
ax.text(7, 4.1, 'DASHBOARD', fontsize=11, ha='center', va='center', color='white', fontweight='bold')
ax.text(7, 3.7, 'Interactive UI', fontsize=9)

# Arrow between outputs
ax.annotate('', xy=(7, 4.5), xytext=(7, 5.5), xycoords='data', textcoords='data',
            arrowprops=dict(arrowstyle='->', color='gray', lw=2))

# Technology stack boxes
ax.text(0.5, 2.5, 'TECHNOLOGY STACK:', fontsize=11, fontweight='bold')

tech_colors = ['#3498db', '#2ecc71', '#9b59b6', '#e74c3c']
techs = ['Python', 'Pandas', 'XGBoost', 'SHAP']
for i, (color, tech) in enumerate(zip(tech_colors, techs)):
    tech_box = mpatches.FancyBboxPatch((0.5+i*2.5, 1.5), 2, 0.8, boxstyle="round,pad=0.05",
                                     facecolor=color, edgecolor='black', alpha=0.7)
    ax.add_patch(tech_box)
    ax.text(1.5+i*2.5, 1.9, tech, fontsize=9, ha='center', va='center', color='white', fontweight='bold')

# Key outcomes
ax.text(8, 2.5, 'KEY OUTCOMES:', fontsize=11, fontweight='bold')
outcomes = ['• Accuracy: 95%', '• Interpretable predictions', '• Real-time classification']
for i, outcome in enumerate(outcomes):
    ax.text(8, 2.1-i*0.35, outcome, fontsize=10)

# Arrow down from dashboard
ax.annotate('', xy=(7, 3.5), xytext=(7, 2.9), xycoords='data', textcoords='data',
            arrowprops=dict(arrowstyle='->', color='#1abc9c', lw=2))

plt.tight_layout()
plt.savefig('new_charts/fig10_pipeline_flow.png', dpi=150, bbox_inches='tight')
plt.close()

print("Figure 10 saved: new_charts/fig10_pipeline_flow.png")