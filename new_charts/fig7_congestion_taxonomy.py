#!/usr/bin/env python3
"""
Figure 7: Traffic Congestion Flow / Taxonomy Diagram
Visual flowchart showing congestion categories and causes
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

fig, ax = plt.subplots(figsize=(12, 8))
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis('off')

# Title
ax.text(5, 9.5, 'Figure 7: Traffic Congestion Taxonomy', fontsize=14, fontweight='bold', 
        ha='center', va='top')

# Main box
main_box = mpatches.FancyBboxPatch((3.5, 7.5), 3, 1, boxstyle="round,pad=0.1", 
                                    facecolor='#3498db', edgecolor='black', alpha=0.7)
ax.add_patch(main_box)
ax.text(5, 8, 'TRAFFIC\nCONGESTION', fontsize=11, ha='center', va='center', color='white', fontweight='bold')

# Arrows from main box
ax.annotate('', xy=(4, 7.5), xytext=(5, 7.5), xycoords='data', textcoords='data',
            arrowprops=dict(arrowstyle='->', color='black', lw=2))

# Two main categories
# Recurring
rec_box = mpatches.FancyBboxPatch((0.5, 4.5), 4, 1.5, boxstyle="round,pad=0.1",
                                    facecolor='#2ecc71', edgecolor='black', alpha=0.7)
ax.add_patch(rec_box)
ax.text(2.5, 5.25, 'RECURRING\n(Rush Hours, Peak Times)', fontsize=10, ha='center', va='center', color='white')

# Non-recurring
nonrec_box = mpatches.FancyBboxPatch((5.5, 4.5), 4, 1.5, boxstyle="round,pad=0.1",
                                    facecolor='#e74c3c', edgecolor='black', alpha=0.7)
ax.add_patch(nonrec_box)
ax.text(7.5, 5.25, 'NON-RECURRING\n(Incidents, Weather)', fontsize=10, ha='center', va='center', color='white')

# Sub-causes for recurring
ax.text(1, 4, '• Morning Peak\n• Evening Peak\n• Weekend Traffic', fontsize=9, va='top')

# Sub-causes for non-recurring
ax.text(6, 4, '• Road Incidents\n• Construction Zones\n• Adverse Weather', fontsize=9, va='top')

# LOS Levels
ax.text(2.5, 3.5, 'Level of Service (LOS)', fontsize=11, ha='center', fontweight='bold')

# LOS boxes
los_colors = ['#2ecc71', '#27ae60', '#f1c40f', '#e67e22', '#e74c3c', '#c0392b']
los_labels = ['A', 'B', 'C', 'D', 'E', 'F']
los_desc = ['Free', 'Reasonable', 'Stable', 'Unstable', 'Forced', 'Breakdown']

for i, (color, label, desc) in enumerate(zip(los_colors, los_labels, los_desc)):
    box = mpatches.FancyBboxPatch((1+i*1.3, 1.5), 1.1, 1, boxstyle="round,pad=0.05",
                                   facecolor=color, edgecolor='black', alpha=0.8)
    ax.add_patch(box)
    ax.text(1.55+i*1.3, 2, label, fontsize=10, ha='center', va='center', color='white', fontweight='bold')
    ax.text(1.55+i*1.3, 1.6, desc[:6], fontsize=7, ha='center', va='center')

# Economic Cost arrow
ax.annotate('', xy=(2.5, 1), xytext=(2.5, 0.5), xycoords='data', textcoords='data',
            arrowprops=dict(arrowstyle='->', color='gray', lw=1.5, ls='--'))
ax.text(2.5, 0.3, '$87B+ Annual Cost\n(INRIX 2018)', fontsize=9, ha='center', 
        style='italic', color='gray')

# Legend
ax.text(8, 9, 'Causes:', fontsize=10, fontweight='bold')
ax.text(8, 8.5, '• Population growth', fontsize=9)
ax.text(8, 8, '• Infrastructure limits', fontsize=9)
ax.text(8, 7.5, '• Unplanned events', fontsize=9)

plt.tight_layout()
plt.savefig('new_charts/fig7_congestion_taxonomy.png', dpi=150, bbox_inches='tight')
plt.close()

print("Figure 7 saved: new_charts/fig7_congestion_taxonomy.png")