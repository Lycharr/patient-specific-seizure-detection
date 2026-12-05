# =============================================================================
# File: alpha_threshold_analysis.py
# Author: Bianco Charly Guardia Marte
# Purpose: Analyze the influence of alpha (energy weight) and decision threshold 
#          on sensitivity and specificity of seizure detection, under the constraint 
#          alpha + beta = 1.
# Inputs:
#   - window_labels: True labels for each window (from infos_seizure.py)
#   - energy_values, coastline_values: Feature arrays (from features_calculation.py)
# Outputs:
#   - Plot of sensitivity and specificity vs alpha for various threshold values
# =============================================================================

import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import numpy as np
from sklearn.model_selection import train_test_split

from infos_seizure import window_labels
from features_calculation import energy_values, coastline_values

# Combine features into a single dataset
X_all = np.hstack((energy_values, coastline_values))
X_train, _, y_train, _ = train_test_split(X_all,
                         window_labels, test_size=0.3, random_state=42)

# Define range of alpha values (beta = 1 - alpha)
alphas = np.linspace(0, 1, 100)

# Define thresholds to test
thresholds = np.round(np.linspace(-0.3, -0.1, 12), 3)

# Plot: 4 rows x 3 columns
fig, axes = plt.subplots(4, 3, figsize=(14, 12))
axes = axes.flatten()

for idx, threshold in enumerate(thresholds):
    sensitivity_list = []
    specificity_list = []

    for alpha in alphas:
        beta = 1 - alpha
        # Weighted feature combination
        X_weighted = alpha * X_train[:, 0] + beta * X_train[:, 1]
        predictions = (X_weighted >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_train, predictions).ravel()
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

        sensitivity_list.append(sensitivity)
        specificity_list.append(specificity)

    ax = axes[idx]
    ax.plot(alphas, sensitivity_list, label='Sensitivity', color='blue')
    ax.plot(alphas, specificity_list, label='Specificity', color='green')
    ax.set_ylim(0, 1.05)
    ax.set_xticks([0, 0.5, 1.0])
    ax.grid(True)

    # Annotate threshold value
    ax.text(0.02, 0.95, f"Threshold = {threshold:.2f}",
            transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=dict(boxstyle="round", fc="w", ec="0.5"))

    if idx % 3 == 0:
        ax.set_ylabel("Score")
    if idx >= 9:
        ax.set_xlabel("Alpha (energy weight)")

# Add legend in the last subplot
axes[-1].legend(loc='lower right', frameon=True)

# Global title
fig.suptitle("Sensitivity and Specificity vs Alpha (with Beta = 1 - Alpha)", fontsize=16)
plt.show()
