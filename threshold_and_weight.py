# =============================================================================
# File: threshold_and_weight.py
# Author: Bianco Charly Guardia Marte
# Purpose: Generate sensitivity and specificity heat maps by varying alpha and beta
#          weights applied to energy and coastline features, for a fixed threshold.
# Inputs:
#   - window_labels: True seizure labels per window (from infos_seizure.py)
#   - energy_values, coastline_values: Feature arrays (from features_calculation.py)
#   - threshold: Fixed classification threshold (from variables.py)
# Outputs:
#   - Heatmaps of sensitivity and specificity as a function of alpha and beta weights
# =============================================================================

import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
import numpy as np

from infos_seizure import window_labels
from features_calculation import energy_values, coastline_values
from variables import threshold

# Feature combination
X_all = np.hstack((energy_values, coastline_values))
X_train, X_test, y_train, y_test = train_test_split(X_all, window_labels, 
                                                    test_size=0.3, random_state=42)

# Alpha and beta value ranges
alphas = np.linspace(0, 1, 100)
betas = np.linspace(0, 1, 100)

# Initialize result grids
sensitivity_grid = np.zeros((len(alphas), len(betas)))
specificity_grid = np.zeros((len(alphas), len(betas)))

# Grid evaluation
for i, alpha in enumerate(alphas):
    for j, beta in enumerate(betas):
        X_weighted = alpha * X_train[:, 0] + beta * X_train[:, 1]
        predictions = (X_weighted >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_train, predictions).ravel()
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

        sensitivity_grid[i, j] = sensitivity
        specificity_grid[i, j] = specificity

# Plot
fig, axes = plt.subplots(2, 1, figsize=(6, 6), sharex=True)

# Sensitivity heatmap
im1 = axes[0].imshow(sensitivity_grid, origin='lower', aspect='auto',
                     extent=(betas[0], betas[-1], alphas[0], alphas[-1]))
axes[0].set_title('Sensitivity')
axes[0].set_ylabel('Alpha (energy weight)')
plt.colorbar(im1, ax=axes[0], label='Sensitivity')

# Specificity heatmap
im2 = axes[1].imshow(specificity_grid, origin='lower', aspect='auto',
                     extent=(betas[0], betas[-1], alphas[0], alphas[-1]))
axes[1].set_title('Specificity')
axes[1].set_xlabel('Beta (coastline weight)')
axes[1].set_ylabel('Alpha (energy weight)')
plt.colorbar(im2, ax=axes[1], label='Specificity')

fig.suptitle(f'Sensitivity and Specificity Maps (Threshold = {threshold})', fontsize=14)
plt.show()
