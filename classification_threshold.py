# =============================================================================
# File: classification_threshold.py
# Author: Bianco Charly Guardia Marte
# Purpose: Evaluate seizure detection performance using a fixed threshold
#          on the weighted combination of EEG features.
# Inputs:
#   - X_weighted: Weighted sum of selected features (from features_calculation.py)
#   - window_labels: True labels per window (from infos_seizure.py)
#   - threshold: Decision threshold (from variables.py)
# Outputs:
#   - Classification report, sensitivity, specificity, accuracy
#   - Confusion matrix plot
# =============================================================================

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from features_calculation import X_weighted
from infos_seizure import window_labels
from variables import window_size_s, step_size_s, threshold

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X_weighted, window_labels, test_size=0.3, random_state=42
)

# Predict based on thresholding the weighted feature
y_pred = (X_test >= threshold).astype(int)

# Print classification report
print("Classification report:\n", classification_report(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
TN, FP, FN, TP = cm.ravel()
total = TN + FP + FN + TP

# Metrics
accuracy = (TP + TN) / total
sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0
specificity = TN / (TN + FP) if (TN + FP) > 0 else 0

# Summary
print(f"\n--- Detailed Evaluation ---")
print(f"Total predictions : {total}")
print(f"Accuracy : {accuracy:.3f}")
print(f"Sensitivity (Recall seizures) : {sensitivity:.3f}")
print(f"Specificity (Recall non-seizures) : {specificity:.3f}")

# Confusion matrix heatmap
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(
    f"Confusion Matrix - Threshold on Weighted Feature\n"
    f"Window: {window_size_s}s, Step: {step_size_s}s"
)
plt.show()
