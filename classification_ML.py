# =============================================================================
# File: classification_ML.py
# Author: Bianco Charly Guardia Marte
# Purpose: Train and evaluate an XGBoost classifier for seizure detection using
#          engineered features (time and frequency domain).
# Inputs:
#   - X_combined: Feature matrix from features_calculation.py
#   - window_labels: Binary labels per window (from infos_seizure.py)
# Outputs:
#   - Model evaluation metrics: sensitivity, specificity, accuracy, confusion matrix
# =============================================================================

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import xgboost as xgb

from sklearn.metrics import recall_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split, GridSearchCV

from features_calculation import X_combined
from infos_seizure import window_labels

# Labels and feature matrix
y = window_labels
X_train, X_test, y_train, y_test = train_test_split(X_combined, y, 
                                                    test_size=0.2, random_state=42)

# Optional: Grid Search for hyperparameter tuning
param_grid = {
    'n_estimators': [50, 75, 100, 150, 200],
    'max_depth': [2, 3, 4, 5, 6, 8],
    'learning_rate': [0.1, 0.05, 0.03],
    'subsample': [0.8, 0.9, 1.0],
    'colsample_bytree': [0.8, 0.9, 1.0],
    'scale_pos_weight': [1, (np.sum(y_train == 0) / np.sum(y_train == 1))]
}

# Uncomment to run grid search
# grid_search = GridSearchCV(
#     estimator=xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
#     param_grid=param_grid,
#     scoring='recall',  # maximize sensitivity to seizures
#     cv=3,
#     verbose=1,
#     n_jobs=-1
# )
# grid_search.fit(X_train, y_train)
# print("Best parameters:", grid_search.best_params_)

# Final XGBoost model with manually selected hyperparameters
xgb_model = xgb.XGBClassifier(
    use_label_encoder=False,
    eval_metric='logloss',
    n_estimators=50,
    max_depth=2,
    learning_rate=0.03,
    scale_pos_weight=5.06,
    subsample=1,
    colsample_bytree=0.75
)

xgb_model.fit(X_train, y_train)
y_pred = xgb_model.predict(X_test)

# Sensitivity (recall of seizure class)
sensitivity = recall_score(y_test, y_pred)
print(f"\nSensibilité (Recall seizures) : {sensitivity:.4f}")

# Classification metrics
print("\nClassification report :\n", classification_report(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
TN, FP, FN, TP = cm.ravel()
total = TN + FP + FN + TP

accuracy = (TP + TN) / total
specificity = TN / (TN + FP) if (TN + FP) > 0 else 0

# Summary
print(f"\n--- Detailed Evaluation ---")
print(f"Total predictions : {total}")
print(f"Accuracy : {accuracy:.3f}")
print(f"Sensitivity (Recall seizures) : {sensitivity:.3f}")
print(f"Specificity (Recall non-seizures) : {specificity:.3f}")

# Confusion matrix plot
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - XGBoost")
plt.show()
