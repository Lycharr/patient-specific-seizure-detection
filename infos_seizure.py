# =============================================================================
# File: infos_seizure.py
# Author: Bianco Charly Guardia Marte
# Purpose: Generate per-window binary labels (0 or 1) for EEG data based 
#          on seizure annotations.
# Inputs:
#   - full_dataset: EEG signal array (from all_seizures.py)
#   - seizure_info: Array of seizure start/end indices (from all_seizures.py)
#   - window_samples, step_samples: Windowing parameters (from variables.py)
# Outputs:
#   - window_labels: Numpy array of the labels of the windows
# =============================================================================

import numpy as np
from variables import window_samples, step_samples
from all_seizures import full_dataset, seizure_info

# Sampling frequency
fs = 512  # Hz

# Create an array of zeros the same length as the EEG data
total_samples = full_dataset.shape[0]
labels_full = np.zeros(total_samples)

# Mark seizure intervals with 1
for i in range(seizure_info.shape[0]):
    start_idx = int(seizure_info[i][0])
    end_idx = int(seizure_info[i][1])
    labels_full[start_idx:end_idx] = 1

# Convert sample indices to seconds (for debug or verification if needed)
    start_sec = start_idx / fs
    end_sec = end_idx / fs

# Generate majority-vote label per sliding window
window_labels = []
for start in range(0, total_samples - window_samples + 1, step_samples):
    end = start + window_samples
    window = labels_full[start:end]
    majority = 1 if np.mean(window) >= 0.5 else 0
    window_labels.append(majority)

window_labels = np.array(window_labels)
