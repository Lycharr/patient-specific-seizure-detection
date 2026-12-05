# =============================================================================
# File: read_datas.py
# Author: Bianco Charly Guardia Marte
# Purpose: Plot EEG signal and extracted features for each seizure segment of a patient.
# Inputs:
#   - full_dataset, seizure_info: EEG data and seizure metadata (from all_seizures.py)
#   - Features: time-domain and frequency features (from features_calculation.py)
#   - Parameters: channel_index, fs, window size/step, threshold (from variables.py)
# Outputs:
#   - Plot displaying EEG signal and selected features for each seizure,
#     with seizure zones highlighted.
# =============================================================================

import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

from all_seizures import full_dataset, seizure_info
from variables import (
    window_size_s, step_size_s, channel_index,
    ID, fs, threshold
)
from features_calculation import (
    energy_values, coastline_values, rms_values,
    rectified_variance_values, time_axis, X_weighted,
    delta_powers, theta_powers, alpha_powers,
    beta_powers, gamma_powers, alpha_beta_ratio,
    theta_alpha_ratio, gamma_alpha_ratio, delta_alpha_ratio
)

current_index = 0
n_seizures = len(seizure_info)

# Create one subplot per seizure
fig, axes = plt.subplots(
    n_seizures, 1,
    figsize=(14, 4 * n_seizures),
    sharex=False
)
if n_seizures == 1:
    axes = [axes]

# Normalize the EEG signal
scaler = StandardScaler()
full_dataset = scaler.fit_transform(full_dataset)

# Normalize the frequency features
delta_powers = scaler.fit_transform(delta_powers)
theta_powers = scaler.fit_transform(theta_powers)
alpha_powers = scaler.fit_transform(alpha_powers)
beta_powers = scaler.fit_transform(beta_powers)
gamma_powers = scaler.fit_transform(gamma_powers)
alpha_beta_ratio = scaler.fit_transform(alpha_beta_ratio)
theta_alpha_ratio = scaler.fit_transform(theta_alpha_ratio)
gamma_alpha_ratio = scaler.fit_transform(gamma_alpha_ratio)
delta_alpha_ratio = scaler.fit_transform(delta_alpha_ratio)

# Iterate through each seizure segment
for i in range(n_seizures):
    T = seizure_info[i][2]
    start_index_in_full = current_index
    end_index_in_full = current_index + T

    # Extract EEG signal and time
    signal = full_dataset[
        start_index_in_full:end_index_in_full,
        channel_index
    ]
    time = np.arange(0, T) / fs
    axes[i].plot(
        time, signal,
        label="EEG", color='black', linewidth=0.7
    )

    # Mask the features corresponding to this seizure
    global_start_time = current_index / fs
    global_end_time = (current_index + T) / fs
    feature_mask = (
        (time_axis >= global_start_time) &
        (time_axis <= global_end_time)
    )
    time_feat = time_axis[feature_mask] - current_index / fs

    # Optional Time-domain features
    axes[i].plot(
        time_feat, energy_values[feature_mask],
        label='Energy', color='blue', linewidth=0.7
    )
    axes[i].plot(
        time_feat, coastline_values[feature_mask],
        label='Coastline', color='green', linewidth=0.7
    )
    axes[i].plot(
        time_feat, rms_values[feature_mask],
        label='RMS', color='purple', linewidth=0.7
    )
    axes[i].plot(
        time_feat, rectified_variance_values[feature_mask],
        label='Rectified Var', color='orange', linewidth=0.7
    )

    # Optional weighted feature
    axes[i].plot(
        time_feat, X_weighted[feature_mask],
        label='Weighted Sum', color='cyan', linewidth=1.2
    )

    # Optional threshold line
    axes[i].hlines(
        threshold,
        xmin=time_feat[0], xmax=time_feat[-1],
        colors='red', linestyles='dashed', linewidth=1,
        label='Threshold'
    )

    # Highlight the ictal phase
    seizure_start = (seizure_info[i][0] - current_index) / fs
    seizure_end = (seizure_info[i][1] - current_index) / fs
    axes[i].axvspan(
        seizure_start, seizure_end,
        color='gray', alpha=0.3,
        label=f'Seizure {i+1}'
    )

    axes[i].set_ylabel("Normalized Value")
    axes[i].grid()

    # Show full legend only on the first plot
    if i == 0:
        axes[i].legend(loc='upper right', fontsize=8, ncol=3)
    else:
        axes[i].legend([f'Seizure {i+1}'], loc='upper right')

    current_index += T

# Global settings
axes[-1].set_xlabel("Time (s)")
fig.suptitle(
    f'EEG and features for Patient {ID}, Channel {channel_index + 1} '
    f'({window_size_s}s windows, {step_size_s}s steps)',
    fontsize=16
)
plt.tight_layout()
plt.show()
