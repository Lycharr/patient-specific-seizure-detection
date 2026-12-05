# =============================================================================
# File: features_calculation.py
# Author: Bianco Charly Guardia Marte
# Purpose: Compute multiple EEG features on sliding windows over a selected channel.
# Inputs:
#   - full_dataset: EEG data matrix (from all_seizures.py)
#   - Parameters: window_samples, step_samples, channel_index, fs (from variables.py)
# Outputs:
#   - Normalized features including energy, coastline, RMS, rectified variance,
#     frequency band powers, and power ratios.
#   - Combined feature matrix (X_combined), ready for use in classification tasks.
# =============================================================================
import numpy as np
from sklearn.preprocessing import StandardScaler

from variables import channel_index, window_samples, step_samples, fs
from all_seizures import full_dataset
from functions import (
    compute_energy,
    compute_coastline,
    compute_rms_amplitude,
    compute_rectified_variance,
    extract_frequency_features,
)

# Time axis (for optional visualization or alignment)
time = np.arange(full_dataset.shape[0]) / fs
channel_data = full_dataset[:, channel_index]

# Initialize feature containers
energy_values = []
coastline_values = []
rms_values = []
rectified_variance_values = []
frequency_bands = []
time_axis = []

# Sliding window feature extraction
for start in range(0, len(channel_data) - window_samples + 1, step_samples):
    end = start + window_samples
    segment = channel_data[start:end]
    
    energy_values.append(compute_energy(segment))
    coastline_values.append(compute_coastline(segment))
    rms_values.append(compute_rms_amplitude(segment))
    rectified_variance_values.append(compute_rectified_variance(segment))
    frequency_bands.append(extract_frequency_features(segment))
    time_axis.append(start / fs)

time_axis = np.array(time_axis)

# Ensure each array is 2D (n_samples, 1)
def ensure_2d(arr):
    arr = np.array(arr)
    return arr.reshape(-1, 1) if arr.ndim == 1 else arr

# Standardize temporal features
energy_values = ensure_2d(energy_values)
coastline_values = ensure_2d(coastline_values)
rms_values = ensure_2d(rms_values)
rectified_variance_values = ensure_2d(rectified_variance_values)

scaler = StandardScaler()
energy_values = scaler.fit_transform(energy_values)
coastline_values = scaler.fit_transform(coastline_values)
rms_values = scaler.fit_transform(rms_values)
rectified_variance_values = scaler.fit_transform(rectified_variance_values)

# Combine the energy and coastline features
X_weighted = 0.15 * energy_values + 0.3 * coastline_values

# Extract power values from band dicts
delta_powers = [band["delta"] for band in frequency_bands]
theta_powers = [band["theta"] for band in frequency_bands]
alpha_powers = [band["alpha"] for band in frequency_bands]
beta_powers = [band["beta"] for band in frequency_bands]
gamma_powers = [band["gamma"] for band in frequency_bands]

# Compute band power ratios
alpha_beta_ratio = np.array(alpha_powers) / np.array(beta_powers)
theta_alpha_ratio = np.array(theta_powers) / np.array(alpha_powers)
gamma_alpha_ratio = np.array(gamma_powers) / np.array(alpha_powers)
delta_alpha_ratio = np.array(delta_powers) / np.array(alpha_powers)

# Prepare all frequency-domain features
delta_powers = ensure_2d(delta_powers)
theta_powers = ensure_2d(theta_powers)
alpha_powers = ensure_2d(alpha_powers)
beta_powers = ensure_2d(beta_powers)
gamma_powers = ensure_2d(gamma_powers)
alpha_beta_ratio = ensure_2d(alpha_beta_ratio)
theta_alpha_ratio = ensure_2d(theta_alpha_ratio)
gamma_alpha_ratio = ensure_2d(gamma_alpha_ratio)
delta_alpha_ratio = ensure_2d(delta_alpha_ratio)

# Concatenate all features
freq_features = np.column_stack([
    delta_powers, alpha_powers, theta_powers,
    alpha_beta_ratio, theta_alpha_ratio, gamma_alpha_ratio, delta_alpha_ratio
])
time_features = np.column_stack([
    energy_values, coastline_values, rms_values, rectified_variance_values
])
X_combined = np.hstack([time_features, freq_features, X_weighted])
X_combined = scaler.fit_transform(X_combined)

# Final printout for debugging
print(freq_features.shape)
print(time_features.shape)
print(X_combined.shape)
print("checkpoint - features calculated")
