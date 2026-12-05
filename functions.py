# =============================================================================
# File: functions.py
# Author: Bianco Charly Guardia Marte
# Purpose: Define EEG signal processing functions for feature extraction.
# Inputs:
#   - signal: 1D NumPy array representing a segment of EEG data.
#   - fs (optional): Sampling frequency (default = 512 Hz) for frequency-domain features.
# Outputs:
#   - Functions that compute scalar features from signal segments, including:
#       - Energy
#       - Coastline
#       - RMS amplitude
#       - Rectified variance
#       - Power in standard frequency bands (delta, theta, alpha, beta, gamma)
# =============================================================================

import numpy as np
import math
from scipy.fft import fft

# Compute the mean across all EEG channels (for multichannel inputs)
def mean_channels(signal):
    return np.mean(signal, axis=1)

# Compute energy of the EEG segment
def compute_energy(signal):
    return np.sum(signal ** 2) / len(signal)

# Compute coastline feature (sum of absolute differences)
def compute_coastline(signal):
    coastline = sum(abs(signal[i] - signal[i-1]) for i in range(1, len(signal)))
    return coastline

# Compute Root Mean Square (RMS) amplitude
def compute_rms_amplitude(signal):
    n = len(signal)
    rms_amplitude = math.sqrt(sum(x**2 for x in signal) / n)
    return rms_amplitude

# Compute rectified variance
def compute_rectified_variance(signal):
    n = len(signal)
    rectified_data = [abs(x) for x in signal]
    mean_value = sum(rectified_data) / n
    variance = sum((x - mean_value) ** 2 for x in rectified_data) / n
    return variance

# Extract frequency-domain features using FFT and PSD
def extract_frequency_features(signal, fs=512):
    N = len(signal)
    freqs = np.fft.fftfreq(N, 1/fs)
    fft_values = fft(signal)
    psd = np.abs(fft_values) ** 2 / N

    # Define EEG frequency bands
    bands = {
        'delta': (0, 4),
        'theta': (4, 8),
        'alpha': (8, 13),
        'beta':  (13, 30),
        'gamma': (30, 40)
    }

    band_powers = {}
    for band, (low, high) in bands.items():
        idx = np.where((freqs >= low) & (freqs < high))
        band_powers[band] = np.sum(psd[idx])

    return band_powers
