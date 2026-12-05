# =============================================================================
# File: variables.py
# Author: Bianco Charly Guardia Marte
# Purpose: Define global parameters used for EEG analysis.
# Inputs: None (this file only contains global variables).
# Outputs: Importable variables for use in other project modules.
# =============================================================================

# Patient identification parameters
folder_path = "ID1"       # Patient folder (string)
ID = 1                    # Patient number (int)

# EEG channel selection
channel_index = 0         # Index of the EEG channel used (int)

# Signal windowing parameters (in seconds)
window_size_s = 1         # Window size in seconds (float)
step_size_s = 0.5         # Step size in seconds (float)

# Threshold used for classification or detection
threshold = 0          # Threshold value (float)

# Sampling and derived parameters
fs = 512                                  # Sampling frequency in Hz (int)
window_samples = int(window_size_s * fs)  # Number of samples per window (int)
step_samples = int(step_size_s * fs)      # Step size in samples (int)
