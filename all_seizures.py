# =============================================================================
# File: all_seizures.py
# Author: Bianco Charly Guardia Marte
# Purpose: Load and concatenate EEG seizure data from multiple .mat files.
# Inputs:
#   - folder_path: Path to the folder containing EEG .mat files (from variables.py)
# Outputs:
#   - full_dataset: Concatenated EEG data from all files
#   - seizure_info: Array containing [start_index, end_index, total_length] 
#                   for each seizure, used to mark seizure locations in the dataset.
# =============================================================================

import scipy.io
import numpy as np
import os
from variables import folder_path

# Names of .mat files for 13 seizures
file_names = [f"Sz{i}.mat" for i in range(1, 14)]

all_data = []        
seizure_info = []    # Info: [start_index, end_index, total_length]
current_index = 0    # Tracks position in the concatenated dataset

for file_name in file_names:
    file_path = os.path.join(folder_path, file_name)
    data = scipy.io.loadmat(file_path)
    seizure_data = data['EEG']

    T = seizure_data.shape[0]

    # Compute seizure start and end in the full dataset
    start_index_in_full = current_index + 92160
    end_index_in_full = current_index + (T - 92160)

    all_data.append(seizure_data)
    seizure_info.append([start_index_in_full, end_index_in_full, T])

    current_index += T

# Combine all seizure data into one array
full_dataset = np.vstack(all_data)
seizure_info = np.array(seizure_info)

