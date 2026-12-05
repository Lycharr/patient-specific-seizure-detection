# Patient-Specific Epileptic Seizure Detection from iEEG

**Bachelor project · EPFL · June 2025**  
**Author:** Bianco Charly Guardia Marte  
**Laboratory:** Biomedical and Neuromorphic Microelectronic Systems Research Group (BNMS)  
**Supervisor:** Prof. Alexandre Schmid

## Overview

This project investigates patient-specific detection of epileptic seizures from intracranial electroencephalography (iEEG). The objective is to identify informative signal features and explore interpretable, computationally lightweight detection methods as potential building blocks for embedded closed-loop neurostimulation systems.

The study uses 13 seizure recordings from one patient in the SWEC-ETHZ iEEG database. It compares conventional machine learning with a simple weighted combination of signal energy and coastline (waveform length), followed by thresholding.

## Bachelor Report

Read the full Bachelor project report -> (GUARDIA_MARTE_Bianco_Charly_Projet_de__Bachelor.pdf)

## Methodology

```mermaid
flowchart TD
    A[Multichannel iEEG recordings] --> B[Load and concatenate recordings]
    B --> C[Select channel and sliding windows]
    B --> D[Generate binary window labels]
    C --> E[Time and frequency feature extraction]
    E --> F[Feature standardization]
    F --> G[Weighted energy and coastline threshold]
    F --> H[XGBoost classifier]
    D --> I[Performance evaluation]
    G --> I
    H --> I
```

- **Signal processing:** 512 Hz sampling; 1-second windows with a 0.5-second step (50% overlap); one selected channel.
- **Time-domain features:** mean squared amplitude (energy), coastline, RMS amplitude and rectified variance.
- **Frequency-domain features:** FFT-based band powers and inter-band power ratios. The supplied implementation uses gamma at 30–40 Hz, while the report lists 30–50 Hz.
- **Labels:** a window is ictal if at least half of its samples are within an annotated seizure interval.
- **Classification:** XGBoost and weighted-feature thresholding; a linear SVM was also studied in the report but its implementation is not included here.
- **Evaluation:** window-level accuracy, sensitivity, specificity and confusion matrices, plus exploratory parameter sweeps.

## Selected results

The following values are taken from the original Bachelor report (Tables 5–7), not from a new execution of the code.

| Approach | Sensitivity | Specificity | Accuracy |
| --- | ---: | ---: | ---: |
| Linear SVM (report only) | 8.2% | 99.0% | 83.1% |
| XGBoost | 64.4% | 79.1% | 76.6% |
| Weighted threshold (alpha = 0.50, beta = 0.50, threshold = -0.21) | ~80% | ~55% | — |
| Weighted threshold (alpha = 0.75, beta = 0.25, threshold = -0.17) | ~70% | ~70% | — |

The SVM and XGBoost results use random window-level test splits of 30% and 20%, respectively. The threshold sweep values are approximate graphical readings from exploratory training-set analyses, not independent test results. They are not directly comparable as a controlled benchmark.

Coastline showed pronounced peaks around seizure onset in the studied patient. Several other features showed substantial redundancy, motivating a simpler two-feature decision rule:

`score = alpha * standardized_energy + beta * standardized_coastline`

A window is classified as ictal when the score is greater than or equal to the threshold. The report explores the constraint `alpha + beta = 1` to avoid the degenerate all-zero weight configuration.

## Repository structure

| File | Purpose |
| --- | --- |
| `variables.py` | Dataset path, channel, sampling frequency, window and threshold settings |
| `all_seizures.py` | Load and concatenate 13 MATLAB recordings |
| `infos_seizure.py` | Generate binary labels for sliding windows |
| `functions.py` | Time- and frequency-domain feature functions |
| `features_calculation.py` | Feature extraction, standardization and feature matrix |
| `classification_ML.py` | XGBoost training and evaluation |
| `classification_threshold.py` | Fixed-threshold classification and metrics |
| `read_datas.py` | EEG and feature visualization |
| `threshold_and_weight.py` | Sensitivity/specificity heatmaps over two independent weights |
| `alpha_threshold_analysis.py` | Threshold and weight analysis with alpha + beta = 1 |
| `requirements.txt` | Python dependencies |
| `.gitignore` | Excludes patient recordings, local environments and common data outputs |

## Installation

From the repository root (macOS/Linux):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The original package versions were not supplied, so dependencies are unpinned. Exact numerical reproducibility across versions is not guaranteed.

## Dataset (not distributed)

The recordings are from the [SWEC-ETHZ iEEG Database and Algorithms](http://ieeg-swez.ethz.ch/), as cited in the report. Obtain access independently and comply with the dataset's usage and redistribution terms.

The original loader expects the following local structure, relative to the repository root:

```text
patient-specific-seizure-detection/
├── ID1/              # local only; ignored by Git
│   ├── Sz1.mat
│   ├── Sz2.mat
│   ├── ...
│   └── Sz13.mat
├── variables.py
└── ...
```

Each MATLAB file must contain an `EEG` array of shape `(samples, channels)`. The loader assumes 512 Hz sampling and a seizure interval starting 180 seconds after the recording begins and ending 180 seconds before it ends. The file count and annotation convention are specific to this dataset configuration.

No raw patient recordings or trained models are distributed. Do not commit patient data, derived patient-level files or figures without appropriate authorization.

## Usage

Edit `variables.py` to select the local data folder, channel, window duration, step and threshold. Run any of the following commands from the repository root; dependencies between the scripts automatically trigger loading, feature extraction and labeling where needed.

```bash
# Visualize recordings and extracted features
python read_datas.py

# Evaluate the fixed-threshold classifier
python classification_threshold.py

# Train and evaluate XGBoost
python classification_ML.py

# Explore feature weights and thresholds
python threshold_and_weight.py
python alpha_threshold_analysis.py
```

The fixed-threshold code currently uses energy weight 0.15 and coastline weight 0.30 in `features_calculation.py`, and threshold 0 in `variables.py`. To explore the report's other operating points, adjust both the weights and threshold; the defaults are not the reported constrained configurations.

## Limitations and future work

This is an archived academic proof of concept, not a clinically validated detector or a deployed real-time system.

- Only one patient was studied; generalization to other patients or unseen seizures has not been established.
- Randomly splitting overlapping windows can leak shared samples across training and test sets. Standardization is also fitted before splitting in the original implementation. Reported metrics may therefore be optimistic. Future evaluation should split by entire recordings before windowing and fit preprocessing on training data only.
- Class imbalance, seizure-end detection, and the absence of temporal decision logic limit the current approach.
- Future work could explore additional discriminative features, event-level metrics, detection latency and computational cost on embedded hardware.

## Bachelor report

Original French title: *Algorithme de détection de crises d’épilepsie basé sur des caractéristiques spécifiques à un patient*.

Bianco Charly Guardia Marte, Bachelor project, EPFL, BNMS Research Group, supervised by Prof. Alexandre Schmid, 5 June 2025.

The report is not included in this code-only release pending confirmation of publication and dataset permissions. It contains patient-derived EEG plots. A link can be added here after approval.

## Acknowledgments

Prof. Alexandre Schmid and the BNMS Research Group at EPFL, and the providers of the SWEC-ETHZ iEEG database.

No software license has been selected for this archive. Confirm ownership and publication permissions before choosing a license or redistributing the material.
