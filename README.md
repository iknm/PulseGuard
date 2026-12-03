# PulseGuard
Physiology-Aware Detection of Adversarial ECGs in Smartwatch Atrial Fibrillation Screening



Adversarial attacks on smartwatch ECG atrial fibrillation (AF) detection, and a heartbeat-timing
consistency check (PulseGuard) as a defense.

## Folder layout

| Folder / file | Contents |
|---|---|
| `00_setup_and_data.ipynb` | Downloads CinC 2017, preprocesses to 30 s at 300 Hz, saves `data/cinc2017_30s.npz` |
| `data/` | Dataset (created by notebook 00, not committed to git) |
| `models/` | Trained model checkpoints |
| `results/` | Figures and tables for the slides and writeup |
| `apple_watch/` | Personal Apple Watch ECG CSVs (never committed) |

## Data

PhysioNet/Computing in Cardiology Challenge 2017, https://physionet.org/content/challenge-2017/1.0.0/
(labels: `REFERENCE-v3.csv`).
