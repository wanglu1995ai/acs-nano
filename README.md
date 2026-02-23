# acs-nano — PKM Model (Urinary Signal Prediction)

This repository provides the Python implementation of the pharmacokinetic model (PKM) used in the manuscript **“Enzymatic Cascade-Powered Urinary Diagnostics for Visual Cancer Monitoring”** authored by **Wanglu et al.** The code is designed to simulate and predict the urinary signal dynamics of the enzymatic cascade-powered nanosensor system.

After each run, the urinary signal curves can be visualized, and simulation results can be saved for downstream analysis. Most curves reported in the manuscript are reproducible by adjusting the corresponding model parameters, initial conditions, and sampling settings in the provided scripts and notebooks.

If any discrepancies are observed during reproduction, please notify the authors or open an issue in this repository.

## Contents
- `test.py`: main PKM simulation script (urinary signal generation and visualization)
- `test12.ipynb`: notebook for analysis and plotting
- `requirements.txt`: Python dependencies

## Quick Start (Windows)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python test.py