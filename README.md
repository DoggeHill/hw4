# Cyclodetectors Analysis

This workspace contains a dataset from Brno cyclodetectors and a Python analysis script to train a model, estimate feature importance, and visualize cycling patterns.

## Files

- `cyclodetectors.csv`: provided hourly cyclist counts dataset
- `analysis.py`: analysis pipeline for feature engineering, modeling, and explainability
- `requirements.txt`: Python dependencies for the analysis

## Instructions

1. Install dependencies:

```bash
cd /root/school/frontent/hw4
python3 -m pip install -r requirements.txt
```

2. Run the analysis:

```bash
python3 analysis.py
```

3. The script saves plots in the `figures/` directory.

## What it does

- parses datetime and computes total cyclist counts
- adds time-based features, holiday indicators, and daylight flags
- trains a random forest regressor to predict cyclist volume
- computes permutation feature importance
- generates visualizations for hourly, weekday, and holiday patterns
