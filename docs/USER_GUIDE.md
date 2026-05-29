# User Guide

## Basic Workflow

1. On a fresh clone, run `.\bootstrap.ps1`, then start the app with `.\run.ps1`.
2. Open **Data Lab** and enter the path to a CSV, XLSX, or Parquet file.
3. Review the column profile and preview.
4. Open **Schema Designer** and choose the time column, feature columns, target columns, input window, and forecast horizon.
5. Open **Preprocess Studio** and choose missing-value and scaling policies.
6. Open **Split & Backtest** and confirm holdout or rolling settings.
7. Open **Model Forge** and choose the LSTM model and training parameters.
8. Open **Training Monitor** and start training.
9. Review metrics in **Evaluation Room**.
10. Use **Inference Console** to load a manifest and predict on new data.

## Safety Rules

- The scaler is fitted only on the training split.
- Validation and test windows do not cross split boundaries.
- The app does not execute code from data files.
- Models are loaded from platform manifests and state dictionaries.
- `data/`, `runs/`, `models/`, logs, caches, and local environment files are ignored by Git.

## Practical Notes

- For the first version, use numeric feature and target columns.
- Use sorted time-series data or provide a usable time column so the app can sort it.
- If LSTM metrics are worse than baselines, the Evaluation Room will show that plainly.
