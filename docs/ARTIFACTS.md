# Artifact Specification

Each training run is saved under:

```text
runs/<timestamp>_<run_name>/
  manifest.json
  config.yaml
  schema.json
  preprocessing.json
  splits.json
  split_config.json
  metrics.csv
  train.log
  checkpoints/
    best.pt
    last.pt
  outputs/
    test_predictions.csv
    inference_predictions.csv
  reports/
    model_report.json
```

## Manifest

`manifest.json` records:

- Data source display path and SHA-256 hash.
- Schema: time column, optional group column, feature columns, target columns, input window, and forecast horizon.
- Preprocessing and split configuration.
- Model and training configuration.
- Best epoch and selected checkpoint.
- Validation/test metrics and baseline comparison.
- Python and package versions.

`splits.json` records the concrete train/validation/test time windows used for the run.
`split_config.json` records the ratio/window settings that produced those windows.

The manifest is the source of truth for inference compatibility checks.
