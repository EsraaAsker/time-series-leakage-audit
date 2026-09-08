# Time-Series ML Leakage Audit

A practical audit toolkit for detecting optimistic evaluation in overlapping-window time-series machine learning.

## Why this project exists

Time-series pipelines can report inflated performance when overlapping windows from one trial cross train/test boundaries, when normalization uses the full dataset, or when a held-out fold is used to select the best epoch. This repository documents those failure modes using the Knee-PAD experiments as a concrete case study.

## Audit checklist

- Trial-level versus window-level splitting.
- Train-only normalization.
- Train-only class-weight estimation.
- Inner validation versus outer test model selection.
- Paired fold comparisons.
- Evidence status: verified, exploratory, inconclusive, or quarantined.

## Key finding

The historical sensor-reduction sweep was quarantined because `train_sensor_config.py` evaluated the held-out loader after every epoch and retained the state with the best held-out balanced accuracy. Those results must not be presented as final evidence.

## Repository contents

- `train_sensor_config.py`: the audited training path.
- `artifact_status.csv`: evidence-status registry.
- `STEP2_DATA_STRUCTURE_AUDIT.md`: sensor/data-structure audit.

## Engineering takeaway

A good ML engineer does not only optimize accuracy. They verify whether the evaluation protocol supports the claim, preserve provenance, and remove attractive but invalid results from the final report.

## Limitations

This is an audit and reproducibility portfolio project, not a clinical validation study.
