# Time-Series ML Leakage Audit

![tests](https://github.com/EsraaAsker/time-series-leakage-audit/actions/workflows/tests.yml/badge.svg)

A practical audit toolkit for detecting optimistic evaluation in overlapping-window time-series
machine learning, written against a real wearable-sensor project where one headline sweep had to
be withdrawn.

## Why this project exists

Time-series pipelines report inflated performance in predictable ways:

- overlapping windows from one trial land on both sides of a train/test split;
- normalization statistics are computed over the whole dataset;
- class weights are estimated on data the model will be tested on;
- the held-out fold is used to pick the best epoch;
- model selection and reporting happen on the same split.

Each of these is cheap to introduce and hard to see in a results table. This repository
documents the checks, the artifacts that expose them, and the decision each one forces.

## Key finding

The historical sensor-reduction sweep was **quarantined**. `train_sensor_config.py` evaluated
the outer held-out loader after every epoch and kept the state with the best held-out balanced
accuracy, so the reported sensor-count and placement numbers are test-informed. They must not be
presented as final evidence, and `artifact_status.csv` records that decision next to the
artifact that proves it.

The defensible reference in the same project is a stored five-fold ensemble: 85.58% +/- 3.56%
accuracy, 86.06% +/- 3.02% balanced accuracy, 85.85% +/- 3.26% Macro-F1, with participant-grouped
outer folds and train-only normalization.

## Audit checklist

1. Trial-level versus window-level splitting.
2. Train-only normalization.
3. Train-only class-weight estimation.
4. Inner validation versus outer test model selection.
5. Paired fold comparisons instead of single-run comparisons.
6. An evidence state per claim: verified, exploratory, inconclusive, or quarantined.

## Repository contents

| Path | What it is |
| --- | --- |
| `train_sensor_config.py` | The audited training path, kept as the case study. |
| `artifact_status.csv` | Evidence-state registry, one row per claim area. |
| `STEP2_DATA_STRUCTURE_AUDIT.md` | The data-structure audit behind the counts and the windowing scheme. |

## Reproducing

```bash
pip install -r requirements.txt          # includes PyTorch for the training path
export SQUAT_ROOT=/path/to/squat_experiments   # Windows: set SQUAT_ROOT=...
python train_sensor_config.py
```

`SQUAT_ROOT` must hold `deep_data/` and `results/`. If it does not exist the script stops with a
message naming the variable rather than failing inside a torch loader. Re-running the script
reproduces the leaky selection behaviour on purpose: that is the evidence for the quarantine.

## Tests

```bash
python -m pytest -q
```

Five tests parse every script, check that the training path reads `SQUAT_ROOT` and hardcodes no
home directory, verify the status table uses only the documented vocabulary, and fail if the
sensor-reduction sweep ever stops being the single quarantined area. CI runs them on every push;
it installs pandas and pytest only, because the tests read the audit tables rather than
retraining anything.

## Engineering takeaway

A good ML engineer does not only optimize accuracy. They verify whether the evaluation protocol
supports the claim, preserve provenance, and remove attractive but invalid results from the
final report, including their own.

## Related repositories

- [evidence-aware-ml-evaluation](https://github.com/EsraaAsker/evidence-aware-ml-evaluation) is
  the evidence package this audit feeds into.
- [squat-error-diagnostics](https://github.com/EsraaAsker/squat-error-diagnostics) uses the
  leakage-safe predictions for its failure analysis.

## Limitations

This is an audit and reproducibility portfolio project, not a clinical validation study.
