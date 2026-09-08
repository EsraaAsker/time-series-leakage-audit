# Step 2 — Data-structure audit before symmetry features

## Result

**Condition satisfied:** the public KneE-PAD representation contains an explicit bilateral sensor layout, and the metadata identifies the injured limb per participant. Symmetry features are therefore technically feasible.

## Evidence

| Component | Evidence | Interpretation |
|---|---|---|
| Manifest | `emg_shape = (4833, 8, 5037)` and `imu_shape = (4833, 48, 593)` | 8 EMG channels and 48 IMU channels per segment are present. |
| EMG side layout | `metadata.txt`, Table 3: sensors 1–4 are right rectus femoris, hamstrings, tibialis anterior, gastrocnemius; sensors 5–8 are the corresponding left-leg muscles. | EMG is explicitly split into right/left groups. |
| Injured/healthy mapping | `KneE_PAD_Download_Read_and_Segment.py`, lines 175–194, maps participant IDs to injured side and chooses the injured vs healthy EMG channel offsets. | Injured/healthy assignment is available from participant metadata and subject ID. |
| IMU bilateral pairing | `EDA_squats.py`, lines 80–110, compares IMU channels `i` and `i+24` for `i ∈ {2, 8, 14, 20}`; the review documents four sensors per leg and six channels per sensor. | The 48 IMU channels are arranged as two 24-channel leg blocks with corresponding channels paired by offset 24. |
| Window loader | `train_squat_v2.py`, lines 11–20, loads the 8/48 channels without random channel permutation or mixing. | The channel structure is preserved by the loader. |

## Important blocker before Step 1 / Step 3

The available `knee_pad_squat_v2_package.zip` contains `train_squat_v2.py`, whose architecture includes:

- SE block on EMG;
- dilated temporal convolutions;
- bidirectional cross-attention between EMG and IMU.

Those are explicitly disallowed by the current instruction because they belong to the rejected v2 architecture. The exact original **baseline B** implementation (simple original architecture, three-class head, class-weighted CrossEntropyLoss) is not present in the available package or file list. The previously reported 83.07% is available only as a result/reference, not as a reproducible baseline-B source implementation.

Therefore, no ensemble or symmetry experiment was launched: reconstructing a different architecture would invalidate the requested direct comparison. The exact baseline-B training/model code or checkpoint must be supplied/recovered first. Once available, the correct order is:

1. train 5 seeds per outer fold and average three-class softmax probabilities per window;
2. choose collapse method only on inner-CV data;
3. evaluate untouched outer trials;
4. add leakage-safe symmetry features with train-only normalization;
5. record ensemble, symmetry, and ensemble+symmetry as separate rows.

## Reproducibility sources

- `deep_data/manifest.json`
- `metadata.txt`
- `official_review/KneE_PAD_Download_Read_and_Segment.py`
- `official_review/EDA_squats.py`
- `train_squat_v2.py`
- `official_review/KNEE_PAD_CODE_REVIEW.md`
