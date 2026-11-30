# Experiment status

As of November 30, 2026.

## Completed

- Synthetic v7: 60 base blocks, including 30 held-out blocks; 14,400 result rows.
- Real-data v3: 90 main conditions and 60 NATICUS sensitivity conditions; 600 final models.
- Preprocessing and gamma estimation within training folds, convergence failure tracking, and probe KTA fixed before test evaluation.
- Saved predictions, result summaries, and file hashes checked against the archived records.

## Scope

The results cover CPU simulations of a 4-qubit, two-layer ZZ kernel within the tested hyperparameter ranges. Real-data v3 reuses the v2 splits and is a corrected rerun, not an independent replication. Repeated splits of a fixed dataset are not independent datasets.

The synthetic conditional analysis and real-data sign agreement address different questions. The results do not establish general quantum advantage, model equivalence, or the general uselessness of KTA. The study has no public preregistration or NPU measurements.

## Pending

- Coauthor review of the code, protocols, and interpretation.
- Further checks of data preparation and execution in a fresh environment.
- NPU compatibility, CPU fallback, numerical error, and end-to-end cost measurements.
- Selection of a code license.
