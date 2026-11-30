Real-data validation v3

This directory contains the archived study code, protocol, and summaries.
Run the experiments through scripts/run_real.py from the repository root.
The archived study.py expects the legacy source layout under QK_LEGACY_ROOT;
the workflow/ version uses the repository layout and configurable data paths.

Python: 3.12. Package versions are recorded in freeze_manifest.json.

The experiment contains 150 conditions: 90 main conditions and 60 sensitivity
conditions. The timing pilot consists of split 0, n=800 for each of the five
data definitions and is included in the full results without duplication.

Files:
protocol.txt: evaluation and aggregation rules fixed before testing
freeze_manifest.json: execution-time code, data, split hashes, and package versions
checks.json: pre-execution implementation checks
prepared_stats.json: data definitions, class counts, and excluded NATICUS ties
source_provenance.json: source identifiers and execution-time source hashes
summary.json / results.csv / results_note.txt: saved results and recounts
comparison_review.txt: comparison with v2 and interpretation
implementation_notes.txt: implementation details and checks

Per-condition predictions, candidate diagnostics, and split arrays are in
results/real_v3/evidence.zip. Raw feature matrices are not distributed.

Text files are English publication copies with machine-specific paths removed.
The original freeze manifest and prediction records retain their execution-time
hashes. Public file hashes are recorded separately in provenance/.
