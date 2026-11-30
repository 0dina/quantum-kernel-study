# Quantum Kernel Research draft

Experiments comparing 4-qubit ZZ quantum kernels with RBF kernels and testing whether kernel–target alignment (KTA) explains their performance differences. The study uses synthetic data and three security datasets: Phishing, NATICUSdroid, and BODMAS.

## Start here

- [Study status and limitations](STATUS.md)
- [Real-data result summary](results/real_v3/summary.json)
- [Synthetic result summary](results/synthetic_v7/run_summary.json)
- [Raw data preparation](data/README.md)
- [Real-data protocol](experiments/real_v3/workflow/protocol.txt)
- [Synthetic protocol](experiments/synthetic_v7/protocol_main.json)

## Repository layout

| Directory | Contents |
| --- | --- |
| [scripts/](scripts/) | Portable launchers and verification commands |
| [experiments/real_v3/workflow/](experiments/real_v3/workflow/) | Portable real-data workflow |
| [experiments/real_v3/frozen_original/](experiments/real_v3/frozen_original/) | Frozen execution records and original code |
| [experiments/synthetic_v7/](experiments/synthetic_v7/) | Synthetic experiment definition and code |
| [results/](results/) | Recorded CPU results, summaries and evidence archives |
| [data/](data/) | Data instructions, metadata and frozen indices |
| [provenance/](provenance/) | Packaging records and integrity hashes |

Raw feature matrices are obtained separately. Generated reruns are excluded from Git.

## Verify the saved results

The standard-library check verifies packaged hashes and recounts the saved result records:

```sh
python scripts/verify_results.py
```

With NumPy installed, also recount predictions from the evidence archive:

```sh
python scripts/verify_results.py --predictions
```

These commands inspect recorded evidence; they do not retrain the models.

## Run the real-data experiments

Requires Python 3.12. Create a dedicated virtual environment and activate it.

```sh
python -m venv .venv-real
```

On Windows PowerShell:

```powershell
.\.venv-real\Scripts\Activate.ps1
```

On macOS/Linux:

```sh
source .venv-real/bin/activate
```

Follow the [data instructions](data/README.md) to place the datasets in `data/real/`, then run:

```sh
python -m pip install -r requirements.txt
python scripts/check_portable.py
python scripts/run_real.py init
python scripts/run_real.py pilot
python scripts/run_real.py run
python scripts/run_real.py summarize
```

Results are written to `outputs/real_v3_rerun/`. To use another directory, pass `--run-dir <path>` to every stage. Use `--data-root <path>` for a different data location and `--workers <count>` for execution parallelism.

Initialization requires a new run directory. To resume an initialized run, use `pilot` or `run` rather than repeating `init`.

## Run the synthetic experiments

Use a separate Python 3.12 virtual environment: the real and synthetic dependency files pin different pandas versions.

```sh
python -m pip install -r requirements-synthetic.txt
python scripts/run_synthetic.py smoke
python scripts/run_synthetic.py main
```

The smoke and main runs write under `experiments/synthetic_v7/smoke_main_runs/` and `experiments/synthetic_v7/main_runs/`, respectively. Full experiment execution can be expensive; inspect the protocols before starting it.

## Interpretation

The saved results are CPU simulations within the tested conditions. Real-data v3 is a corrected rerun using earlier splits, not an independent replication. The study does not establish general quantum advantage and does not include NPU measurements. See [STATUS.md](STATUS.md) for the complete scope and outstanding review items.
