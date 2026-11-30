# Quantum Kernel Study

Experiments comparing 4-qubit ZZ quantum kernels with RBF kernels and testing whether kernel–target alignment (KTA) explains their performance differences. The study uses synthetic data and three security datasets: Phishing, NATICUSdroid, and BODMAS. CPU results are in [results/](results/).

## Running the experiments

Requires Python 3.12. Follow the [data instructions](data/README.md) to place the datasets in `data/real/`.

```sh
python -m pip install -r requirements.txt
python scripts/run_real.py init
python scripts/run_real.py run
python scripts/run_real.py summarize
```

Results are written to `outputs/real_v3_rerun/`. To use another directory, pass `--run-dir <path>` to each command.

Run the synthetic experiments in a separate virtual environment:

```sh
python -m pip install -r requirements-synthetic.txt
python scripts/run_synthetic.py main
```
