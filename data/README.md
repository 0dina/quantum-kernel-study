# Raw data preparation

The repository contains metadata and frozen deduplication indices, not raw feature matrices. Obtain the feature datasets from the original sources recorded in [metadata/SOURCES.json](metadata/SOURCES.json):

- [UCI Phishing Websites, ID 327](https://archive.ics.uci.edu/dataset/327/phishing+websites)
- [UCI NATICUSdroid, ID 722](https://archive.ics.uci.edu/dataset/722/naticusdroid+android+permissions+dataset)
- [BODMAS feature dataset](https://whyisyoung.github.io/BODMAS/)

Extract the published files into this layout under a directory passed as `--data-root`:

```text
real/
  phishing/Training Dataset.arff
  naticus/data.csv
  bodmas/bodmas.npz
```

Only BODMAS feature vectors and labels are used; executable malware samples are unnecessary. Input hashes from the recorded run are in `experiments/real_v3/frozen_original/source_provenance.json`. The workflow verifies the feature hashes and labels at the frozen keep indices. If the source publishes a changed dataset, use a new experiment definition rather than silently applying the old indices.

The main population collapses identical float32 feature vectors and removes conflicting-label groups. NATICUS sensitivity populations retain original rows with group-aware splits, or use one majority label per feature group with tied groups excluded. See the frozen protocol for the complete definitions.
