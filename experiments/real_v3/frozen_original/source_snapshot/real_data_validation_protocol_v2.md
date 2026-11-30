# Real-data validation protocol v2

Frozen on November 26, 2026. Based on the v1 execution protocol, its corrected
results report, and methodological review.

## Scope

This protocol applies to real-data validation only. It does not change the
synthetic v2–v7 conclusions.

## Data, duplicates, and class counts

- Datasets: Phishing (UCI 327), NATICUSdroid (UCI 722), and BODMAS. Original
  SHA256 hashes are recorded in SOURCES.json.
- Main analysis: hash float32 features, retain one row for identical same-label
  records, and remove entire conflicting-label groups, as in v1. Removal counts
  are fixed in stats_real.json.
- For each split size, use the dataset's positive-class proportion p to set
  n_pos=round(n*p) and n_neg=n-n_pos exactly. Nested n=250/500/800 training sets
  use prefixes of the same positive and negative row lists. Report actual counts.
- In v1, full-feature Phishing RBF selected the smallest gamma in 12/30 cases,
  and BODMAS PCA-4 RBF did so in 2/30. The earlier claim that the Phishing grid
  was sufficient is withdrawn. Boundary selection motivates examining a wider
  range but does not prove that the optimum lies outside the grid.

## Splits

- Ten repeated stratified splits, seed=20261127+0..9. Primary n=800; secondary
  n=250/500. Training (<=800), probe (200), and test (600) are disjoint within a
  split. Rows necessarily recur across repetitions, particularly for Phishing
  with 5,721 rows. The splits are not independent samples.
- Sensitivity definitions are run and reported separately: (a) retain conflicting
  groups with feature-hash groups disjoint across outer and inner folds;
  (b) majority-label data, excluding tied groups and reporting the exclusions.
  Do not assign tied groups to the positive class arbitrarily.

## Fold-wise preprocessing

- Fit StandardScaler -> PCA(4) -> MinMax on each inner training fold only and
  transform the validation fold. Refit the same transformations on the full outer
  training set for the final model.
- Primary quantum and RBF kernels share PCA->MinMax inputs. Quantum angles are
  theta=pi*s*x, with 12 candidate scales s.
- Additional baselines: z-scored PCA-4 RBF and full-feature RBF.
- Gamma=c/d², where d² is the median squared distance computed only from fold
  training data, and c is in {0.25,0.5,1,2,4}. Recompute d² and gamma on outer
  training data for the final model. Apply the same rule to full-feature RBF.

## Models and convergence

- C in {0.001,0.01,0.1,1,10,100,1000}; SVC uses precomputed kernels for the quantum
  model and its internal RBF implementation for RBF models; class_weight=balanced,
  tol=1e-3, max_iter=1e6, shrinking off then on as a fallback.
- Record and exclude only the nonconvergent candidate.

## KTA and predicted direction

- Use each final selected preprocessing/kernel to compute
  delta_A=A_adj(quantum)-A_adj(primary_RBF) on the probe set.
- Positive delta_A predicts quantum, negative delta_A predicts RBF, and exact
  zero is a prediction without direction. Record this before test evaluation.

## Reporting and denominators

- |gap|<0.001 BA (0.1 percentage points) has no target direction for every rule.
- Valid comparisons require both final quantum and RBF scores. Record a final
  fit failure separately as an unavailable comparison and exclude it from the
  valid denominator.
- For each dataset and n, report agreement counts over the valid denominator,
  gaps without direction, unavailable comparisons, always-RBF/always-quantum
  agreement, gap mean/standard deviation/minimum/maximum, and every split value.
- 7/10 and 2/3 are exploratory markers. Withhold 7/10 when fewer than 10 valid
  cases remain. Any intervals describe variation across splits of fixed data.
  An iid-binomial reference such as P(X>=7|p=.5)=0.172 is not this experiment's
  null probability.
- The primary analysis retains the full valid denominator. Analyses excluding
  |gap|<0.001 compare all rules on exactly the same cases and report the excluded
  counts, exclusion rates, and coverage.
- Keep the exact KTA-sign rule primary. Only exact zero has no predicted direction.
  |delta_KTA|<1e-4 is a secondary sensitivity threshold.
- Disclose the five c candidates and gamma=c/median-distance-squared. Differences
  from v1 are not effects of preprocessing alone.

## Execution

1. Time one n=800 split and update the runtime estimate.
2. Run and summarize the three main datasets.
3. Run sensitivities (a) and (b), reporting separate tables.
4. Record protocol/code hashes, seeds, and output locations in the manifest.

Use the timing pilot only to assess feasibility and duration; do not change
decision rules based on its predictive performance.
