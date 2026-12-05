# Seed catalog of failure modes

A starting point for Phase C, not a complete list. Each entry gives the failure, what it looks like, and how to test it on a project. Whether an entry is a violation depends on the declared setup (`domains.md`).

## Data and splitting

| Failure | Looks like | Test |
|---|---|---|
| Duplicate or near-duplicate rows across splits | test score far above validation | `rigor scan --id … --exclude <label>`. For near-duplicates, normalize the text or images first, then scan |
| Same unit on both sides (user, patient, subject, query) | unseen-unit claim with a random split | `rigor scan --group <unit>`, then judge against the claim |
| Random split on time-ordered data | features or labels from the future | check the split code; compare the max train time with the min test time |
| Small test set, single split | large variation across seeds or splits | count the test units; repeat over splits or bootstrap by unit |
| Silent row loss (failed joins, dropna) | fewer rows than the source; the dropped rows are not random | `rigor profile` before and after each step; compare row counts |
| Label noise or conflicting duplicates | identical features with different labels | `rigor profile --label`: "identical features but different labels" |

## Features and selection

| Failure | Looks like | Test |
|---|---|---|
| Post-outcome or proxy feature (status, outcome date, an ID that encodes the label) | one feature dominates; near-perfect score | `rigor profile --label` proxy candidates, then ask whether each is known at prediction time; `rigor probe` the column |
| Preprocessing fit on all data (scaler, imputer, TF-IDF vocabulary, PCA, target encoding) | small, consistent optimism | read the code: is `fit` or `fit_transform` called before the split or outside the CV fold? Re-run with it inside the fold |
| Feature selection on the full data | strong result from many candidate features | read the code; re-run with selection inside each fold |
| Hand-picked features chosen after looking at test results | features justified by test performance | ask for and record when and how they were chosen; treat as exploratory |
| Declared input not actually used, or undeclared input used ("title only" code that reads the abstract) | method text and code disagree | `rigor probe` each forbidden column; `contract.json` lists every column |
| Unused or under-used information (a feature dropped by a bug, text truncated, wrong encoding) | worse than expected, silently | `rigor profile` (constant or mostly-missing columns); inspect the features after the transform |

## Training and tuning

| Failure | Looks like | Test |
|---|---|---|
| Tuning or early stopping on the test set | the test set is used inside the training loop | read the code for test data in `fit`, `eval_set` or the model-selection loop |
| Threshold chosen on evaluation data | the operating point is optimal on test | check where the threshold is computed |
| Unequal tuning budget across methods | the baseline is untuned | record each method's budget |
| Nondeterminism reported as improvement | the gain is smaller than the variation across seeds | repeat over seeds; `rigor probe` reports baseline variation |

## Evaluation and metrics

| Failure | Looks like | Test |
|---|---|---|
| Metric name without a definition (k, aggregation, empty queries, gain) | numbers that can't be compared | declare it in `required_outputs`; `rigor check` recomputes Recall@k and nDCG@k |
| Sampled-candidate ranking metrics reported as full-corpus metrics | inflated, and the order of methods can flip | check `candidate_policy` (see Krichene & Rendle, KDD 2020, on sampled metrics) |
| Wrong number copied into the paper (wrong key, wrong k, wrong run) | the reported value isn't the declared metric | `rigor claim` + `rigor check` |
| Accuracy on imbalanced data | high accuracy, useless model | report the majority-class baseline and a class-aware metric |
| Evaluating on training or tuning data | the score matches the training score | trace which file the evaluation reads |

## Domain notes

- **Recommender systems:**
  - interactions or item text from the test period leaking into user profiles;
  - popularity computed over all data;
  - weak or untuned baselines (see Ferrari Dacrema et al., RecSys 2019).
- **Information retrieval:**
  - test qrels used for tuning;
  - test queries, or near-duplicates of them, in training;
  - judged-only evaluation reported as full-corpus evaluation.
- **Biometrics:**
  - identities shared between training and an unseen-identity evaluation;
  - same-session images across splits;
  - thresholds tuned on evaluation data.

  Gallery and probe sets *should* share identities.
- **Forecasting:**
  - centered rolling windows;
  - features available only after the target time;
  - random K-fold.
- **NLP and LLM evaluation:**
  - benchmark contamination in pretraining data;
  - prompt or few-shot examples drawn from the test set.
- **Clinical and tabular science:**
  - leakage taxonomy and model-info sheets: Kapoor & Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science", *Patterns*, 2023;
  - Kaufman et al., "Leakage in data mining", *ACM TKDD*, 2012.

The cited works are well-known references. Open them before quoting specifics.
