# `rigor/contract.json` reference (schema 0.1)

The contract says what the experiment is **allowed** to do. `rigor check` reports a missing field as "insufficient evidence" and an inconsistent field as a violation. It never fills a gap with a guess.

## Complete example (title-only paper ranking)

```json
{
  "schema_version": "0.1",
  "experiment_id": "title-only-ranker",
  "question": "How well can paper titles alone rank the relevant papers for a query?",
  "task": "ranking",
  "analysis_intent": "exploratory",
  "prior_exposure": {"final_outcomes_seen": "no"},
  "inputs": [
    {"id": "papers",  "path": "data/papers.csv",  "format": "csv", "row_id": "paper_id"},
    {"id": "queries", "path": "data/queries.csv", "format": "csv", "row_id": "query_id"},
    {"id": "qrels",   "path": "data/qrels.csv",   "format": "csv"}
  ],
  "information_policy": {
    "model_inputs": ["papers.title", "queries.text"],
    "forbidden_model_inputs": ["papers.abstract"],
    "join_keys": ["papers.paper_id", "queries.query_id"],
    "evaluation_inputs": ["qrels"]
  },
  "pipeline": {
    "scope": "full_procedure",
    "workdir": "isolated",
    "argv": ["{python}", "pipeline.py", "--papers", "{input:papers}", "--queries", "{input:queries}",
             "--qrels", "{input:qrels}", "--out", "{out}"],
    "code": ["pipeline.py"],
    "env": {"PYTHONHASHSEED": "0"},
    "timeout_s": 300,
    "outputs": [
      {"id": "ranking", "path": "ranking.csv",  "format": "ranking_csv"},
      {"id": "metrics", "path": "metrics.json", "format": "json"}
    ]
  },
  "required_outputs": [
    {"id": "primary_recall", "metric": "recall_at_k", "k": 10,
     "aggregation": "macro_by_query", "empty_relevance_policy": "exclude_and_count",
     "candidate_policy": "full_declared_corpus", "split": "final",
     "ranking_output": "ranking",
     "relevance": {"input": "qrels", "query_col": "query_id", "item_col": "paper_id"}}
  ]
}
```

## Fields

| Field | Values | Meaning |
|---|---|---|
| `task` | `ranking`, `classification`, `regression`, `other` | The kind of output. |
| `analysis_intent` | `descriptive`, `exploratory`, `confirmatory` | Confirmatory is only allowed when `final_outcomes_seen` is `no`. |
| `prior_exposure.final_outcomes_seen` | `no`, `yes`, `unknown` | Had anyone seen results on the final evaluation data before this contract was written? When auditing finished work, that is usually `yes`. |
| `inputs[].row_id` | column name | Needed for any input the model reads; optional for label files. |
| `information_policy.model_inputs` | `input.column` | Columns the method says it uses. |
| `…forbidden_model_inputs` | `input.column` | Columns that must not influence outputs. Probe each one. |
| `…join_keys` | `input.column` | IDs used only for joining. |
| `…evaluation_inputs` | input ids | Label files (qrels, targets). They can't also be model inputs. Probe one of their columns. |
| `pipeline.scope` | `full_procedure`, `inference_only` | Whether `argv` re-fits the model (so a probe covers training), or only scores with an existing model (so training-time use is not covered). |
| `pipeline.workdir` | `isolated`, `project` | `isolated` (recommended) runs each execution in a fresh folder that holds only the files in `pipeline.code`, so caches and stale files in the project can't influence probes. List every file or folder the program imports in `code`. `project` runs in the project folder. |
| `pipeline.argv` | list of strings | Run without a shell. Placeholders: `{input:ID}` (the probe swaps in modified copies), `{dep:PATH}` (a declared dependency), `{out}` (a fresh folder per run; write every output and cache there), `{python}` (the interpreter rigor runs under). |
| `pipeline.code` | paths | Hashed, so a code change makes runs and claims stale. |
| `pipeline.dependencies` | paths, optional | Files or folders the run reads but that aren't code: model checkpoints, embeddings, lexicons. Hashed into every run (a change makes it stale) but not copied; pass them with `{dep:PATH}` in `argv`, which becomes the absolute path. |
| `pipeline.outputs[].path` | relative path | Must stay inside the run's `{out}` folder: absolute paths and `..` are rejected, so a run can't claim files that it didn't write. |
| `pipeline.outputs[].format` | `ranking_csv` (query_id,item_id,rank), `predictions_csv` (id,prediction), `pair_scores_csv` (pair_id,sample_a,sample_b,score), `json` | Probes compare `ranking_csv`, `predictions_csv` and `pair_scores_csv`; claims read `json`. |
| `required_outputs[].split` | `development`, `final`, `single_labeled_set` | **Required.** Which data the number comes from. |
| `…candidate_policy` | `full_declared_corpus`, `sampled_candidates` | A *declaration* of which items the ranker could choose from. `check` records it but doesn't verify it: no candidate inventory is checked. |
| `…query_population` | `{"input": ID, "column": COL}`, optional | The exact query set the metric averages over, read from an input rather than inferred from the outputs. Without it, the population is every query in the label file (including judged queries with no relevant item) plus every ranked query. |
| `information_policy.label_columns` | `input.column`, optional | Extra label columns, in any input (e.g. a second copy of the labels). Each one must be probed, whether or not its input is listed in `evaluation_inputs`. If no label column of an evaluation input is known, label use is reported as inconclusive. |
| `required_outputs[].metric` | `recall_at_k`, `ndcg_at_k`; `accuracy`, `precision`, `recall`, `f1`; `mae`, `rmse`; `fmr_at_threshold`, `fnmr_at_threshold` | Metrics that `check` recomputes from the run's own outputs and the label file. Any other name can still be bound to a run, but its definition is reported as unchecked. |
| `…predictions_output` (classification, regression) | a `predictions_csv` output id | The predictions the metric is computed from. Probes are checked against this output. |
| `…target` | `{"input": ID, "id_col": COL, "target_col": COL}` | The true values. Predictions join to it by id, never by row position. Every id in it is in the evaluation population; a prediction id that isn't in it makes recomputation fail. `target_col` is a label column: probe it, and it can't be a model input. |
| `…missing_prediction_policy` | `error`, `count_as_wrong` | What a target id with no prediction does. `mae` and `rmse` allow only `error`. A missing prediction matches no class. |
| `…average` (precision, recall, f1) | `binary`, `macro`, `micro` | `binary` scores `positive_class` only; `macro` is the unweighted mean over `classes`; `micro` pools the counts over `classes`. |
| `…classes` (precision, recall, f1) | list of labels | The class vocabulary. A target or prediction outside it makes recomputation fail. |
| `…positive_class` | one of `classes` | Required with `average: binary`. |
| `…zero_division` | `0`, `1` | The value used when a ratio is 0/0 (e.g. no predictions of a class). |
| `…recorded_decimals` | integer 0-12, optional | Only if the pipeline rounds the metric it writes: the recomputed value may then differ by half a unit in that decimal. Without it, the recorded value must equal the recomputed one up to floating-point noise. Applies to every recomputed metric. |
| `…gain` (nDCG only) | `linear`, `exponential` | gain = g, or 2^g − 1. The two differ whenever grades go above 1. The ideal DCG uses every judged relevant item of the query, cut at k. |
| `…relevance.grade_col` | column name, optional | Graded labels. Rows with grade ≤ 0 count as judged non-relevant (as in TREC qrels). Without it, every listed pair is relevant with grade 1. When declared, it is a label column: probe it too. |
| `…aggregation` | `macro_by_query`, `micro` (Recall only) | Averaged per query, or pooled over all relevant items. |
| `…empty_relevance_policy` | `exclude_and_count`, `count_as_zero` | How queries with no relevant items are handled. |
| `unresolved` | list of strings | Open questions. Each one keeps the outcome at "insufficient evidence"; delete it once resolved. |

## Biometric verification (`fmr_at_threshold`, `fnmr_at_threshold`)

The pipeline writes a `pair_scores_csv` with one row per comparison: `pair_id,sample_a,sample_b,score`. An empty score means the comparison failed (for example, no template could be made). A ground-truth input lists every pair that should be compared, with its genuine/impostor relation; that file defines the population.

With higher scores meaning a match and acceptance at score ≥ 0.65, genuine scores `[0.8, 0.6]` and impostor scores `[0.7, 0.2]` give FMR = FNMR = 0.5.

```json
{"id": "fmr_at_op", "metric": "fmr_at_threshold", "split": "final", "scores_output": "scores",
 "pairs": {"input": "pairs", "pair_col": "pair_id", "sample_a_col": "a", "sample_b_col": "b",
           "relation_col": "relation", "genuine": "genuine", "impostor": "impostor"},
 "score_direction": "higher_is_match", "threshold": 0.65,
 "threshold_source": "development_data", "missing_score_policy": "count_as_rejected"}
```

| Field | Values | Meaning |
|---|---|---|
| `scores_output` | a `pair_scores_csv` output id | The scores the rates are computed from. Probes are checked against this output. |
| `pairs` | input, `pair_col`, `sample_a_col`, `sample_b_col`, `relation_col`, `genuine`, `impostor` | The ground truth. A scored pair that isn't in it, or that names different samples, makes recomputation fail. `relation_col` is a label column: probe it. |
| `score_direction` | `higher_is_match`, `lower_is_match` | Similarity (accept score ≥ threshold) or distance (accept score ≤ threshold). |
| `threshold` | number | The operating point. |
| `threshold_source` | `fixed_in_advance`, `development_data`, `evaluation_data` | Where the threshold came from. `evaluation_data` (tuned on the outcomes being reported) is a valid description of those data but can't support a confirmatory claim, and the contract rejects that combination. |
| `missing_score_policy` | `error`, `count_as_rejected` | What a failed or missing comparison does. A rejection can't be a false match, but it is a false non-match. |

In both the score file and the ground truth, an empty sample id, a self-comparison, or the same two samples compared twice (in either order) is an error, so malformed truth rows can't enter the denominator as failed comparisons. The threshold must be a finite number. Probes compare each pair's two samples as well as its score, so a score moved to a different comparison counts as a change. FMR = impostor pairs accepted / impostor pairs; FNMR = genuine pairs rejected / genuine pairs. EER, ROC curves and identification (closed- or open-set) are not built in.

## Sample manifests (`manifests`, optional)

A manifest is an input table that says which samples play which role. It doesn't have to contain the raw media. Use one when the unit of independence (subject, session, document, video, patient) is not the row, or when the data are files such as images.

```json
"manifests": [{
  "input": "samples", "sample_id": "sample_id", "role": "role",
  "roles": ["train", "gallery", "probe"],
  "parent_col": "parent_id",
  "asset_col": "path", "asset_sha256_col": "sha256",
  "disjoint": [
    {"roles": ["train", "gallery"], "column": "subject_id"},
    {"roles": ["train", "probe"],   "column": "subject_id"},
    {"roles": ["train", "probe"],   "lineage": true}
  ]
}]
```

| Field | Meaning |
|---|---|
| `input` | A declared input (CSV) with one row per sample. |
| `sample_id`, `role` | Columns holding a unique id and the sample's role. |
| `roles` | Every role value allowed. Any other value is a finding. |
| `parent_col` (required for lineage rules) | The sample a crop, augmentation or chunk was derived from; empty means the sample is an original. Lineage follows it to the original. A lineage rule without it is a contract error, since every sample would count as its own original. |
| `asset_col` (optional) | Path of the sample's file, relative to the project root. Every listed file is checked, and hashed into each run, so a changed image makes runs stale. |
| `asset_sha256_col` (optional) | Expected SHA-256 of each file. A mismatch is a finding. |
| `disjoint` | Pairs (or sets) of roles that must not share a unit: `column` names the unit (e.g. `subject_id`), or `"lineage": true` requires that no sample in one role derive from the same original as a sample in another. |

Overlap between roles that no `disjoint` rule names is allowed. In biometric verification, the gallery and probe sets usually share subjects by design, while the training subjects must be unseen. Declare exactly the rule the claim needs.

## Classification example (`required_outputs` entry)

Labels `[1, 0, 0, 0]` and predictions `[1, 1, 0, 0]` give accuracy 0.75, binary F1 (positive class `1`) 2/3, and macro F1 11/15. The three are different metrics of the same run, so the definition decides which one a number is.

```json
{"id": "primary_f1", "metric": "f1", "split": "final", "average": "binary", "positive_class": "1",
 "classes": ["0", "1"], "zero_division": 0, "missing_prediction_policy": "error",
 "predictions_output": "pred",
 "target": {"input": "labels", "id_col": "id", "target_col": "label"}}
```

`predictions_csv` has columns `id,prediction`. Ids and values are trimmed: ` b` and `b` are the same id, so both in one file is an error, as is an empty id or a row with more or fewer fields than the header. Values are compared as strings, so `1` and `1.0` are different classes.

## Rules that trip people up

- **CSV headers** must have unique, non-empty column names. A repeated name (e.g. two `prediction` columns) is an error, not a silent choice of one.
- **Metric values** must be finite. A recorded or reported NaN or infinity is a finding, never a pass.

- **Classify every column** of an input the model reads: allowed, forbidden, join key, or that input's `row_id`. An unclassified column is reported, because it could be a copy of a forbidden one.
- **Pipelines must read inputs from the paths in `argv`.** If the code opens `data/papers.csv` directly, the probe's modified copies never reach it, and the probe comes out inconclusive.
- **Probe the output that carries the metric.** Input-use and label-use requirements are checked against the ranking named by each `required_outputs[].ranking_output`, or against every ranking/prediction output if none is named. A probe of a diagnostic output does not count.
- **Ranking files** must give each query the ranks 1..n exactly: no gaps, ties, zeros or negatives.
- **Determinism:** two unmodified runs must produce identical rankings or predictions. Set seeds, and `PYTHONHASHSEED` if you iterate over sets.
