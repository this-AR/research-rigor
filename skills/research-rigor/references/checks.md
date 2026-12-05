# What each check establishes and what it cannot

Read this before interpreting a surprising result. Each entry says what the check tests, whether it touches outcomes, its coverage, and its limits.

## CONTRACT (`rigor check`)
- **Tests:** the contract is complete and consistent:
  - referenced inputs and columns exist;
  - no column is both allowed and forbidden;
  - every column of a model-facing input is classified;
  - label inputs aren't also model inputs;
  - metric definitions are complete;
  - a confirmatory intent isn't paired with prior exposure to final outcomes.
- **Outcomes:** never read.
- **Cannot establish:** that the declared meanings are true. A column labeled `title` is trusted to be the title.

## scan (`rigor scan`)
- **Tests:** exact overlap between two CSV files: IDs, whole rows (minus the id and any `--exclude` columns), and declared groups. Also duplicates inside the first file.
- **Coverage:** every row, no sampling; values are whitespace-trimmed. Memory grows with the first file's size.
- **Outcomes:** never modeled. A label column only takes part in row comparison if you don't exclude it.
- **Cannot establish:** whether an overlap is wrong. That depends on the task: an unseen-subject claim forbids subject overlap, while a biometric gallery/probe design needs it. It also doesn't find near-duplicates.

## Manifests (`rigor check`, when the contract declares `manifests`)
- **Tests:**
  - sample ids are unique and non-empty;
  - every role is declared;
  - parent chains end at an original;
  - every listed file exists and matches its recorded hash;
  - for each `disjoint` rule, no unit value (or original, for lineage) and no byte-identical file is shared between the named roles.
- **Outcomes:** never read.
- **Coverage:** every row and every listed file, rehashed on every check (no cache). A row in a disjoint role with an empty unit value makes that rule `inconclusive`. A missing file is a finding, so it can't silently leave the population. A row with more or fewer fields than the header makes the manifest an `error`. A run records the files listed in the manifest it actually received, so a probe's modified copy is tracked by its own files.
- **Cannot establish:**
  - near-duplicates such as resized, re-encoded or paraphrased copies, unless the manifest links them through parent ids;
  - adjacent video frames or other related samples that the declared unit doesn't group;
  - that the manifest describes what the program actually read.

## run (`rigor run`)
- **Records:** the command (an argument list, no shell), the SHA-256 hashes of the inputs, code, `pipeline.dependencies` and every manifest-listed file, the exit code, the outputs in a fresh folder, and files written outside that folder.
- **Complete only if:** the exit code is 0 and every declared output exists.
- **Cannot establish:** which files the program actually opened. It runs with your privileges and is not a sandbox.

## probe (`rigor probe`)
- **Tests:** whether the compared output (a ranking or predictions) changes when only the probed column changes.
- **Label obligations:** every label column named anywhere in the contract (a metric's `relevance`, `target` or `pairs`, or `label_columns`) must be probed, even if its input isn't listed in `evaluation_inputs`.
- **Interventions:**
  - `permute`: each row receives another row's value, so the schema and distribution are preserved;
  - `constant`: one neutral value for every row.

  Row order, IDs and other columns are untouched. An intervention that changes no rows is marked ineffective.
- **Controls:**
  - two unmodified baseline runs must agree;
  - JSON values that already differ between baselines (timings) are treated as noise;
  - a positive control must show that interventions reach the program: either perturbing an allowed column in the same file changes the output, or another declared output changes (e.g. the metrics move when labels are perturbed).
- **Results:** `dependence_detected` / `no_dependence_observed` / `inconclusive`.
- **What `check` requires:** for each forbidden column and each label column (the relevance `item_col` and `grade_col`, a metric's `target_col` or pair `relation_col`, plus any `label_columns`), a current probe that changed *that* column and compared *the model output behind the metric*. Every run the probe rests on (baselines, interventions, the positive control, and the modified input copies) must still exist unchanged. Otherwise the result is `not_run` or `stale`.
- **Older biometric evidence:** pair-score probes must record the current sample-identity comparison version. Older score-only probe records are `stale`; re-run them so both sample identities and scores are compared. Reversing the order of the same two samples is equivalent.
- **Scope:** with `pipeline.scope: inference_only`, only scoring was re-run, so the report states that training-time use was not checked.
- **Cannot establish:**
  - non-use: a column may matter only for rows or code paths these data don't exercise;
  - effects through caches built before the probe, when `workdir` is `project` (use `isolated`);
  - effects through copies of the information in unprobed files;
  - which of several jointly probed columns caused a change.
- **Not supported yet:** nondeterministic pipelines (they come out inconclusive; paired seeds aren't supported).

## CLAIM-BINDING (`rigor claim` + `rigor check`)
- **Tests:** a reported value is the number recorded under a named key by a complete, unmodified, current run. For `recall_at_k` and `ndcg_at_k`, the value is recomputed from that run's ranking and label files under the declared k, aggregation and empty-relevance policy. For `accuracy`, `precision`, `recall`, `f1`, `mae` and `rmse`, it is recomputed from the run's predictions joined by id to the target file, under the declared averaging, classes, positive class, zero-division value and missing-prediction policy. Prediction ids outside the target file, or values outside the declared classes, make the claim inconclusive. For `fmr_at_threshold` and `fnmr_at_threshold`, it is recomputed from the run's pair scores and the ground-truth pairs under the declared threshold, score direction and missing-score policy. The declared `threshold_source` is recorded, not verified.
- **Stale when:** the contract, an input, the code, a dependency (e.g. a checkpoint), a manifest-listed file or the output file changed after the run.
- **Two separate comparisons:** the claim's `decimals` affect only *reported vs. recorded*. A recorded or reported NaN or infinity is a finding. Metric identity (*recorded vs. recomputed*) uses the raw recorded value and is strict (floating-point noise only), unless the required output declares `recorded_decimals` because the pipeline rounds the metric it writes. Neither the display precision nor how the artifact spells the number (`1.0000` is read as `1.0`) can make a wrong metric pass.
- **Cannot establish:** that the declared candidate policy was the one used, or that the logs weren't edited by their author. That needs independent or protected evaluation. Metrics without a built-in recomputation come out `inconclusive`: the binding is checked, the definition is not.

## Outcome
- `requirements satisfied within declared scope`: every required check has evidence and passes.
- `requirements not satisfied`: at least one violation.
- `insufficient evidence to determine`: something required is missing, stale or inconclusive.

None of these says the research is correct; they cover only the declared scope.
