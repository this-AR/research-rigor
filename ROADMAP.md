# Research Rigor: expanding domain support without weakening the promise

**Date:** 2026-12-05  
**Implementation inspected:** `research-rigor`, commit `612719a`, version `0.3.0a1`  
**Status:** design proposal; the new schemas, metrics, adapters, and checks below are not implemented by this document.

> **Progress (0.6.1a1):** built and tested on constructed pipelines: classification/regression metrics with id alignment (§2.3), role-aware sample manifests with lineage and asset/checkpoint hashing (§2.2), fixed-threshold biometric verification (FMR/FNMR, §3), and the image-classification path (§6). Not yet built: fit-boundary records (§2.4), EER/ROC/identification, NLP near-duplicates (§4), forecasting availability (§5), stochastic probes (§7). No real-project pilot has been run for any domain (§8).

## Recommendation

Yes, expand into biometrics, NLP, forecasting, and vision. Do it through a few concrete experimental tasks and shared verification capabilities. Keep the central question: **did this experiment respect its declared information boundaries, and does this number correspond to the recorded run and metric definition?**

The strongest next step is a shared classification/regression foundation, followed by a biometric verification pilot and an image-classification pilot. NLP classification can reuse that foundation. Forecasting needs an additional model of information availability over time. Detection, segmentation, generative-language evaluation, and general statistical inference should follow only when their own protocols have tests and a maintainer.

Do not make all of these prerequisites for publishing the current narrow alpha. The existing alpha and each later domain increment can have their own explicit scope.

## 1. Correct the coverage description first

“Fully supported” is too broad for the proposed public text. Three separate questions need answers: what runs automatically, what its result establishes, and how the behavior has been evaluated.

| Area | Accurate description of current support |
|---|---|
| Ranking from declared CSV inputs | Automated input probes, evidence checks, and Recall@k/nDCG@k recomputation; constructed tests and the bundled demo exercise the workflow. Finite probes still provide bounded evidence. |
| Candidate sets | The declared candidate policy is trusted. Sampled-versus-full-corpus compliance is not verified. This is an accepted scope limit. |
| Tabular classification/regression | CSV structure checks and prediction-dependence probes exist. Unsupported metric formulas are not independently recomputed and their claim checks remain inconclusive. Classification probe fixtures exist; that does not establish complete domain validation. |
| Proxy features | A narrow exact-value screening heuristic identifies candidates. It cannot decide whether a feature is legitimate at prediction time or detect every proxy. |
| NLP duplicates | Existing CSV comparisons can detect identical selected content, with other fields excluded appropriately. They do not perform general near-duplicate or semantic-overlap detection. |
| Pretraining contamination | Comparing supplied corpora is possible in principle. Absence of overlap with unknown or unavailable model training data cannot be established by this tool. |
| Biometrics, forecasting, and vision | The skill has relevant guidance and some reusable data checks. A reference paragraph is not an implemented or field-validated detector. |
| Nondeterminism | Differing baselines make current probes inconclusive. Setting a seed is not a guarantee of identical execution across operations, hardware, or versions. [PyTorch reproducibility documentation](https://docs.pytorch.org/docs/2.15/notes/randomness.html). |

Avoid saying that every non-CSV pipeline must be manual. A model consuming images can export a score table that is independently checked. Conversely, a CSV pipeline can contain training or temporal leakage that a column probe cannot establish. Describe support by the artifacts and checks available.

Suggested public wording:

> Research Rigor checks selected properties of data-driven experiments against their declared inputs, recorded runs, and reported metrics. Automated support currently covers CSV data checks, controlled comparisons of ranking or prediction outputs, and Recall@k/nDCG@k recomputation. Other metrics and pipeline properties receive explicitly limited or guided review. Candidate policy is declared, not verified. Domain coverage and real-project validation are listed separately.

## 2. Build the shared foundation once

### 2.1 Separate observations, policy judgments, and evidence

An observation such as “these splits share 12 subjects” is not a violation until a declared rule says those roles must be disjoint. Store the observation, applicable policy, and resulting finding separately. Missing information must not silently become a pass.

Every required check should identify its contract version, input role, pipeline stage, compared output, supporting artifacts, checker version, and limits. Reports should distinguish computed results, user declarations, manual review, and unsupported requirements. Reuse the existing contract/run/probe/claim structure rather than introducing a second evidence system for each domain.

### 2.2 Introduce role-aware sample manifests

A manifest is a table describing the examples; it need not contain their raw media. Use a small required core and task-specific optional fields:

| Field | Purpose |
|---|---|
| `sample_id` | Stable identity of an example; join predictions to targets by this key, never row position. |
| `role` | Training, tuning, calibration, enrollment/gallery, evaluation/probe, or another explicitly defined role. |
| `asset_path`, `asset_sha256` | Identify a referenced file and its bytes when raw files are used. |
| `group_id` | The independence unit: subject, document, conversation, patient, video, site, or series. |
| `session_id` / `source_id` | Additional grouping when the claim requires new sessions or sources. |
| `parent_id` | Link augmentations, crops, chunks, or derived examples to their source. |
| Time fields | Add only for tasks needing temporal availability; see the forecasting section. |

Labels should have a separate declared role even if physically stored in the same table. Treat IDs as join keys by default, not automatically valid predictive features.

Hash referenced assets and model checkpoints as run dependencies. Hashing only the CSV containing their paths does not detect changed images or changed model weights. Scope file discovery to declared roots and manifests. Record missing/unreadable assets explicitly; do not silently drop them.

Manifests describe supplied information. They do not authenticate a dataset's real-world provenance or prove the program read only those files. Keep the existing execution trust boundary visible.

### 2.3 Make classification and regression metrics complete

Start with accuracy, binary/multiclass precision and recall, F1, MAE, and RMSE. Add probability metrics such as ROC AUC and log loss only after score direction, class order, and probability semantics are represented correctly. Multilabel classification should have its own explicit support boundary.

Before calculating any metric, require:

- A target source and an independent evaluation population.
- Unique prediction keys, exact target alignment, and a declared policy for missing predictions, abstentions, extra rows, and excluded examples.
- For classification: class vocabulary, positive class where applicable, averaging, sample weights if supported, threshold and threshold-selection provenance, and zero-division behavior.
- For regression: units, target transforms and inverse transforms, aggregation, and finite numerical values.
- A numerical comparison policy independent of how the result is displayed; approximate artifact values should carry explicit precision rather than leaving the verifier to guess it.

For example, labels `[1, 0, 0, 0]` and predictions `[1, 1, 0, 0]` give accuracy `0.75`, positive-class F1 `2/3`, and macro F1 `11/15`. A test should distinguish these even though every value comes from the same run. [The F1 API documents the distinct averaging and zero-division choices](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html).

This foundation supports tabular ML, text classification, image classification, and some forecasting outputs. It is more useful than adding four separate sets of broad instructions.

### 2.4 Keep fitted preprocessing within the declared training boundary

Record which examples were used to fit preprocessing, select features, tune parameters, calibrate thresholds, and fit the final model. A framework adapter can emit fit-stage records; those records remain instrumented evidence, not proof against arbitrary bypasses. For a selected small pipeline, also execute an independent controlled comparison.

Fitted transformations must respect the evaluation protocol; standard supervised evaluation learns them from training data. [Scikit-learn's leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage) gives concrete examples. Preserve explicitly declared transductive settings, such as indexing an available retrieval corpus, instead of applying a universal ban to every operation on evaluation inputs.

### 2.5 Extend the current CLI and modules incrementally

Keep `run`, `probe`, `claim`, `check`, and `report` as the common workflow. Add task-specific parsers and metric functions behind that interface. Extend `scan` with explicit column selection, grouping roles, and asset-manifest checks before inventing a separate command for every domain.

Keep basic metrics, metadata comparisons, and byte hashes lightweight. Put image decoding, perceptual matching, or larger text indexes behind optional dependencies. Reuse established task evaluators where definitions are complex, record their versions/settings, and test them against small independent oracles. No plugin marketplace or general workflow engine is needed for the first extensions.

## 3. Biometrics: begin with verification and explicit enrollment roles

**First supported task:** comparing two samples to verify a claimed identity, using recorded pair scores. Treat closed-set identification and open-set identification as later, distinct protocols.

Required artifacts:

- Sample manifest with subject, session, role, parent image, and file/checkpoint dependencies.
- Pair-score table keyed by pair ID and the two sample IDs.
- Ground-truth relation and expected pair population in a separate evaluation role.
- Score direction, acceptance rule, fixed threshold or declared curve protocol, and handling of failed acquisition/template generation.
- A record of the data used to select an operating threshold.

Automate subject/session/source overlap according to the claim, repeated pairs, self-comparisons when forbidden, missing scores, duplicate assets, derived-image ancestry, label alignment, and metric recomputation.

Start with false match rate (FMR) and false non-match rate (FNMR) at a specified threshold. With higher scores indicating a match and acceptance at score >=0.65, genuine scores `[0.8, 0.6]` and impostor scores `[0.7, 0.2]` give FMR = FNMR = 0.5. This is a unit-test oracle, not a realistic benchmark. [NIST's verification evaluation explains these thresholded rate definitions](https://pages.nist.gov/frvt/html/frvt11.html).

Do not collapse all uses of thresholds into one rule. A threshold selected on development data and evaluated unchanged is different from an empirical EER or ROC curve summarized on evaluation data. The latter can be a valid descriptive result; it does not establish a separately calibrated deployment operating point. If EER is added, declare interpolation and tie handling.

Mandatory counterexamples:

| Scenario | Expected treatment |
|---|---|
| Model trained on subjects A/B; gallery and probe contain C/D | Gallery/probe identity overlap can be valid while the trained model is evaluated on unseen identities. |
| Model trained on A/B; evaluation claimed unseen includes B | Flag the conflict with the declared unseen-identity claim. |
| Two crops of the same original cross roles declared independent | Detect the shared parent when supplied; exact byte matching alone is insufficient. |
| Threshold is chosen using evaluation outcomes but reported as independently calibrated | Flag provenance/claim conflict when that selection is evidenced. |
| Failed matches are omitted from the score file | Enforce the declared population and failure policy; do not improve the denominator silently. |

A person appears in many biometric pairs, so do not treat all pairs as independent observations when adding uncertainty estimates. The resampling design needs to follow the independent units and the pairing protocol.

Pilot this on a real ear, face, or fingerprint project whose protocol you understand. Small synthetic score tables should cover logic in CI; the pilot should test actual exports, file dependencies, and the researcher's interpretation. Publishing raw identities or images is not required for a useful public report.

## 4. NLP: begin with text classification and document lineage

**First supported tasks:** text classification and the existing retrieval workflow. Generation, translation, extraction, and language-model evaluation need separate metric contracts and should not inherit a generic “NLP supported” label.

Required artifacts: text/sample IDs, source-document or conversation IDs, split roles, chosen text fields, label sources, model/checkpoint versions, and preprocessing configuration. For prompt-based classification, also record prompt/template and exemplar-selection provenance.

First automated additions:

- Exact text-content overlap independent of unrelated metadata or labels. Store the normalization recipe and distinguish raw-byte equality from normalized equality.
- Document/conversation/source grouping and chunk ancestry across splits.
- Forbidden metadata and evaluation-label probes, with controls on actual model outputs.
- Classification metric recomputation from the shared foundation.
- Where supplied, evidence of tokenizer, vocabulary, feature selection, and threshold fitting relative to the declared roles.

Add near-duplicate discovery later as a bounded candidate search. A possible implementation uses n-gram fingerprints to retrieve candidates, followed by an explicit similarity calculation. Record normalization, candidate-generation settings, similarity threshold, searched population, and known retrieval limits. Similarity should prompt a policy-aware review, not an automatic accusation of leakage. [Lee et al.'s deduplication study distinguishes repeated substrings and approximate document matches](https://aclanthology.org/2022.acl-long.577/).

Mandatory counterexamples: identical text with different IDs and labels; chunks from one document split across training/evaluation; unrelated documents sharing boilerplate; a legitimate shared vocabulary; a metadata field that encodes the target; and an unavailable pretraining corpus. The last must be reported uncheckable, not uncontaminated.

For generation, metric names alone are inadequate: references, normalization/tokenization, decoder settings, prompts, and evaluator versions can change results. Add a narrow named task only after those are captured. A learned or LLM judge also needs its own prompt/model/version and cannot be treated as ground truth merely because a number was recorded.

## 5. Forecasting: represent what was knowable at each prediction

**First supported task:** point forecasts at declared origins and horizons, with reproducible temporal evaluation. Begin with MAE/RMSE and explicit per-series/per-horizon aggregation.

Required artifacts include `series_id`, forecast origin, target time, horizon, model fit cutoff, feature availability time, training-label availability time, actuals, predictions, and the declared evaluation schedule. Timestamps need timezone and calendar/interval semantics. Where data can be revised, record the vintage available at the origin.

The relevant rule is whether information was available by the time the prediction was made. Event timestamps alone are insufficient:

- An observation occurred at 09:00, was published at 11:00, and was used for a 10:00 prediction: not available at that origin.
- Next month's holiday calendar was already published at the origin: its future date does not itself make it a leak.

Automate temporal inequalities and alignment where metadata is supplied: feature/label availability versus permitted cutoffs, target/horizon alignment, overlapping target windows where disallowed, missing series/horizons, and model refit provenance. Use rolling-origin examples as the main supported evaluation pattern. [Forecasting: Principles and Practice](https://otexts.com/fpp3/toolbox.html#time-series-cross-validation) distinguishes forecast evaluation from in-sample fitted performance.

Do not label every random split in every time-indexed dataset invalid. Evaluate it against the actual claim; future forecasting needs information boundaries that differ from an explicitly retrospective interpolation task. A fixed row-count gap is not a universal solution for panel data, irregular timestamps, delayed labels, or overlapping windows. [TimeSeriesSplit documents its time-order and spacing assumptions](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html).

Mandatory counterexamples: a centered rolling statistic using future targets; correctly lagged features; delayed publication; known future covariates; a scaler fit across the evaluation period; incorrect horizon joins; and a missing hard-to-predict series. Code review remains necessary when feature availability or transformation lineage is unavailable.

Add MASE, probabilistic forecasts, and interval metrics only as separate increments. Their scale sources, zero denominators, quantile conventions, and coverage populations require explicit definitions.

## 6. Vision: share asset checks with biometrics, start with classification

**First supported task:** single-label image classification with a sample manifest and prediction export. The common classification metrics and asset-dependency records supply most of the initial machinery.

Add exact file hashes, split checks by scene/video/patient/source as declared, parent tracking for crops/augmentations, stable label-map validation, missing/corrupt-file accounting, and model/checkpoint/preprocessing provenance. An unreadable image is evidence affecting population coverage, not an example to skip silently.

Byte-identical images are exact matches. Resized/recompressed copies need a separate detector; perceptual similarity should be presented as candidate evidence with a stated threshold. Adjacent video frames can be strongly related without matching either hash, which is why source grouping matters.

Filename/metadata leakage is a specific probeable claim when the loader uses those fields. A carefully designed rename or metadata intervention must preserve image-to-label joins and use a fresh declared manifest. Merely changing a path cell and breaking the loader proves nothing. Evidence that metadata was ignored also does not establish that the pixels contain no confounders.

Mandatory counterexamples: a copied image with another filename; an augmented child in another split; correctly grouped videos; wrong class-index mapping; a filename encoding a label; and skipped corrupt images.

Treat object detection and segmentation as later tasks with dedicated schemas and established evaluators. “mAP” is underspecified without matching rules and averaging settings; COCO, for example, distinguishes AP across IoU thresholds from AP at a single threshold and has area/max-detection settings. [COCO evaluation specification](https://cocodataset.org/dataset/detection-eval.htm). Recording the evaluator/configuration is part of metric identity.

## 7. Nondeterministic training needs a separate protocol

Keep the current inconclusive result until a tested stochastic-comparison method exists. First separate deterministic scoring of a frozen model from rerunning stochastic fitting; the former can provide useful inference-only checks without asserting anything about training.

For a future stochastic protocol, predeclare matched seeds/initial states, repeated unmodified controls, comparison statistics, meaningful effect sizes, compute budgets, and the decision rule. Use the same grouping/time structure that the task requires. A few paired seeds do not prove absence of dependence, and a statistically non-significant difference is not equivalence. Never select seeds because they make the probe look clean.

This extension is optional future scope. It need not delay the deterministic task pilots.

## 8. What earns a support claim

A domain addition needs more than a reference document. Use two independent descriptions:

| Capability | Validation maturity |
|---|---|
| Automated computation, automated screening, declared assumption, guided review, or unsupported | Proposed, tested on constructed fixtures, tested on a named real-project pilot, or exercised across multiple independent projects |

For every task promoted beyond a proposal, require an artifact specification, explicit checks and non-checks, hand-derived metric examples, planted-failure and valid-counterpart fixtures, clean-environment execution, and error-path tests. Before calling it real-project tested, run at least one named pilot with a researcher who can assess whether the findings follow the protocol. One pilot is a pilot, not evidence for an entire discipline.

Report false passes and false accusations separately. Include deleted evidence, wrong-output probes, stale assets/checkpoints, altered query populations, wrong class mappings, malformed tables, and legitimate exceptions in the regression suite. Preserve the earlier audit's lessons as shared tests for every new task.

Agent evaluation is separate from checker evaluation. Compare matched tasks with and without the skill, verify that it actually loaded, and measure correct actionable findings, false accusations, unsupported conclusions, runtime, and tool cost. Researching more failure modes is not automatically better performance.

All diagnostics used to revise an experiment belong in development or explicitly exploratory audit work. A confirmatory final evaluation should follow a frozen protocol; repairs after exposure must be disclosed. Do not turn the checking workflow itself into hidden tuning on final outcomes.

## 9. Delivery sequence and completion gates

| Increment | Deliverable | Gate before claiming support |
|---|---|---|
| A: shared core | Role-aware manifests, prediction/target alignment, classification/regression metrics, asset/checkpoint dependencies, scope-aware reports | Hand-calculated metric oracles, valid/invalid population tests, evidence invalidation tests, existing ranking behavior retained |
| B: biometrics + image classification | Pair-score verification and image-classification examples using the shared asset/split checks | Valid gallery/probe identity overlap is accepted; prohibited training overlap is flagged; pair/threshold and image-label metrics independently checked |
| C: NLP classification | Content-specific exact duplicates, source/chunk grouping, classification example | Duplicate content with changed metadata is caught; legitimate shared boilerplate is not automatically condemned; pilot completed |
| D: forecasting | Availability/cutoff records, forecast alignment, temporal checks, point-metric example | Delayed data and future-derived features are caught when evidenced; known future covariates are accepted; pilot completed |
| E: selected advanced tasks | Near-duplicate screening, identification, detection/segmentation, generation metrics, or stochastic probes | A demonstrated user need, a named evaluator/protocol, task-specific oracles, and maintenance ownership |

If maintainer capacity is limited, ship one increment at a time. Prioritize a biometric pilot because it connects to the project's stated research interests; change that order if a different real-project partner is ready first. Do not promise completion dates before running the first integration and measuring its effort.

Other possible extensions should reuse these capabilities: audio through speaker/session manifests and task-specific scores; medical imaging through patient/site grouping; graph learning through node/edge/time roles; and general statistical analyses through estimand and analysis-provenance records. These are future directions, not claims of current coverage or automatic causal-validity checking.

## 10. Keep the public story concrete

Use one executed example per promoted task: show the claimed protocol, the planted mistake, the observed evidence, the corrected variant, and remaining limits. Generate scores by execution rather than selecting a dramatic improvement for marketing.

Publish a capability matrix instead of a wall of domain names. Let contributors submit a small reproducible failure, a valid counterpart, expected results, and a proposed scope description. A reliable biometric or forecasting example is a more useful addition than saying the skill now covers all science.

The immediate implementation target is **classification/regression metrics plus manifest-based evidence**, followed by a small biometric verification pilot. That preserves the original product while making broader support concrete and testable.
