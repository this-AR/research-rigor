# Research Rigor

**An agent skill and CLI that check whether a research result matches the task, the data and the run.**

AI coding agents are fast at building experiments, and just as fast at hiding problems in them:
- a "title-only" model that also reads abstracts;
- a scaler fit before the split;
- a test set used for tuning;
- a Recall@100 number reported as Recall@10.

Research Rigor makes the agent:

1. **Understand** the pipeline: it writes down the task, the data, the unit of independence, each stage, and every claimed number.
2. **Check the data first**: duplicates, missing values, ID-like and constant columns, proxy-leak candidates, and exact split overlap.
3. **Research known failures**: how pipelines like yours have failed, from a seed catalog and from online sources, using parallel research subagents when the host supports them.
4. **Test each failure on your project**: controlled input probes, exact data scans, metric recomputation, and code reading with `file:line` evidence.
5. **Report honestly**: what was detected, what was not observed, what was inconclusive, and what wasn't checked.

> **Status: alpha (0.6.1a1).**
> - **CLI support:** CSV inputs and sample manifests; ranking, prediction and pair-score outputs; recomputation of Recall@k and nDCG@k (ranking), accuracy, precision, recall and F1 (classification), MAE and RMSE (regression), and FMR and FNMR at a threshold (biometric verification).
> - **Agent hosts:** the skill uses the open Agent Skills format. Blind trials so far: Claude Code subagents on two constructed projects. Other hosts are untested, and no measured improvement in agents' research decisions is claimed yet.
> - **Scope:** it exposes violations and missing evidence. It does not certify that research is correct.

## What research is this for?

Research Rigor checks selected properties of data-driven experiments against their declared inputs, recorded runs and reported metrics. Automated support currently covers CSV data checks, controlled comparisons of ranking or prediction outputs, and recomputation of Recall@k/nDCG@k, accuracy/precision/recall/F1, MAE/RMSE and FMR/FNMR. Other metrics and pipeline properties get explicitly limited or guided review.

| Area | What runs | How it has been tested |
|---|---|---|
| Ranking from CSV inputs (IR, recommender systems) | Automated: input and label probes, evidence checks, Recall@k / nDCG@k recomputation | Constructed test pipelines and the bundled demo |
| Classification / regression with CSV inputs | Automated: data checks, prediction-dependence and target-use probes, and recomputation of accuracy, precision, recall, F1 (binary, macro, micro), MAE and RMSE, joined by id with a declared missing-prediction policy. Probability metrics (ROC AUC, log loss) and multilabel tasks are not recomputed yet | Constructed test pipelines with hand-calculated values |
| Split overlap | Automated: exact ID, row and group overlap between files (`scan`). With a sample manifest, `check` also tests declared role rules (e.g. training subjects unseen in the probe set), derived-sample lineage, and byte-identical files across roles. No near-duplicate or semantic matching | Constructed test pipelines |
| File-based data (images, audio) and model checkpoints | Automated: a manifest's files and `pipeline.dependencies` are hashed into every run, so changed files or weights make runs and claims stale; missing files are findings | Constructed test pipelines |
| Proxy features | Automated screening: exact-value heuristic that lists candidates, not verdicts | Constructed test pipelines |
| Candidate sets (sampled vs. full corpus) | Declared, not verified | — |
| Biometric verification | Automated: FMR and FNMR at a declared threshold, recomputed from exported pair scores against a ground-truth pair list, with score direction, failed-comparison policy and threshold provenance; probes of the genuine/impostor labels; with a manifest, training-vs-gallery/probe identity rules. EER, ROC and identification are not built in | Constructed test pipelines; not yet trialled on a real project |
| Image classification | Automated: a manifest of image files plus classification metrics (above); a class-index mapping that doesn't match the declared classes is caught | Constructed test pipelines; not yet trialled on a real project |
| NLP, forecasting, other vision tasks | Guided review by the agent, plus the checks above on exported CSV metadata, scores or predictions | Not yet trialled on real projects |
| Nondeterministic training | Probes come out inconclusive | — |

A pipeline that reads images or text can still be checked automatically if it exports CSV score or prediction tables. A CSV pipeline can still hide training-time or temporal leakage that a column probe can't establish.

Not a fit: theoretical work, literature reviews, or general debugging. Planned domain support, and what it takes to claim it, is in [ROADMAP.md](ROADMAP.md).

## Quick start

```bash
pip install git+https://github.com/this-AR/research-rigor
rigor demo title-only --out demo     # runs two small pipelines and checks them
```

Or clone the repository and run `pip install .` (needed anyway to copy the skill folder, below). Python 3.10+, no other dependencies.

The demo is a **synthetic reconstruction inspired by a real error**: a paper recommender described as title-only whose code also read abstracts.

| Variant | Reported Recall@10 | Abstract probe | Outcome |
|---|---|---|---|
| fixed | 0.373 | no dependence observed | requirements satisfied within declared scope |
| buggy | 0.71 | dependence detected (83 of 83 queries changed) | requirements not satisfied |

The buggy pipeline scores higher *because* it reads the abstract, which its method says it doesn't use.

## Install the skill

Copy `skills/research-rigor/` into your agent's skills folder:

| Agent | Location |
|---|---|
| Claude Code | `~/.claude/skills/research-rigor/` (or `.claude/skills/` in a project) |
| Codex | `~/.agents/skills/research-rigor/` (or `.agents/skills/` in a repo) |
| Other Agent Skills hosts | that host's skills folder |

Then ask your agent something like *"check whether my Recall@10 is trustworthy"* or *"audit this experiment for leakage"*.

To have the skill used on every research task, add `skills/research-rigor/assets/agents-snippet.md` to your `AGENTS.md` or `CLAUDE.md`.

## The CLI

| Command | Runs your code? | What it does |
|---|---|---|
| `rigor profile FILE [--id] [--label]` | no | rows, duplicates, missing values, constant and ID-like columns, proxy-leak candidates |
| `rigor scan --train A --test B [--id] [--group]` | no | exact ID, row and group overlap between splits, with no sampling |
| `rigor init` | no | writes a draft `rigor/contract.json` |
| `rigor run` | **yes** | runs the declared pipeline and records the command, hashes, exit status and outputs |
| `rigor probe --column T.c --output O` | **yes** | changes only that column and compares the actual outputs |
| `rigor claim …` | no | binds a reported number to a run, an artifact and a key |
| `rigor check` | no | verifies everything recorded; **use this to gate CI**: exit `0` satisfied, `1` violation, `2` usage error, `3` insufficient evidence |
| `rigor report` | no | renders the same result as Markdown; exits `0` whenever the report is written, whatever it says |
| `rigor demo title-only` | bundled code only | the demo above |

Commands that run code print the exact command first, with no shell. `profile`, `scan`, `check` and `report` never execute project code and never use the network.

### What a probe can and cannot tell you

A probe returns one of three results:

- **`dependence_detected`:** the output changed when only the probed column changed.
- **`no_dependence_observed`:** nothing changed, and a positive control showed the change reaches the program. This is bounded evidence, not proof.
- **`inconclusive`:**
  - failed or nondeterministic runs;
  - an ineffective intervention;
  - files written outside the output folder (a possible cache);
  - a positive control that didn't fire.

Every report lists its limits. Details are in [`references/checks.md`](skills/research-rigor/references/checks.md).

## How it has been checked

Every check is tested against pipelines whose true behaviour is known by construction, with expected metric values worked out by hand. Beyond that, the code has been through four independent adversarial reviews. Each one tried to make `rigor check` pass when it shouldn't (deleted evidence, probes of the wrong output, label columns left out of the contract, colliding ids, rounding tricks, NaN thresholds, malformed CSV files) and found real false passes. Every reproduced case was fixed and is now part of the test suite (37 cases). The fixes in 0.6.1a1 have not been re-reviewed yet.

What has **not** been done yet: a real-project pilot in any domain, a measured comparison of agents with and without the skill, and tests on agent hosts other than Claude Code.

## Try it and give feedback

This is an alpha, and feedback from real research is what it needs most. If you try it:

1. Run the demo, then point it at one of your own pipelines (`rigor init` writes a draft contract; `references/contract.md` explains every field).
2. [Open an issue](https://github.com/this-AR/research-rigor/issues) with what broke, what confused you, a false alarm, or a leak it missed. A small reproducible example is ideal.

Especially wanted: results on Codex, Cursor and other Agent Skills hosts, and researchers in biometrics, NLP, vision or forecasting willing to run a small pilot.

## Repository layout

```text
skills/research-rigor/        the agent skill (copy this folder)
  SKILL.md                    workflow: understand → data checks → failure research → tests → report
  references/                 contract fields, check limits, domain rules, failure-mode catalog
  assets/                     researcher-subagent prompt, independent-review prompt, AGENTS.md snippet
src/research_rigor/           the `rigor` CLI (standard library only)
tests/                        behaviour tests with hand-built oracles (leaky, clean, cached, hard-coded,
                              nondeterministic and label-peeking pipelines), plus every case from the
                              independent reviews
ROADMAP.md                    planned domain support and what it takes to claim it
```

## Development

```bash
pip install -e ".[dev]"
pytest -q
```

Every check has tests against pipelines whose true behaviour is known by construction. Doc tests check that documented commands, enum values, the example contract's shape and the skill's size match the code; they do not execute every documented workflow.

## Privacy and security

- There is no telemetry.
- Run evidence stays in `.rigor/`; add it to `.gitignore`.
- `run` and `probe` execute the declared command with your privileges and without a sandbox. See [SECURITY.md](SECURITY.md).

## License

MIT
