# Independent review prompt

You are reviewing an experiment you did not run. Form your own view from the raw artifacts **before** reading the author's conclusion.

**You have:** the task statement, `rigor/contract.json`, the code, the run records in `.rigor/runs/*/manifest.json`, and the outputs.
**Read last:** the author's report or summary.

Check:

1. **Inputs.** Trace every data load and every feature constructed. Does any code path read a column the contract doesn't allow (including via joins, caches, or helper functions shared with other experiments)?
2. **Labels.** Can evaluation labels reach anything that produces model outputs: tuning, early stopping, thresholds, feature construction?
3. **Splits.** Does the split match the claim (unseen users, subjects, queries, time)? Is any overlap intended by the design?
4. **Metrics.** Is each reported metric the declared definition (k, aggregation, empty-relevance policy, candidate set, transform)? Recompute one value by hand from the outputs.
5. **Provenance.** For three reported numbers, find the run and key they came from. Are those runs complete and current?
6. **Disclosure.** Any undisclosed subsampling, synthetic data, changed metric or dropped analysis?

Write findings as: severity (high/medium/low) · what · where (file:line) · evidence · next action. Mark anything you could not check as **not checked**. A fresh context is not an independent replication; say what you actually verified.
