# Rules depend on the declared setup

The same observation can be a violation in one design and required in another. Declare the setup first, then judge.

| Context | Declare | A violation when… | Not a violation when… |
|---|---|---|---|
| Recommendation | Known vs new users/items; interaction times; when metadata becomes available; full vs sampled candidate set | text or popularity from held-out interactions feeds the model; the method claims "title only" but outputs depend on the abstract; sampled-candidate metrics are reported as full-corpus metrics | the declared deployment has that metadata at prediction time and the method says it uses it |
| Retrieval | Candidate corpus; which labels (qrels) exist at tuning time; transductive operations allowed | test qrels influence tuning or rankings; the same or near-duplicate queries sit in tuning and test sets when the claim is about unseen queries | the declared, fixed test corpus is indexed (often part of the deployment setting) |
| Biometrics | Roles of model training, tuning, enrollment/gallery and probe sets; known- vs unseen-identity claim; sessions | identities used to train the model reappear in an evaluation claimed as unseen-identity; the decision threshold is tuned on the evaluation set; same-session images span training and evaluation | gallery and probe share identities by design (that is how verification works); this must be declared |
| Forecasting | Feature time vs target time; horizon; history available at each prediction | a feature uses data from after the prediction time; random K-fold on time-ordered data; centered rolling windows | lagged features that exist at prediction time |
| Statistics | Independent unit; repeated measures; estimand; outcome family; sequential looks | rows from one subject treated as independent; uncorrected multiple outcomes presented as confirmatory; stopping when significant | exploratory analyses clearly labeled; a pre-specified correction |
| Literature | Search coverage; access level of each source; version/correction status | a claim attributed to a source not actually read, or not supported at the cited location | marking a source "abstract only" or "unverified" |

## Uncertainty

Different sources of uncertainty need different treatment:

- **Random seeds** measure variation from random procedures.
- **Bootstrap or other resampling** estimates sampling uncertainty. Resample the independent unit (query, user, subject, site), and use paired comparisons when both methods are evaluated on the same units.
- **Permutation tests:** the smallest possible p-value is 1/(B+1), so five permutations is a smoke test, not a significance test. Pick a permutation scheme that respects groups and time.

## Baselines

Use a trivial baseline and a credible comparator for the task (for ranking: BM25 or popularity; for recommendation: item-kNN or matrix factorization). Record each tuning budget. A valid result can fail to beat a baseline; report that accurately.
