# Security and trust boundaries

## What runs code
- `rigor scan`, `rigor check` and `rigor report` read files only. They never execute project code and never use the network.
- `rigor run`, `rigor probe` and `rigor demo` execute a command, **with your privileges and without a sandbox**:
  - `run` and `probe` execute the command declared in `rigor/contract.json`, so review that file before running it in a project you didn't write;
  - `demo` executes only its own bundled code.

  The command is passed as an argument list (no shell) and is printed before it runs.

## What the evidence can show
Hashes in `.rigor/` detect changes relative to recorded state. They can't stop the author of a project from editing both the files and the records. For adversarial settings, run the checks with a verifier and labels the author can't modify.

## Privacy
There is no telemetry and no network access. Reports contain relative paths and counts, not raw rows or IDs. `.rigor/` may contain copies of your data (probe inputs) and logs; keep it out of version control.

## Reporting a vulnerability
Open a private security advisory on the GitHub repository. Never post confidential research data in a public issue.
