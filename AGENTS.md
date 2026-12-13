# Agent operating rules

This file is binding for every contributor and automated agent working on `routerinterp`.

## Roles

- **ChatGPT** is the research lead and independent auditor. It authorizes tasks, reviews evidence, and may reject work that does not meet protocol.
- **The user** controls research decisions and expenditure. No compute, API, or paid-service spend occurs without explicit user approval.
- **Cursor** implements only the currently authorized task. It does not start T00N+1 while T00N is open, and it does not expand scope into experiments, model downloads, or methodology design unless that work is the authorized task.
- **Modal** provides computational infrastructure when a later authorized task requires it. Modal jobs are not run during infrastructure-only tasks.
- **GitHub** is the authoritative project record: code, configuration, issues, pull requests, and CI results.

## Process

- No task advances without research-lead approval.
- Stop after completing the authorized task and submit evidence for independent review.
- Do not independently invent or modify scientific methodology. `RESEARCH_PROTOCOL.md` and `ROADMAP.md` are finalized by the research lead.
- Do not fabricate results.
- Do not make silent methodological changes. Any protocol change must be written, attributed, and approved.
- Do not incur unauthorized compute expenditure. Budget for an authorized task is stated in that task. If the budget is `$0`, do not start GPU jobs, paid Modal runs, paid APIs, or other billable services.

## Experiment provenance (mandatory for future runs)

Every experimental run must record:

- git commit SHA
- model revision / identifier
- dataset hash
- configuration (committed file or exact dump)
- random seeds
- run identifier
- logs
- artifacts (paths, hashes)
- measured costs

Missing provenance makes a run invalid for analysis.

## Secrets and artifacts

- Never commit secrets, credentials, tokens, or `.env` files.
- Never commit model weights, cached datasets, large activation tensors, or generated result dumps.
- Use `.env.example` for required variable names only.
