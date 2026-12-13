# Agent operating rules

This file is binding for every contributor and automated agent working on `routerinterp`.

## Roles

- **ChatGPT** is the research lead and independent auditor. It authorizes tasks, reviews evidence, evaluates external phase-review findings, and may reject work that does not meet protocol. Research-lead audits remain mandatory after every implementation task.
- **The user** controls research decisions and expenditure and retains final authority. No compute, API, or paid-service spend occurs without explicit user approval.
- **Cursor** implements only the currently authorized task. It does not start T00N+1 while T00N is open, and it does not expand scope into experiments, model downloads, or methodology design unless that work is the authorized task.
- **External research agent** conducts an independent review after every phase (IPR-01 through IPR-06). The reviewer inspects the actual repository at a specified commit, including relevant code, configurations, tests, logs, artifacts, and primary literature. The reviewer operates in **read-only** mode.
- **Modal** provides computational infrastructure when a later authorized task requires it. Modal jobs are not run during infrastructure-only tasks.
- **GitHub** is the authoritative project record: code, configuration, issues, pull requests, and CI results.

## Process

- No task advances without research-lead approval.
- Stop after completing the authorized task and submit evidence for independent review.
- Do not independently invent or modify scientific methodology. `RESEARCH_PROTOCOL.md` and `ROADMAP.md` are finalized by the research lead.
- Do not fabricate results.
- Do not make silent methodological changes. Any protocol change must be written, attributed, and approved.
- Do not incur unauthorized compute expenditure. Budget for an authorized task is stated in that task. If the budget is `$0`, do not start GPU jobs, paid Modal runs, paid APIs, or other billable services.

## Independent phase reviews

Gates IPR-01 through IPR-06 are mandatory. Schedule and procedure: `reviews/README.md`. Brief: `reviews/REVIEWER_BRIEF.md`. Template: `reviews/REVIEW_TEMPLATE.md`.

- An external research agent reviews after every phase, at a specified commit, in read-only mode.
- Reviews must distinguish verified evidence from reported or inaccessible evidence.
- Findings are classified as Critical, Major, Minor, or Advisory.
- Critical and Major findings must be resolved and independently verified before progression.
- Missing essential evidence blocks progression.
- The research lead evaluates the external findings and documents responses without rewriting the original report.
- The user retains final authority over research decisions and expenditure.
- No subsequent phase begins until its preceding review gate is cleared.
- No publication release occurs until IPR-06 is cleared.
- Do not create fictional completed review reports.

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
