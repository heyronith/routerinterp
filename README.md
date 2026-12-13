# routerinterp

Research repository for investigating whether high-level affective representations causally modulate earlier-layer expert routing across recurrent iterations in looped Mixture-of-Experts (MoE) transformers, and whether altered expert computation modifies the subsequent trajectory of those representations.

Primary candidates: desperation and calmness.

Scientific methodology is documented in `RESEARCH_PROTOCOL.md`. Task sequencing is in `ROADMAP.md`. T002 transcribed the research-lead specification; both files are **pending independent audit**. Do not treat them as operational for experiments until audited. No paid compute is authorized.

## Roles

See `AGENTS.md`. Summary:

- ChatGPT is the research lead and independent auditor.
- The user controls research decisions and expenditure.
- Cursor implements only the currently authorized task.
- Modal is reserved for later computational work; none is configured in T001 or T002.
- GitHub is the authoritative project record.

## Local installation

Requires Python 3.11 or newer. If `python3` is older than 3.11, pass an explicit interpreter (for example `python3.12`).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Copy `.env.example` to `.env` if you later need local secrets. Never commit `.env`.

## Validation

```bash
ruff check .
pytest
```

GitHub Actions runs the same CPU-only lint and test steps on push and pull request. No GPU jobs or paid services are part of T001 or T002.

## Layout

| Path | Purpose |
| --- | --- |
| `src/routerinterp/` | Installable package (models, instrumentation, representations, interventions, analysis) |
| `configs/` | Experiment configuration files (later tasks) |
| `data/` | Datasets (not committed; see `.gitignore`) |
| `experiments/` | Experiment entry points (later tasks) |
| `tests/` | Unit and smoke tests |
| `modal_jobs/` | Modal job definitions (later tasks; none executed in T001) |
| `results/` | Run artifacts (not committed) |
| `figures/` | Generated figures (not committed) |
| `literature/` | Notes on related work |
| `research_log/` | Dated research notes |
| `tasks/` | Authorized task specifications |
| `paper/` | Manuscript materials |

## Status

- **T001** — Repository initialization: approved (commit `eb7718b55dcd09b7477a51f6c69ce44c5ffd81f2`).
- **T002** — Research protocol and roadmap: implemented; pending independent audit.
- **T003–T026** — Not started. Do not implement until the research lead authorizes the next task.

See `ROADMAP.md` for the full task list.
