# routerinterp

Research repository for investigating whether high-level affective representations causally modulate earlier-layer expert routing across recurrent iterations in looped Mixture-of-Experts (MoE) transformers, and whether altered expert computation modifies the subsequent trajectory of those representations.

Primary candidates: desperation and calmness.

Scientific methodology is documented in `RESEARCH_PROTOCOL.md` (T002 approved). Task sequencing and independent phase-review gates are in `ROADMAP.md`. T002-A added mandatory external reviews after each phase; that amendment is **pending independent audit**. No paid compute is authorized. No subsequent phase begins until its preceding IPR gate is cleared.

## Roles

See `AGENTS.md`. Summary:

- ChatGPT is the research lead and independent auditor.
- The user controls research decisions and expenditure.
- Cursor implements only the currently authorized task.
- An external research agent conducts read-only independent reviews after each phase (IPR-01–IPR-06).
- Modal is reserved for later computational work; none is configured in T001, T002, or T002-A.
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

GitHub Actions runs the same CPU-only lint and test steps on push and pull request. No GPU jobs or paid services are part of T001, T002, or T002-A.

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
| `reviews/` | External phase-review brief, template, and future IPR reports |
| `tasks/` | Authorized task specifications |
| `paper/` | Manuscript materials |

## Status

- **T001** — Repository initialization: approved (commit `eb7718b55dcd09b7477a51f6c69ce44c5ffd81f2`).
- **T002** — Research protocol and roadmap: approved (commit `44b9183aae7aa99c7f173ff0951468133e5e4288`).
- **T002-A** — Independent phase review governance: implemented; pending independent audit.
- **T003–T026** — Not started. Do not implement until the research lead authorizes the next task.
- **IPR-01–IPR-06** — Pending. No fabricated reports.

See `ROADMAP.md` for the full task list and `reviews/` for gate procedure.
