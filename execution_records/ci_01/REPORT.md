# CI-01 — Continuous Integration Optimization

Branch: `engineering/ci-optimization`

Implementation commit evaluated by the recorded final runs: `ca800c094c50e130ce6ba84368c713682e2c0ef4`

Base commit: `a9e74480180572a8d66b997b278229b6a5bbe069` on `main`

The branch is separate from `main`. It has not been merged. No Modal computation was launched for this task. The diff from the base commit changes CI workflows, CI support scripts, shard duration data and this evidence directory. It does not change `src`, `tests`, `modal_jobs` or `pyproject.toml`.

## Implementation

- `.github/workflows/ci.yml` runs the complete pytest suite on eight parallel GitHub Actions runners. Ruff runs as an independent concurrent job.
- `scripts/ci/pytest_shards.py` assigns tests deterministically with longest-processing-time-first placement.
- `.github/ci/test_durations.json` stores per-test durations measured by the eight shards in GitHub Actions run [50978506979](https://github.com/heyronith/routerinterp/actions/runs/50978506979). The first sharded run used averages from local historical JUnit reports. Those local timings did not represent GitHub runner timings for five R4 acceptance tests, which each took about 6–7 minutes on CI, so the balancing data was replaced with the CI measurements.
- Tests from one file remain together in their original collection order. A file whose recorded duration exceeds 480 seconds is divided by test. Only `tests/test_ipr03_r4_acceptance.py` exceeds that threshold, and its five long acceptance tests run on separate shards.
- `.github/actions/setup-cpu/action.yml` keeps the existing Python 3.11 setup, dependency installation commands and pinned tokenizer fetch. It enables the pip dependency cache through `actions/setup-python` and caches `~/.cache/routerinterp` and `~/.cache/huggingface` under the pinned tokenizer revision `f1321d5272a11348d5093ad7ab1d310eb9de2e11`.
- `scripts/ci/verify_shard_coverage.py` collects the complete suite and each shard, and fails if any collected test is missing, duplicated or unexpected.
- The `Full validation` job depends on Ruff, shard coverage and all eight pytest shards. It runs with `if: always()` and fails unless every required job succeeds.
- `.github/workflows/fast-validation.yml` runs Ruff, the shard-coverage check and a deterministic subset of short test files. Its workflow text states that it is early feedback and that full validation remains required at the exact execution SHA before paid production runs and scientific acceptance.
- Both workflows run on pushes to `main` and `engineering/ci-optimization`, on pull requests, and through manual dispatch.

## Shard coverage

The coverage job at `ca800c094c50e130ce6ba84368c713682e2c0ef4` reported:

| Measure | Result |
| --- | --- |
| Collected tests | 1174 |
| Assigned executions | 1174 |
| Unique assigned tests | 1174 |
| Duplicates | 0 |
| Missing | 0 |
| Unexpected | 0 |
| Result | every collected test is assigned to exactly one shard |

Shard test counts: 1, 1, 1, 1, 1, 341, 429 and 399.

The JUnit reports from the eight shards in attempt 2 of run [50982466944](https://github.com/heyronith/routerinterp/actions/runs/50982466944/attempts/2) contain 1174 test cases: 1156 passed and 18 skipped. The successful baseline run [50975801089](https://github.com/heyronith/routerinterp/actions/runs/50975801089) reported 1156 passed and 18 skipped.

Evidence: `artifacts/run4/shard-coverage/shard-coverage.json` and the shard JUnit files under `artifacts/run4/`.

## Runtime

Wall-clock time below is measured from the start of the first job to the end of the last job.

| Run | Workflow | Commit | Result | Wall clock | Runner minutes | Rounded billed minutes | Potential private Linux cost |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| [50922839589](https://github.com/heyronith/routerinterp/actions/runs/50922839589) | Baseline CI | `8c87e72` | success | 36.08 min | 36.08 | 37 | $0.296 |
| [50975801089](https://github.com/heyronith/routerinterp/actions/runs/50975801089) | Baseline CI | `a9e7448` | success | 35.87 min | 35.87 | 36 | $0.288 |
| [50978506979](https://github.com/heyronith/routerinterp/actions/runs/50978506979) | Sharded CI, local durations | `2b9e1b0` | success | 14.73 min | 47.28 | 53 | $0.424 |
| [50980974426](https://github.com/heyronith/routerinterp/actions/runs/50980974426) | Sharded CI, CI durations | `04bf557` | failure | 8.07 min | 44.82 | 50 | $0.400 |
| [50982466944 attempt 1](https://github.com/heyronith/routerinterp/actions/runs/50982466944/attempts/1) | File-grouped sharded CI | `ca800c0` | success | 12.15 min | 50.83 | 56 | $0.448 |
| [50982466944 attempt 2](https://github.com/heyronith/routerinterp/actions/runs/50982466944/attempts/2) | File-grouped sharded CI | `ca800c0` | success | 8.43 min | 46.65 | 54 | $0.432 |
| [50982466959 attempt 1](https://github.com/heyronith/routerinterp/actions/runs/50982466959/attempts/1) | Fast validation | `ca800c0` | success | 1.30 min | 1.30 | 2 | $0.016 |
| [50982466959 attempt 2](https://github.com/heyronith/routerinterp/actions/runs/50982466959/attempts/2) | Fast validation | `ca800c0` | success | 1.52 min | 1.52 | 2 | $0.016 |

Compared with the successful baseline of 35.87 minutes at `a9e7448`:

- Attempt 2 of the final full-validation run took 8.43 minutes, a speedup of 4.3×, and finished below the 10-minute target.
- Attempt 1 of the same commit took 12.15 minutes, a speedup of 3.0×, and exceeded the 10-minute target.
- Fast validation took 1.30 and 1.52 minutes, below its five-minute target.

The repository is public, and standard GitHub-hosted runners are free for public repositories, so the observed GitHub Actions charge is $0. The potential costs use the private-repository Linux rate of $0.008 per minute, with each job rounded up to a whole minute.

Full validation uses more runner minutes than the serial baseline because each parallel job repeats setup and job minutes are rounded separately. Including fast validation adds about 2 billed minutes per push.

## Caching

In attempt 2 of run 50982466944, all 10 jobs that set up the environment reported cache hits for both the pip dependency cache and the pinned Huginn tokenizer cache.

## Failed runs retained as evidence

- Run [50978432677](https://github.com/heyronith/routerinterp/actions/runs/50978432677) at `de4211601b2c01712701fdfcdd9455b7175a1201` failed before any job started because the pytest shard job name referenced the `env` context. Commit `2b9e1b03ee9e5dc9a2040d5dd7f9925213ad3a4f` replaced that reference with the literal shard count.
- Run [50980974426](https://github.com/heyronith/routerinterp/actions/runs/50980974426) at `04bf55785980dea2665fd80c29a833bc3f6ecf70` failed in `Pytest shard 6/8` at `tests/test_itr01_r1.py::test_legacy_path_explicitly_identified`, with `assert 0.0 > 0.0`. That test calls unseeded `torch.randn`. The preceding test in the same file, `test_rmsnorm_kernel_semantics_bf16_fixture`, seeds the torch generator. Per-test sharding had placed those two tests on different shards. Locally, the legacy-path test failed in 3 of 10 isolated runs and passed in 5 of 5 runs of its complete file. The consolidated `Full validation` job failed because that shard failed. Commit `ca800c094c50e130ce6ba84368c713682e2c0ef4` keeps tests from the same file together.

## Unresolved findings

- The full-suite wall-clock target below 10 minutes was met in one of the two successful runs at the final implementation commit. Attempt 1 took 12.15 minutes because `test_at3a_authorized_fresh_run_passes_runtime_gate_for_small_workload` took 660.6 seconds and `test_at3b_fresh_run_does_not_require_resume_authorization` took 599.3 seconds. Each of those tests occupies its own shard, so sharding cannot shorten a run below the duration of its longest individual test plus setup.
- `tests/test_ipr03_r4_acceptance.py` is divided by individual test across shards. Both successful runs at `ca800c0` passed those tests and the remaining tests.
- The optimization remains on `engineering/ci-optimization` and is not on `main`.
