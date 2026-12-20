"""IPR-03-R3 pins. Paid authorization remains disabled."""

from __future__ import annotations

from routerinterp.representations.ipr03_r1.spec import (
    MISSING_CONTRASTS,
    N_PERMUTATIONS_MIN,
)
from routerinterp.representations.t011_r1.spec import N_BOOTSTRAP, N_PERMUTATIONS

TASK_ID = "IPR-03-R3"
TASK_LABEL = "IPR-03-R3 — Principal Scientist Production Contract"
BASELINE = "40458798517c9cdd65b46ab3504439a27669ed75"
EVIDENCE_DIRNAME = "ipr_03_r3"

PAID_EXECUTION_AUTHORIZED = False
CPU_ANALYSIS_AUTHORIZED = False
GPU_ENGINEERING_AUTHORIZED = False
HARDWARE_BENCHMARK_AUTHORIZED = False
PAID_EXECUTE_ENV = "IPR03_R3_PAID_EXECUTE"
CPU_ANALYSIS_EXECUTE_ENV = "IPR03_R3_CPU_ANALYSIS_EXECUTE"
GPU_ENGINEERING_EXECUTE_ENV = "IPR03_R3_GPU_ENGINEERING_EXECUTE"
BENCHMARK_EXECUTE_ENV = "IPR03_R3_BENCHMARK_EXECUTE"

# Full union of 15 contrast families (B5)
REQUIRED_CONTRASTS = (
    *MISSING_CONTRASTS,
    "desperation_versus_other_affect",
    "relaxation_versus_other_affect",
    "relaxation_versus_calmness",
    "calmness_versus_other_affect",
    "frustration_versus_other_affect",
    "anxiety_versus_other_affect",
)
# fear_versus_other_affect already in MISSING_CONTRASTS

CPU_APP_NAME = "routerinterp-ipr03-r3-cpu-analysis"
GPU_APP_NAME = "routerinterp-ipr03-r3-gpu-engineering"
CPU_CORES = 8.0
CPU_MEMORY_GIB = 32.0
CPU_TIMEOUT_SECONDS = 7200.0
GPU_TYPE = "L40S"
GPU_TIMEOUT_SECONDS = 3600.0
MODAL_VOLUME_NAME = "routerinterp-models"
MODAL_VOLUME_MOUNT = "/models"
BATCH_SIZE = 1

# External methodology-lock digest pin (filled after lock build in execute_prep)
METHODOLOGY_LOCK_EXPECTED_SHA256: str | None = None
ARTIFACT_LOCK_EXPECTED_SHA256: str | None = None

N_BOOTSTRAP_DEFAULT = int(N_BOOTSTRAP)  # 2000
N_PERMUTATIONS_DEFAULT = max(int(N_PERMUTATIONS), int(N_PERMUTATIONS_MIN))
