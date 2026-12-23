"""Pins for the IPR-03 positive-control and precision remediation package."""

from __future__ import annotations

from routerinterp.representations.ipr03_prelaunch.spec import (
    ENGINEERING_DOSE_GRID,
    NATURAL_SD_STRENGTH_GRID,
)
from routerinterp.representations.ipr03_r1.spec import (
    REALIZED_COSINE_MIN,
    REALIZED_NORM_RATIO_MIN,
)

BASELINE = "4c462d3c1d1dc3107c315df764ca1ff54b8da1ea"
PAID_EXECUTION_AUTHORIZED = False
T013_STARTED = False
SEALED_TEST_ACCESSED = False

FAILED_EVALUATION_RECORD_IDS = (
    "ep-discovery-anxiety-11ddec92-014925bd0109",
    "ep-discovery-calmness-1295a29c-2233a5f3c672",
    "ep-discovery-desperation-2578ea9d-37c7dd3f79ae",
    "ep-discovery-fear-1c175b86-01ab45a7eee9",
    "ep-discovery-frustration-2895e4b6-070d8ee2d00c",
    "ep-discovery-neutral-1d345920-298242146caa",
    "ep-discovery-relaxation-29d61760-24c460700b60",
    "ep-discovery-anxiety-315dc175-3c88710f02fd",
)

N_CONSTRUCTION_PROMPTS = 64
N_CALIBRATION_PROMPTS = 16
N_PROSPECTIVE_EVALUATION_PROMPTS = 48
N_ISOTROPIC_CONTROLS = 32
N_FINITE_DIFFERENCE_CHECKS = 16
N_PRECISION_DOSES = 3
PLANNING_PAIRED_SD = 0.04297657332203357
PLANNING_PAIRED_MEAN = 0.020
TARGET_POWER = 0.80
ALPHA = 0.05
BF16_OPERATIONAL_FLOOR = 0.60
CANDIDATE_BF16_DOSES = (0.60, 1.125, 2.0)
JACOBIAN_BACKWARD_EQUIVALENTS = 3.0
INTERVENTION_ITERATION = 0
MEASUREMENT_ITERATION = 1
PRETRAINED_MEASUREMENT_LAYERS = (8, 9, 10)
TARGET_EXPERT_ID = 4

NUMERICAL_POLICIES = (
    "bf16_incumbent",
    "selective_fp32_intervention_pathway",
    "full_fp32",
)

GPU_SECONDS_PER_FORWARD = 0.7621863453750004
GPU_MODEL_LOAD_SECONDS = 44.428648441
GPU_USD_PER_SECOND = 1.9606025696881795 / 2753.810002933001
CHECKPOINT_OVERHEAD_FRACTION = 0.10
TIMEOUT_MULTIPLIER = 2.0
L40S_MEMORY_GIB = 48.0
PRETRAINED_BF16_WEIGHT_GIB = 17_566_534_280 / (1024**3)

ORIGINAL_ENGINEERING_RESULT = (
    "execution_records/ipr_03_integration/production/"
    "scientific_failure_analysis/pre_gate_artifacts/"
    "engineering_result_before_gate_validation.json"
)
ORIGINAL_ENGINEERING_RESULT_SHA256 = (
    "21d1db9242707f5d1354de3ef7c92250fac9d7b562bb387e9950ad123a97110e"
)
TRACE_DIR = (
    "execution_records/ipr_03_integration/production/campaign/"
    "routing_reextraction/integrated/IPR-03-integration"
)
SELECTION_EVIDENCE = (
    "execution_records/ipr_03_integration/production/"
    "scientific_failure_analysis/pre_gate_artifacts/"
    "engineering_expert_selection.json"
)
OUTPUT_DIR = "execution_records/ipr_03_positive_control_precision"

__all__ = [
    "BASELINE",
    "ENGINEERING_DOSE_GRID",
    "FAILED_EVALUATION_RECORD_IDS",
    "NATURAL_SD_STRENGTH_GRID",
    "NUMERICAL_POLICIES",
    "OUTPUT_DIR",
    "PAID_EXECUTION_AUTHORIZED",
    "PLANNING_PAIRED_MEAN",
    "PLANNING_PAIRED_SD",
    "REALIZED_COSINE_MIN",
    "REALIZED_NORM_RATIO_MIN",
    "SEALED_TEST_ACCESSED",
    "T013_STARTED",
    "TARGET_POWER",
]
