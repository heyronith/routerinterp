"""T010 extraction constants. T010-B-R1 resumes full discovery extraction."""

from __future__ import annotations

from routerinterp.datasets.t009b_r1 import PRIMARY_HASHES
from routerinterp.fidelity.numerical_policy import (
    LOCKED_POLICY,
    PINNED_GPU,
    PINNED_IMAGE_ID,
    PINNED_TORCH_CUDA,
    POLICY_ID,
    SCIENTIFIC_BATCH_SIZE,
    SCIENTIFIC_ROW_INDEX,
)
from routerinterp.models.pins import load_huginn_pins

TASK_ID = "T010"
TASK_LABEL = "T010-B-R1"
T010_A_BASELINE = "32607af924125331b89025ab18fbf09e06437ad8"
T010_A_R1_BASELINE = "d3a9e8e5babff78e77f0a40294aac3a78bf47202"
T010_A_R2_BASELINE = "27f121af8aabbc1e4ed85f47f219d3cc3a43a2c8"
T010_A_R3_BASELINE = "d026e0eee36254889a5f99badafea554f7fb6c4b"
T010_BASELINE = "69dfe4437914d1c4ba8e3dbd4513140cf20c3143"
T010_EXECUTION_COMMIT = "36a70593ea9b8fb107d444d973a11957bd654e47"
T010_R1_BASELINE = "070a0ed51b59178b313fbe15ac1a2e43daf333ac"
T010_R2_BASELINE = "dd217055ca3926253c2fdc03d7b08cd13fa9b6a7"
T010_R2_EXECUTION_COMMIT = "4d1f9309c8b644e10a14af0a08284ca270dc0ff3"
T010_R2_ARCHIVE_COMMIT = "09cbb25b59ab5394b0dd0c3e4a4fc2f55ad701d5"
T010_R3_BASELINE = "09cbb25b59ab5394b0dd0c3e4a4fc2f55ad701d5"
T010_R3_ARCHIVE_COMMIT = "526e20848e1d935da33d30d19393807f3215a33b"
T010_R4_BASELINE = "526e20848e1d935da33d30d19393807f3215a33b"
T010_R4_ARCHIVE_COMMIT = "9593fcbf9546f38886407e1ff42e440951aef125"
T010_R5_BASELINE = "9593fcbf9546f38886407e1ff42e440951aef125"
T010_R5_ARCHIVE_COMMIT = "810f01fe1b4ac332b5af258b8f79a5fed94638ba"
T010_R6_BASELINE = "810f01fe1b4ac332b5af258b8f79a5fed94638ba"
T010_R6_ARCHIVE_COMMIT = "924f0fe7fe19e0ccd9018b3b18bbf54d5e5c5e5d"
T010_R7_ARCHIVE_COMMIT = "cae56dce60ebb18e4cdf1051fbfcaf474dd0ae63"
T010_R8_BASELINE = "cae56dce60ebb18e4cdf1051fbfcaf474dd0ae63"
T010_R8_ARCHIVE_COMMIT = "a3c6a683d94af9c55ab1402b307c7ece729250e1"
T010_B_BASELINE = "a3c6a683d94af9c55ab1402b307c7ece729250e1"
T010_B_ARCHIVE_COMMIT = "a702058328c6b1e47325adbc477249584db101fa"
BASELINE = "a702058328c6b1e47325adbc477249584db101fa"
AUTHORIZED_EXPENDITURE_USD = 7.00
CUMULATIVE_CEILING_USD = 16.00
T010_R1_ADDITIONAL_EXPENDITURE_USD = 0.00
T010_R3_ADDITIONAL_PAID_EXECUTION_AUTHORIZED = False
T010_R4_PAID_EXECUTION_AUTHORIZED = True
T010_R5_PAID_EXECUTION_AUTHORIZED = False
T010_R6_PAID_EXECUTION_AUTHORIZED = True
T010_R7_CPU_INTEGRATION_AUTHORIZED = True
T010_R7_GPU_PAID_EXECUTION_AUTHORIZED = False
T010_R8_PAID_EXECUTION_AUTHORIZED = True
T010_B_PAID_EXECUTION_AUTHORIZED = True
T010_B_R1_PAID_EXECUTION_AUTHORIZED = True
R7_CPU_RUN_ID = "T010-R7-cpu-integration"
LEXICON_REMOTE_PATH = "t010/nrc-vad/NRC-VAD-Lexicon-v2.1.txt"
FAILED_T010_APP_ID = "ap-6QgHwZbZK9Nlpm9n4zxAhA"
FAILED_R4_APP_ID = "ap-dnes2C9ezErxedm2YnXudz"
FAILED_R6_APP_ID = "ap-kyhW5hqIvsQQmbOKYSwY43"
EXECUTE_ENV = "ROUTERINTERP_T010_EXECUTE"
CPU_EXECUTE_ENV = "ROUTERINTERP_T010_R7_CPU_EXECUTE"
PROPOSED_SMOKE_CEILING_USD = 1.00
PROPOSED_FULL_RUN_CEILING_USD = 7.00
SMOKE_RUN_ID = "T010-A-pretrained-extraction-smoke"
R2_SMOKE_RUN_ID = "T010-R2-pretrained-extraction-smoke"
R4_SMOKE_RUN_ID = "T010-R4-pretrained-extraction-smoke"
R6_SMOKE_RUN_ID = "T010-R6-pretrained-extraction-smoke"
R8_SMOKE_RUN_ID = "T010-R8-pretrained-extraction-smoke"
SMOKE_RUN_IDS = frozenset(
    {
        SMOKE_RUN_ID,
        R2_SMOKE_RUN_ID,
        R4_SMOKE_RUN_ID,
        R6_SMOKE_RUN_ID,
        R8_SMOKE_RUN_ID,
    }
)
FULL_RUN_ID = "T010-B-pretrained-extraction-full"
R1_RECOVERY_RUN_ID = "T010-B-R1-pretrained-extraction-resume"
FULL_EXTRACTION_RUN_IDS = frozenset({FULL_RUN_ID, R1_RECOVERY_RUN_ID})
FULL_RUN_DISABLED = False
SMOKE_MAX_RUNTIME_SECONDS = 600.0
SMOKE_AGGREGATE_WATCHDOG_SECONDS = 910.0
FULL_MAX_RUNTIME_SECONDS = 7200.0
FULL_STARTUP_OVERHEAD_SECONDS = 300.0
FULL_STARTUP_TIMEOUT_SECONDS = 300.0
FULL_SCALEDOWN_WINDOW_SECONDS = 10.0
FULL_AGGREGATE_WATCHDOG_SECONDS = 7510.0
MONITOR_OPERATION = "t010_pretrained_extraction_smoke"
SMOKE_STORAGE_GIB_MONTHS = 1.0
FULL_STORAGE_GIB_MONTHS = 1.0
R8_MEASURED_TOKENS_PER_SEC = 36.363159196148175
R8_MEASURED_N_TOKENS = 1012
R8_MEASURED_ELAPSED_SECONDS = 27.830365193
R8_MEASURED_PEAK_GPU_MEMORY_GIB = 16.75359058380127
R8_SMOKE_PRIMARY_IDS = (
    "ep-discovery-anxiety-11ddec92-014925bd0109",
    "ep-discovery-calmness-11ddec92-03c3ccdaea2f",
    "ep-discovery-desperation-11ddec92-0c6f837bacf8",
    "ep-discovery-relaxation-11ddec92-1109482ac003",
)
R8_SMOKE_DENOISING_IDS = (
    "ep-discovery-neutral-11ddec92-506e85b33302",
    "ep-discovery-neutral-11ddec92-54cda25decba",
)
SMOKE_PRIMARY_CATEGORIES = (
    "desperation",
    "relaxation",
    "calmness",
    "anxiety",
)

N_PRIMARY_DISCOVERY = 840
N_DENOISING_NEUTRALS = 120
N_EXTRACT_TOTAL = N_PRIMARY_DISCOVERY + N_DENOISING_NEUTRALS
SMOKE_N_PRIMARY = 4
SMOKE_N_DENOISING = 2

PLANNING_TOKENS_PER_NARRATIVE = 256
HOOKED_TOKENS_PER_SEC = 671.5221812459415
L40S_USD_PER_HOUR = 1.99
OVERHEAD_MULTIPLIER = 4.0
MODEL_DIM = 1536
N_RECURRENCES = 8
N_ACTIVATION_VECTORS_FULL = N_EXTRACT_TOTAL * N_RECURRENCES
N_ACTIVATION_VALUES_FULL = N_ACTIVATION_VECTORS_FULL * MODEL_DIM
END_OF_CORE_PHYSICAL_LAYER = 19
BF16_BYTES = 2
LAST_TOKEN_POLICY = "last_non_truncated_token"
CAPTURE_SITE = "end_of_core_carried_state_before_input_reinjection"

PRIMARY_POOL = "primary"
DENOISING_POOL = "denoising_neutral"

__all__ = [
    "AUTHORIZED_EXPENDITURE_USD",
    "BASELINE",
    "BF16_BYTES",
    "CAPTURE_SITE",
    "DENOISING_POOL",
    "END_OF_CORE_PHYSICAL_LAYER",
    "FULL_AGGREGATE_WATCHDOG_SECONDS",
    "FULL_MAX_RUNTIME_SECONDS",
    "FULL_RUN_DISABLED",
    "FULL_RUN_ID",
    "R1_RECOVERY_RUN_ID",
    "FULL_EXTRACTION_RUN_IDS",
    "FULL_SCALEDOWN_WINDOW_SECONDS",
    "FULL_STARTUP_OVERHEAD_SECONDS",
    "FULL_STARTUP_TIMEOUT_SECONDS",
    "FULL_STORAGE_GIB_MONTHS",
    "N_ACTIVATION_VALUES_FULL",
    "N_ACTIVATION_VECTORS_FULL",
    "R8_MEASURED_ELAPSED_SECONDS",
    "R8_MEASURED_N_TOKENS",
    "R8_MEASURED_PEAK_GPU_MEMORY_GIB",
    "R8_MEASURED_TOKENS_PER_SEC",
    "R8_SMOKE_DENOISING_IDS",
    "R8_SMOKE_PRIMARY_IDS",
    "HOOKED_TOKENS_PER_SEC",
    "L40S_USD_PER_HOUR",
    "LAST_TOKEN_POLICY",
    "LOCKED_POLICY",
    "MODEL_DIM",
    "N_DENOISING_NEUTRALS",
    "N_EXTRACT_TOTAL",
    "N_PRIMARY_DISCOVERY",
    "N_RECURRENCES",
    "OVERHEAD_MULTIPLIER",
    "PINNED_GPU",
    "PINNED_IMAGE_ID",
    "PINNED_TORCH_CUDA",
    "PLANNING_TOKENS_PER_NARRATIVE",
    "POLICY_ID",
    "PRIMARY_HASHES",
    "PRIMARY_POOL",
    "PROPOSED_FULL_RUN_CEILING_USD",
    "PROPOSED_SMOKE_CEILING_USD",
    "SCIENTIFIC_BATCH_SIZE",
    "SCIENTIFIC_ROW_INDEX",
    "MONITOR_OPERATION",
    "SMOKE_AGGREGATE_WATCHDOG_SECONDS",
    "SMOKE_MAX_RUNTIME_SECONDS",
    "SMOKE_N_DENOISING",
    "SMOKE_N_PRIMARY",
    "SMOKE_RUN_ID",
    "R2_SMOKE_RUN_ID",
    "R4_SMOKE_RUN_ID",
    "R6_SMOKE_RUN_ID",
    "R8_SMOKE_RUN_ID",
    "SMOKE_RUN_IDS",
    "SMOKE_STORAGE_GIB_MONTHS",
    "CUMULATIVE_CEILING_USD",
    "T010_R1_BASELINE",
    "T010_R2_BASELINE",
    "T010_R2_EXECUTION_COMMIT",
    "T010_R2_ARCHIVE_COMMIT",
    "T010_R3_BASELINE",
    "T010_R3_ARCHIVE_COMMIT",
    "T010_R4_BASELINE",
    "T010_R4_ARCHIVE_COMMIT",
    "T010_R5_BASELINE",
    "T010_R5_ARCHIVE_COMMIT",
    "T010_R6_BASELINE",
    "T010_R6_ARCHIVE_COMMIT",
    "T010_R7_ARCHIVE_COMMIT",
    "T010_R3_ADDITIONAL_PAID_EXECUTION_AUTHORIZED",
    "T010_R4_PAID_EXECUTION_AUTHORIZED",
    "T010_R5_PAID_EXECUTION_AUTHORIZED",
    "T010_R6_PAID_EXECUTION_AUTHORIZED",
    "T010_R7_CPU_INTEGRATION_AUTHORIZED",
    "T010_R7_GPU_PAID_EXECUTION_AUTHORIZED",
    "T010_R8_PAID_EXECUTION_AUTHORIZED",
    "T010_B_PAID_EXECUTION_AUTHORIZED",
    "T010_B_R1_PAID_EXECUTION_AUTHORIZED",
    "T010_B_BASELINE",
    "T010_B_ARCHIVE_COMMIT",
    "T010_R8_BASELINE",
    "T010_R8_ARCHIVE_COMMIT",
    "R7_CPU_RUN_ID",
    "LEXICON_REMOTE_PATH",
    "T010_A_BASELINE",
    "EXECUTE_ENV",
    "CPU_EXECUTE_ENV",
    "T010_A_R1_BASELINE",
    "T010_A_R2_BASELINE",
    "T010_A_R3_BASELINE",
    "T010_BASELINE",
    "T010_EXECUTION_COMMIT",
    "T010_R1_ADDITIONAL_EXPENDITURE_USD",
    "FAILED_T010_APP_ID",
    "FAILED_R4_APP_ID",
    "FAILED_R6_APP_ID",
    "TASK_ID",
    "TASK_LABEL",
    "locked_extraction_policy",
    "pretrained_pins_record",
]


def pretrained_pins_record() -> dict[str, object]:
    pins = load_huginn_pins()
    return {
        "hub_id": pins.hub_id,
        "hub_revision": pins.hub_revision,
        "checkpoint_id": pins.checkpoint_id,
        "manifest_sha256": pins.manifest_sha256,
        "loop_times": pins.loop_times,
        "model_dim": pins.model_dim,
        "num_layers": pins.num_layers,
        "prelude_layers": pins.huginn_prelude_layers,
        "recurrent_layers": pins.huginn_recurrent_layers,
        "coda_layers": pins.huginn_coda_layers,
    }


def locked_extraction_policy() -> dict[str, object]:
    return {
        "task": TASK_LABEL,
        "authorized_expenditure_usd": AUTHORIZED_EXPENDITURE_USD,
        "policy_id": POLICY_ID,
        "path_id": LOCKED_POLICY.path_id,
        "dtype": LOCKED_POLICY.dtype_name,
        "batch_size": SCIENTIFIC_BATCH_SIZE,
        "row_index": SCIENTIFIC_ROW_INDEX,
        "gpu": PINNED_GPU,
        "torch_cuda_pin": PINNED_TORCH_CUDA,
        "pinned_image_id": PINNED_IMAGE_ID,
        "rmsnorm_affine_gain_mode": LOCKED_POLICY.rmsnorm_affine_gain_mode,
        "attention_backend": LOCKED_POLICY.attention_backend,
        "capture_site": CAPTURE_SITE,
        "physical_layer": END_OF_CORE_PHYSICAL_LAYER,
        "n_recurrences": N_RECURRENCES,
        "last_token_policy": LAST_TOKEN_POLICY,
        "silent_truncation_forbidden": True,
        "discovery_only": True,
        "test_narratives_forbidden": True,
        "validation_narratives_forbidden": True,
        "direction_estimation_forbidden": True,
        "t011_forbidden": True,
        "full_run_disabled": FULL_RUN_DISABLED,
        "full_max_runtime_seconds": FULL_MAX_RUNTIME_SECONDS,
        "full_aggregate_watchdog_seconds": FULL_AGGREGATE_WATCHDOG_SECONDS,
        "smoke_max_runtime_seconds": SMOKE_MAX_RUNTIME_SECONDS,
        "proposed_smoke_ceiling_usd": PROPOSED_SMOKE_CEILING_USD,
        "caller_supplied_lexicon_forbidden_on_pretrained": True,
        "vad_provenance_bound_to_identity": True,
        "execution_config_bound_to_identity": True,
        "smoke_aggregate_watchdog_seconds": SMOKE_AGGREGATE_WATCHDOG_SECONDS,
        "verified_termination_required": True,
        "platform_billing_required_for_measured_cost": True,
        "special_token_policy": "bos_no_eos",
        "inference_mode_required": True,
        "atomic_writes_required": True,
        "identity_bound_resume": True,
        "pins": pretrained_pins_record(),
        "dataset_hashes": PRIMARY_HASHES,
    }
