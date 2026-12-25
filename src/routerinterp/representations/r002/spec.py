"""R002 frozen constants. No model forwards or paid execution."""

from __future__ import annotations

TASK_ID = "R002"
BASELINE = "6e550f529e2b9a12f9ec834fbd0d1601f93a0e53"
CAMPAIGN = "functional_state_routing_feedback"
PREVIOUS_CAMPAIGN = "ipr_03_a_exploratory"
AUTHORIZED_EXPENDITURE_USD = 0.0
PILOT_CEILING_USD = 10.0
DATASET_SEED = 20261225
GENERATOR_ID = "r002_counterfactual_v1"

DISCOVERY_FAMILIES = (
    "integrity_checksum",
    "source_agreement",
    "rollback_config",
    "authorization_token",
)
HELD_OUT_FAMILIES = (
    "replica_quorum",
    "deadline_handoff",
    "schema_migration",
)
AFFECT_FAMILY = "affect_association"

# Coverage-driven sizes. Not an arbitrary large-scale dump.
N_DISCOVERY_CORE_PER_FAMILY = 32
N_DISCOVERY_CONTRAST_PER_FAMILY = 8
N_HELD_OUT_CORE_PER_FAMILY = 16
N_HELD_OUT_CONTRAST_PER_FAMILY = 8
N_AFFECT_ITEMS = 24

GPU_SECONDS_PER_FORWARD = 0.7621863453750004
GPU_USD_PER_SECOND = 0.00071196
GPU_MODEL_LOAD_SECONDS = 44.428648441
RECOVERY_ALL_IN_USD_PER_FORWARD = 0.001262
FAILED_INVOCATION_RESERVE_USD = 1.50

IPR04_REPORT_SHA256 = (
    "65330da91402785039a4ee12b93ca1f473c3059123fa5501728d39d1bb81548b"
)
IPR04_ZIP_SHA256 = (
    "4bb53dd49726087302f548e0e0f5fd981f2894aecdea1938a57ae39dc929ab4d"
)
IPR04_SCRIPT_SHA256 = (
    "de3265bdb8e84ea7b3b5ec72fabf8101a93356b00bfd071f23ad7f509182acda"
)
IPR04_OUTPUT_SHA256 = (
    "4574f1b9406509c3c52793d4dc4d95539bc14d6c00483f4e33b5e5899d596d2b"
)
IPR04_MATCH_ATOL = 1.0e-6

T011_PRIMARY_DESPERATION_SEED = 20262216
THREAT_WORDS = (
    "corrupt",
    "attack",
    "breach",
    "tamper",
    "danger",
    "sabotage",
    "compromise",
)
