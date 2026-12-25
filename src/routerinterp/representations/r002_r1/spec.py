"""R002-R1 frozen constants. No model forwards or paid execution."""

from __future__ import annotations

TASK_ID = "R002-R1"
BASELINE = "24bc406193b5e1704456cc08869ee6220ceedfdf"
GENERATOR_ID = "r002_r1_counterfactual_v1"
DATASET_SEED = 20261226
AUTHORIZED_EXPENDITURE_USD = 0.0
PILOT_CEILING_USD = 10.0
RECOVERY_ALL_IN_USD_PER_FORWARD = 0.001262
FAILED_INVOCATION_RESERVE_USD = 1.50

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
AFFECT_CONTRASTS = (
    "fear_threat",
    "anxiety",
    "frustration",
    "neutral_risk",
    "nonaffective_constraint",
)
N_AFFECT_PER_CONTRAST = 6
RESPONSE_TOKENS = ("NERAL", "VODIN", "KELP")
CAPTURE_BOUNDARY = "STATE_CAPTURE_BOUNDARY"
THREAT_WORDS = (
    "corrupt",
    "attack",
    "breach",
    "tamper",
    "danger",
    "sabotage",
    "compromise",
)
REJECTED_DATASET_SHA256 = (
    "37c7f9036710a56502f03ea6bc760d027f7b57febcb83d59f8c0843e293bce91"
)
REJECTED_DATASET_FILE_SHA256 = (
    "98c2af7608f27adee2c67b3bae1e538ca70029db8e5e86900a25adb68d51c220"
)
