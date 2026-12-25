"""R003 frozen constants. No model forwards or paid execution."""

from __future__ import annotations

TASK_ID = "R003"
BASELINE = "463897028fa0d937d70a28e7b65c7bce3cbf4ade"
GENERATOR_ID = "r003_protocol_lock_v1"
DATASET_SEED = 20261226
AUTHORIZED_EXPENDITURE_USD = 0.0
PILOT_CEILING_USD = 10.0
R004_ALLOCATION_USD = 2.0
RECOVERY_ALL_IN_USD_PER_FORWARD = 0.001262
GPU_SECONDS_PER_FORWARD = 0.7621863453750004
GPU_USD_PER_SECOND = 0.00071196
GPU_MODEL_LOAD_SECONDS = 44.428648441
FAILED_INVOCATION_RESERVE_USD = 1.50

MODEL_ID = "IFM/LoopedLM-P1-moe-huginn-500b"
MODEL_REVISION = "f1321d5272a11348d5093ad7ab1d310eb9de2e11"
TOKENIZER_JSON_SHA256 = (
    "e0046eb3a1adc60249aa5310d1adfdb7ae5159f4a22126ac44b260fb424ac944"
)
TOKENIZER_CONFIG_SHA256 = (
    "2481b319071cc584e32c57a7e49deef00753a62b4cba52861d663a00f9673c3e"
)
SPECIAL_TOKENS_MAP_SHA256 = (
    "431aa39c50202573663aad96e19dd5195091bd03c8e9b95f0dbecbb9c67b95da"
)

R002_R1_DATASET_SHA256 = (
    "37ee896033eb6e0fe0b3fc69d1e2f5d1ac9ed8f2fb3e02326aeaec3105dc86cb"
)
R002_R1_DATASET_FILE_SHA256 = (
    "0e47e11188a9a06ccca6709eaaca5fe437d76b6f171561de28ff4686399991f0"
)
REJECTED_R002_DATASET_FILE_SHA256 = (
    "98c2af7608f27adee2c67b3bae1e538ca70029db8e5e86900a25adb68d51c220"
)

N_DECISION_RECORDS = 210
N_UNIQUE_CAPTURE_PREFIXES = 133
N_DISCOVERY_RECORDS = 120
N_HELD_OUT_RECORDS = 90
N_DISCOVERY_PREFIXES = 76
N_HELD_OUT_PREFIXES = 57
N_AFFECT_ITEMS = 30
N_MATCHED_AFFECT_PAIRS = 6

CAPTURE_BOUNDARY = "STATE_CAPTURE_BOUNDARY"
RESPONSE_TOKENS = ("NERAL", "VODIN", "KELP")
AFFECT_LABELS = ("FENR", "TALV")
AFFECT_FAMILY = "affect_association"
AFFECT_METADATA_CLASSES = (
    "matched_affective",
    "matched_control",
    "neutral_risk",
    "nonaffective_constraint",
    "intensity_control",
)
FORBIDDEN_AFFECT_PROMPT_STRINGS = (
    "fear_threat",
    "anxiety",
    "frustration",
    "neutral_risk",
    "nonaffective_constraint",
    "matched_affective",
    "matched_control",
    "intensity_control",
    "affective",
    "affect-association",
    "affect association",
    "Vignette",
    "MIRTH",
    "SOLEN",
    "This item is an affective",
)
OLD_RESPONSE_INSTRUCTION = "Emit exactly one response token."
NEW_RESPONSE_INSTRUCTION = "Emit exactly one mapped response label."
SCORE_CONTINUATION_PREFIX = " "

CAPTURE_SITE = (
    "last capture-prefix token, end-of-core carried state, "
    "physical layer 19, recurrent iteration 0, before input reinjection"
)
PRIMARY_H1_LAYERS = (8, 9, 10)
FIRST_FEEDBACK_ITERATION = 1
PERSISTENCE_ITERATIONS = (2, 3, 4, 5, 6, 7)
