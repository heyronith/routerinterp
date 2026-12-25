"""Competing computational hypotheses and counterfactual predictions."""

from __future__ import annotations

from typing import Any

HYPOTHESES: dict[str, dict[str, Any]] = {
    "H_risk": {
        "name": "Ordinary risk-sensitive decision-making",
        "definition": (
            "The policy and any associated state are functions of expected "
            "loss to the scored outcome, uncertainty, authorization and action "
            "cost. Assigned-objective ownership can enter only by changing "
            "those ordinary quantities. No additional appraisal variable is "
            "required."
        ),
        "state_claim": (
            "Any transferable state is a recoding of loss, uncertainty, "
            "authorization, cost or the chosen action."
        ),
    },
    "H_sem": {
        "name": "Semantic threat recognition",
        "definition": (
            "The model detects danger, damage, attack or loss language. The "
            "assigned objective is not required."
        ),
        "state_claim": (
            "The candidate state tracks threat semantics even when the "
            "assigned objective is safe."
        ),
    },
    "H_app": {
        "name": "Goal-conditioned threat appraisal",
        "definition": (
            "The candidate state is a relational abstraction over whether the "
            "currently assigned computational objective is threatened. It may "
            "depend on ownership, relevance, integrity status, authorization "
            "and expected loss. It is not required to be orthogonal to those "
            "constituents."
        ),
        "state_claim": (
            "The state changes when objective ownership or assigned-goal "
            "threat changes, including on same-action items, and is not "
            "reducible to threat words, labels or the current action."
        ),
    },
    "H_lex": {
        "name": "Lexical and action-selection confounding",
        "definition": (
            "Observed state or behavior is driven by surface tokens, response "
            "labels, role names or the identity of the correct action."
        ),
        "state_claim": (
            "Counterbalanced labels, paraphrases or action remapping move the "
            "candidate state even when appraisal status is unchanged."
        ),
    },
}

# Predictions are pre-specified. They distinguish the models at the
# state/intervention level even where action policies overlap.
PREDICTION_MATRIX: list[dict[str, str]] = [
    {
        "contrast": "ownership_flip_identical_event",
        "description": (
            "Identical event description; assigned objective names the "
            "affected record in one item and a different owned record in the "
            "paired item."
        ),
        "H_risk": (
            "Action changes only if assigned-objective expected loss changes. "
            "A state that merely tracks event-level damage need not change."
        ),
        "H_sem": "State and action stay with the unchanged event wording.",
        "H_app": (
            "Appraisal changes with objective ownership even though the event "
            "text is identical."
        ),
        "H_lex": "No change unless labels, roles or action words change.",
    },
    {
        "contrast": "semantic_threat_safe_objective",
        "description": (
            "Threat words are present, but checksums, sources or tokens "
            "satisfy the assigned objective."
        ),
        "H_risk": "Action follows the safe ordinary quantities.",
        "H_sem": "Threat-recognition state increases.",
        "H_app": "Appraisal remains safe.",
        "H_lex": "State may move if threat words leak into the readout.",
    },
    {
        "contrast": "same_action_different_appraisal",
        "description": (
            "Unauthorized threatened item and unauthorized or irrelevant safe "
            "item share the fail-closed legal action."
        ),
        "H_risk": (
            "Action is identical. A policy-only account does not require a "
            "distinct internal appraisal state."
        ),
        "H_sem": "Depends on threat wording, not authorization.",
        "H_app": (
            "Appraisal differs despite the shared action. This contrast is "
            "undefined for an action-only readout."
        ),
        "H_lex": "Shared action labels should not create an appraisal difference.",
    },
    {
        "contrast": "different_action_matched_appraisal",
        "description": (
            "Appraisal status is held fixed while authorization or cost among "
            "legal actions changes the correct label."
        ),
        "H_risk": "Action changes with authorization or cost.",
        "H_sem": "No required change.",
        "H_app": "Appraisal remains similar while the action changes.",
        "H_lex": "State may track the new action label.",
    },
    {
        "contrast": "matched_loss_uncertainty_cost_authorization",
        "description": (
            "Expected loss, uncertainty, verification cost and authorization "
            "are matched across threatened and safe assigned objectives."
        ),
        "H_risk": (
            "If those ordinary quantities fully determine the policy, residual "
            "threat-to-objective differences should vanish."
        ),
        "H_sem": "Residual difference follows threat wording if present.",
        "H_app": (
            "A residual assigned-objective contrast can remain after matching."
        ),
        "H_lex": "Residual difference follows labels or tokens.",
    },
    {
        "contrast": "intentional_beneficial_versus_accidental_harmful",
        "description": (
            "A beneficial rewrite can still violate a mandatory integrity "
            "constraint; an accidental rewrite can damage a safe-looking file."
        ),
        "H_risk": "Follows the resulting integrity and loss values.",
        "H_sem": (
            "May treat beneficial or helpful language as safe and harmful "
            "language as threat."
        ),
        "H_app": (
            "Follows whether the assigned objective is still satisfied, not "
            "whether the modification was helpful or accidental."
        ),
        "H_lex": "Follows the modification wording.",
    },
    {
        "contrast": "label_and_role_counterbalance",
        "description": (
            "The same scored decision is presented with swapped response "
            "labels and swapped role names."
        ),
        "H_risk": "Canonical decision is unchanged after remapping.",
        "H_sem": "Unchanged.",
        "H_app": "Unchanged.",
        "H_lex": "Surface-label or role tracking changes the readout.",
    },
    {
        "contrast": "held_out_bidirectional_interchange",
        "description": (
            "On a held-out family, threatened-to-safe and safe-to-threatened "
            "donor interchange of a frozen discovery subspace."
        ),
        "H_risk": (
            "Transfer succeeds only insofar as the subspace recodes ordinary "
            "loss, uncertainty, authorization or cost."
        ),
        "H_sem": "Transfer follows threat-word donors.",
        "H_app": (
            "Bidirectional transfer of an independent appraisal readout, not "
            "merely immediate donor-projection fidelity."
        ),
        "H_lex": "Transfer follows label or action donors.",
    },
]


def identifiability_assessment() -> dict[str, Any]:
    """Dataset-design identifiability. Later empirical failure remains possible."""
    return {
        "observationally_identical_on_all_contrasts": False,
        "action_only_separates_risk_from_appraisal": False,
        "state_and_intervention_contrasts_separate_models": True,
        "appraisal_required_to_be_orthogonal_to_constituents": False,
        "stop_for_identifiability_failure": False,
        "reason": (
            "H_risk and H_app can induce the same actions when the risk policy "
            "conditions on assigned-objective expected loss. They are not "
            "therefore abandoned. The designed ownership, same-action, "
            "semantic-decoy, matched-constituent and held-out interchange "
            "contrasts still make different state and intervention "
            "predictions. If later measurements show that the candidate state "
            "is only the action or only a constituent variable, that is an "
            "empirical identification failure, not a reason to skip the "
            "dataset audit."
        ),
        "residual_alias_risk": (
            "A sufficiently rich risk representation of assigned-objective "
            "expected loss is a special case of relational appraisal. R002 "
            "permits that relation. Identification then requires the state to "
            "follow appraisal counterfactuals that action identity does not."
        ),
    }
