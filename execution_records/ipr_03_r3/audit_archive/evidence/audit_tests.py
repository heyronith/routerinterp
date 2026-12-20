"""Engineering readiness audit of IPR-03-R2 production paths at 4045879.

Local, CPU-only, synthetic inputs, mocks for model/Modal. No Modal calls, no repository writes
(all outputs go to a temporary directory). Each test records what a production-ready path must
do and what the code actually does.
"""
import json
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

REPO = Path(sys.argv[1])
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from routerinterp.execution.budget import PreflightError  # noqa: E402
import routerinterp.representations.ipr03_r2.authorization as auth  # noqa: E402
import routerinterp.representations.ipr03_r2.cpu_worker as cpu_worker  # noqa: E402
import routerinterp.representations.ipr03_r2.gpu_worker as gpu_worker  # noqa: E402
from routerinterp.representations.ipr03_r1 import spec as r1spec  # noqa: E402
from routerinterp.representations.ipr03_r1.contrasts import contrast_mask  # noqa: E402
from routerinterp.representations.ipr03_r1.fn2_lock import build_fn2_lock, write_fn2_lock  # noqa: E402
from routerinterp.representations.ipr03_r1.lexical_controls import build_lexical_control_ensemble  # noqa: E402
from routerinterp.representations.ipr03_r2 import cost_model  # noqa: E402
from routerinterp.representations.ipr03_r2.bf16_realization import realized_bf16_perturbation  # noqa: E402
from routerinterp.representations.ipr03_r2.fn2_ops import (  # noqa: E402
    enforce_fn2_lock, last_token_identity, pattern_specificity_metrics)
from routerinterp.representations.ipr03_r2.nine_contrast import (  # noqa: E402
    freeze_direction_exports, run_nine_contrast_pipeline)
from routerinterp.representations.t011_r1.linear import unit_difference_of_means  # noqa: E402

OUT = {}
TMP = Path(tempfile.mkdtemp(prefix="ipr03r2_audit_"))
CATS = ["desperation", "relaxation", "calmness", "frustration", "anxiety", "fear", "neutral"]


def synth(n_per=8, n_topics=4, dim=24, seed=0):
    rng = np.random.default_rng(seed)
    recs, texts, topics = [], [], []
    for c in CATS:
        for i in range(n_per):
            t = f"topic_{i % n_topics}"
            recs.append({"record_id": f"{c}-{i}", "research_category": c, "topic": t,
                         "session": "discovery", "partition": "discovery"})
            texts.append(f"{c} word{i % 3} story about {t} ends here.")
            topics.append(t)
    feats = rng.normal(size=(len(recs), dim))
    for i, r in enumerate(recs):
        feats[i, CATS.index(r["research_category"]) % dim] += 1.5
    return recs, texts, topics, feats


def expect_raise(fn):
    try:
        fn()
        return {"raised": False}
    except Exception as e:  # noqa: BLE001
        return {"raised": True, "type": type(e).__name__, "message": str(e)[:200]}


recs, texts, topics, feats = synth()
base_payload = {"records": recs, "texts": texts, "topics": topics,
                "features_by_iter": {"0": feats.tolist(), "1": feats.tolist()},
                "n_permutations": 0, "n_bootstrap": 8}

# ---------------------------------------------------------------- CPU self-rejection
cpu_worker.cpu_analysis_permitted = lambda: True          # simulate fully authorized container
cost = cost_model.estimate_cpu_analysis_cost()
OUT["cpu_1_runtime_gate_default_payload"] = {
    "cost_model_projected_wall_seconds": round(cost["projected_wall_seconds"]),
    "cost_model_fraction_of_timeout": round(cost["fraction_of_timeout"], 2),
    "worker": expect_raise(lambda: cpu_worker.cpu_analysis_worker(
        {**base_payload, "output_dir": str(TMP / "cpu1")})),
    "required": "authorized worker completes on valid inputs",
}
OUT["cpu_2_checkpoint_self_rejection_fresh_run"] = {
    "worker": expect_raise(lambda: cpu_worker.cpu_analysis_worker(
        {**base_payload, "output_dir": str(TMP / "cpu2"), "require_runtime_gate": False})),
    "required": "fresh run (no prior chunks) must not demand resume authorization",
}
r3 = cpu_worker.cpu_analysis_worker({**base_payload, "output_dir": str(TMP / "cpu3"),
                                     "require_runtime_gate": False, "resume_authorized": True})
idx = json.loads((TMP / "cpu3" / "directions" / "directions_index.json").read_text())
pipe = json.loads((TMP / "cpu3" / "pipeline.json").read_text())
exported = sorted({k.split("__iter_")[0] for k in idx["directions"]})
cm = pipe["direction_cosine_matrix"]
OUT["cpu_3_completes_only_with_both_bypasses"] = {
    "ok": r3["ok"],
    "contrasts_with_exported_directions": exported,
    "primary_other_affect_directions_exported": [c for c in exported if c.endswith("other_affect") and not c.startswith("fear")],
    "relaxation_versus_calmness_computed": "relaxation_versus_calmness" in pipe["contrasts"],
    "discriminant_family_directions_in_cosine_matrix": sorted(cm.get("matrix", {}).keys()),
    "required_families": list(r1spec.DISCRIMINANT_DIRECTION_FAMILIES),
    "secondary_orthogonal_target": cm.get("secondary_t013_target"),
    "f9_field": pipe.get("f9_lexical_specificity"),
    "relaxation_claim_label": pipe["claim_narrowing"]["relaxation_claim_label"],
    "session_provenance_ok_flag_ignored": pipe["session_provenance"]["ok"] is not None,
    "default_n_bootstrap_when_unset": 200,
    "frozen_t011_r1_n_bootstrap": r1spec.STAT_PINS["n_bootstrap"],
}

# ---------------------------------------------------------------- CPU input integrity
def integrity(p):
    try:
        return cpu_worker.verify_input_integrity(p)["ok"]
    except PreflightError as e:
        return f"refused: {e}"


shuf = list(reversed(texts))
bad_part = [dict(r, partition="test") for r in recs]
nan_feats = feats.copy(); nan_feats[0, 0] = np.nan
dup = recs[:-1] + [recs[0]]
OUT["cpu_4_input_integrity"] = {
    "texts_misaligned_with_records": integrity({**base_payload, "texts": shuf}),
    "records_from_sealed_test_partition": integrity({**base_payload, "records": bad_part}),
    "nan_in_features": integrity({**base_payload, "features_by_iter": {"0": nan_feats.tolist()}}),
    "duplicate_record_ids": integrity({**base_payload, "records": dup}),
    "no_activation_hash_or_manifest_check": "verify_input_integrity checks only presence/lengths",
    "required": "all four refused; inputs bound to committed activation/text manifests",
}
neut = [{"research_category": "neutral"}, {"research_category": "denoising_neutral"},
        {"research_category": "desperation"}]
inc, _ = contrast_mask(neut, "desperation_versus_primary_neutral")
OUT["cpu_5_primary_neutral_contrast_includes_denoising_neutrals"] = bool(inc[1])

# ---------------------------------------------------------------- lexical controls
lab = np.array([1 if r["research_category"] in {"desperation", "relaxation"} else 0 for r in recs])
lex = build_lexical_control_ensemble(features=feats, texts=texts, labels=lab, n_directions=32)
D = np.array([d["direction"] for d in lex["directions"]])
cos = D @ D.T
off = cos[~np.eye(len(D), dtype=bool)]
cls = unit_difference_of_means(feats, lab)
OUT["cpu_6_lexical_controls_tied_scores_silent_random_fallback"] = {
    "note": "repo-style short synthetic texts: TF-IDF class scores tie, median split is all-True, code silently substitutes a random split (see lexical_check_output.json for the tie-free case)",
    "pairwise_cosine_min": round(float(off.min()), 3),
    "pairwise_cosine_median": round(float(np.median(off)), 3),
    "mean_abs_cosine_with_class_direction": round(float(np.mean(np.abs(D @ cls))), 3),
    "production_labels": "1 if category in {desperation, relaxation} else 0 (pooled, opposite valence)",
    "blend": "0.7 * identical TF-IDF-split direction + 0.3 * bootstrap of the class direction",
    "required": ">=32 distinct within-category lexical directions, not collinear with the class direction",
}

# ---------------------------------------------------------------- F-N2 lock & metrics
lock_path = TMP / "lock.json"
write_fn2_lock(lock_path, build_fn2_lock(lexical_ensemble_sha256="b" * 64))
placeholder = enforce_fn2_lock(lock_path)
lk = json.loads(lock_path.read_text()); lk["ac3_2_magnitude_rule"]["minimum_meaningful_effect"]["floor"] = 0.0
lk.pop("lock_sha256")
import hashlib as _h
lk["lock_sha256"] = _h.sha256(json.dumps(lk, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
write_fn2_lock(lock_path, lk)
altered = enforce_fn2_lock(lock_path)
rng = np.random.default_rng(1)
a = rng.normal(size=(3, 25))
same = pattern_specificity_metrics(affect_shift=a, discriminant_shift=a.copy(),
                                   random_shifts=[rng.normal(size=(3, 25)) for _ in range(8)])
OUT["fn2_7_lock_and_metrics"] = {
    "placeholder_lexical_sha_accepted": placeholder["ok"],
    "altered_lock_resealed_accepted": altered["ok"],
    "pinned_lock_hash_in_code": False,
    "affect_identical_to_discriminant__distinct_from_random": same["pattern"]["distinct_from_random"],
    "natural_contrast_used_in_pattern_metric": False,
    "last_token_identity_examples": {
        "rope.": last_token_identity("he pulled the rope."),
        "rope .": last_token_identity("he pulled the rope ."),
    },
    "required": "pinned lock hash; real ensemble hash; pattern metric vs natural contrast; model-token identity",
}

# ---------------------------------------------------------------- authorization propagation
for m in (auth,):
    m.PAID_EXECUTION_AUTHORIZED = True
    m.GPU_ENGINEERING_AUTHORIZED = True
for k in (auth.PAID_EXECUTE_ENV, auth.GPU_ENGINEERING_EXECUTE_ENV):
    os.environ.pop(k, None)
launcher_ok = expect_raise(auth.require_gpu_authorized)
worker_ok = auth.gpu_engineering_permitted()
auth.PAID_EXECUTION_AUTHORIZED = False; auth.GPU_ENGINEERING_AUTHORIZED = False
r1spec.PAID_EXECUTION_AUTHORIZED = True; r1spec.GPU_ENGINEERING_AUTHORIZED = True
r1_only_launcher = expect_raise(auth.require_gpu_authorized)
r1spec.PAID_EXECUTION_AUTHORIZED = False; r1spec.GPU_ENGINEERING_AUTHORIZED = False
src_gpu = (REPO / "modal_jobs/ipr03_r2_gpu_engineering.py").read_text()
src_cpu = (REPO / "modal_jobs/ipr03_r2_cpu_analysis.py").read_text()
OUT["auth_8_propagation"] = {
    "r2_flags_true__launcher_refuses": launcher_ok["raised"],
    "r2_flags_true__worker_permitted_in_container_without_env": worker_ok,
    "r1_flags_only__r2_launcher_refuses": r1_only_launcher["raised"],
    "env_vars_forwarded_to_container": any(s in src_gpu + src_cpu for s in
                                           ("IPR03_R2_PAID_EXECUTE", "PAID_EXECUTE_ENV", "Secret")),
    "spec_kwargs_applied_to_function(max_containers/single_use)": "**" in src_gpu.split("app.function(")[1].split(")(")[0],
    "required": "launch permitted iff the container will also be permitted; one task's authorization cannot launch another's",
}

# ---------------------------------------------------------------- GPU pretrained path
gpu_worker.gpu_engineering_permitted = lambda: True
calls = {"forward": 0}
import torch  # noqa: E402


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.cfg = types.SimpleNamespace(model_dim=64)

    def forward(self, *a, **k):
        calls["forward"] += 1
        raise AssertionError("forward called")


acts = rng.normal(size=(40, 64)); routed = rng.random(40) > 0.5
g = gpu_worker.gpu_engineering_worker({"output_dir": str(TMP / "gpu"), "use_pretrained": True,
                                       "model_path": "/models/x", "model_factory": lambda p: FakeModel(),
                                       "activations": acts.tolist(), "routed_to_expert": routed.tolist(),
                                       "dose": 0.05})
res = g["result"]
big = torch.full((64,), 30.0, dtype=torch.bfloat16)                 # realistic large-magnitude state
dirn = torch.as_tensor(unit_difference_of_means(acts, routed.astype(np.int64)) * 0.05, dtype=torch.float32)
real = realized_bf16_perturbation(big, dirn)
OUT["gpu_9_pretrained_branch"] = {
    "model_forward_calls": calls["forward"],
    "state_perturbed": "torch.zeros(model_dim) (not a model hidden state)",
    "p2f2_on_zero_state": {k: res["p2f2"][k] for k in ("realized_over_requested", "directional_cosine", "accepted_dose")},
    "same_dose_on_realistic_state(|x|=30)": {k: real[k] for k in ("realized_over_requested", "directional_cosine", "accepted_dose")},
    "abcd_expert_mass_when_not_supplied": res["abcd"]["expert_mass"],
    "reinjection_survival_ratio": res["reinjection"]["survival_ratio"],
    "routing_measured": False,
    "model_factory_must_be_in_process_callable": True,
    "required": "Path-C forward passes on >=8 prompts x >=3 doses with measured routing, A-D, reinjection",
}
OUT["gpu_10_synthetic_p2f1_effect_hardcoded"] = {
    "source": "engineering_p2.run_p2f1_synthetic: treat_effect = 0.15 * dose; control_effects = 0.02 * N(0,1)",
    "ci_excludes_0_all_doses": all(r["ci_excludes_0"] for r in
                                   gpu_worker.run_p2f1_synthetic(seed=0)["doses"]),
}
json.dump(OUT, sys.stdout, indent=1, default=str)
print()
