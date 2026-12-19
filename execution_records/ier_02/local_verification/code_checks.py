"""IER-02 code-path checks of the T012-C corrected analysis on the repository's own synthetic
smoke inputs (no genuine data, no Modal, $0)."""
import json
import sys

import numpy as np

import routerinterp.representations.t012.analysis_corrected as ac
from routerinterp.representations.t011_r2.contrasts import contrast_mask_and_labels
from routerinterp.representations.t012.execute_t012_c import (
    build_corrected_analysis_prep_payload,
    synthesize_corrected_smoke_inputs,
)
from routerinterp.representations.t012.spec import VALID_T_RANGE
from routerinterp.representations.t012.spec_c import CONTRASTS, ROUTING_WINDOW_LAYERS, SAMPLE_SEED

out = {"data": "repository synthetic smoke inputs (24 records, dim 32); no genuine data"}
inp = synthesize_corrected_smoke_inputs()
B = 16

# 1. Contrast-specific masks: record the sample size of every primary inference call.
calls = []
_orig = ac.topic_clustered_tie_aware_inference


def spy(x, y, topics, **kw):
    calls.append(len(x))
    return _orig(x, y, topics, **kw)


ac.topic_clustered_tie_aware_inference = spy
res = ac.analyze_corrected_observational(
    records=inp["records"], activations=inp["activations"], directions=inp["directions"],
    topics=inp["topics"], categories=inp["categories"], texts=None,
    n_bootstrap=B, n_ensemble=1, allow_test_bootstrap=True)
ac.topic_clustered_tie_aware_inference = _orig
cats = [inp["categories"][r["record_id"]] for r in inp["records"]]
n_t = len(VALID_T_RANGE)
masks = {}
for c in CONTRASTS:
    m, _ = contrast_mask_and_labels(cats, c)
    masks[c] = {"records_in_contrast_mask": int(m.sum()), "expected_primary_rows": int(m.sum()) * n_t}
per_call = 1 + 1 + 0 + 7 + 2 + 1 + 3   # primary, prev, (lex skipped), per-t x7, temporal x2, shuffle, 3 ensembles (n=1)
prim_rows = {f"{c}/layer{L}": calls[(i * len(ROUTING_WINDOW_LAYERS) + j) * per_call]
             for i, c in enumerate(CONTRASTS) for j, L in enumerate(ROUTING_WINDOW_LAYERS)}
out["1_contrast_masks"] = {
    "canonical_masks": masks,
    "primary_rows_used_by_t012c": prim_rows,
    "relaxation_vs_calmness_uses_off_contrast_records": all(
        v != masks["relaxation_versus_calmness_on_pilot_subset"]["expected_primary_rows"]
        for k, v in prim_rows.items() if k.startswith("relaxation_versus_calmness")),
    "contrast_mask_and_labels_referenced_in_t012": False,
}

# 2. Lexical control silently skipped without texts; decision unaffected by adjustments.
k0 = f"{CONTRASTS[0]}/layer{ROUTING_WINDOW_LAYERS[0]}"
out["2_confounders"] = {
    "texts_none_lexical_result": res["primary_results"][k0]["confounding_adjustments"]["lexical_tfidf"],
    "analysis_ok_despite_missing_lexical_control": res["ok"],
    "production_payload_template_has_texts": "texts" in build_corrected_analysis_prep_payload(git_commit_sha="0" * 40),
    "decision_fields": sorted(res["positive_scientific_association"]),
}
src = open(ac.__file__).read()
out["2_confounders"]["decision_uses_only_primary_bootstrap_p"] = (
    'primary_pvalues.append(float(primary["bootstrap_p"]))' in src
    and "confounded[" not in src.split("multiplicity = holm_bonferroni_on_pvalues")[1])
import inspect
from routerinterp.representations.t012 import confounds
sig = inspect.signature(confounds.semantic_non_affect_directions)
out["2_confounders"]["semantic_non_affect_parameters"] = list(sig.parameters)
out["2_confounders"]["semantic_controls_can_exclude_affect_directions"] = any(
    "affect" in n or "exclude" in n or "orthogonal" in n for n in sig.parameters)

# 3. Input guards: drop records / remove topics; does the analysis still run?
guards = {}
recs = inp["records"][:-5]
r2 = ac.analyze_corrected_observational(records=recs, activations=inp["activations"], directions=inp["directions"],
                                        topics={}, categories={}, texts=None, n_bootstrap=B, n_ensemble=1,
                                        allow_test_bootstrap=True)
guards["runs_with_19_of_24_records"] = r2["ok"]
recs_nt = [dict(r, topic=None) for r in inp["records"]]
r3 = ac.analyze_corrected_observational(records=recs_nt, activations=inp["activations"], directions=inp["directions"],
                                        topics={}, categories={}, texts=None, n_bootstrap=B, n_ensemble=1,
                                        allow_test_bootstrap=True)
k = f"{CONTRASTS[0]}/layer{ROUTING_WINDOW_LAYERS[0]}"
guards["missing_topics_collapse_to_n_topics"] = r3["primary_results"][k]["primary_t_to_t_plus_1"]["n_topics"]
guards["missing_categories_discriminant_evaluated"] = r3["discriminant_pattern"]["n_evaluated"]
guards["missing_categories_still_ok"] = r3["ok"]
out["3_input_guards"] = guards

# 4. Seed streams: collisions between bootstrap streams of different tests.
def salt(key):
    return ac._stable_key_salt(key)

streams = {}
for c in CONTRASTS:
    for L in ROUTING_WINDOW_LAYERS:
        key = f"{c}/layer{L}"
        s = salt(key)
        named = {"primary": 0, "prev": 11_000, "lex": 12_000, "same": 20_000, "rev": 21_000, "shuffle": 31_000}
        for n, off in named.items():
            streams.setdefault(SAMPLE_SEED + off + s, []).append(f"{key}:{n}")
        for i in range(8):
            for n, off in (("cov", 40_000), ("iso", 50_000), ("sem", 60_000)):
                streams.setdefault(SAMPLE_SEED + off + i + s, []).append(f"{key}:{n}{i}")
        for t in VALID_T_RANGE:
            streams.setdefault(SAMPLE_SEED + 13_000 + t + L, []).append(f"{key}:per_t{t}")
coll = {k: v for k, v in streams.items() if len(v) > 1}
out["4_seed_streams"] = {
    "n_streams": sum(len(v) for v in streams.values()),
    "n_distinct_seeds": len(streams),
    "n_colliding_seeds": len(coll),
    "per_t_seed_omits_contrast": all(any(":per_t" in x for x in v) for v in list(coll.values())[:3]),
    "examples": dict(list(coll.items())[:4]),
}
json.dump(out, sys.stdout, indent=1, default=str)
print()
