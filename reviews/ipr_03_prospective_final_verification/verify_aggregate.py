"""Synthetic end-to-end checks of aggregate_evaluation_chunks at 9e8b4d8 ($0, CPU)."""
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402

from routerinterp.representations.ipr03_prospective.aggregate import (  # noqa: E402
    aggregate_evaluation_chunks,
)
from routerinterp.representations.ipr03_prospective.spec import (  # noqa: E402
    FROZEN_DIRECTION_SHA256,
    FROZEN_DOSES,
)


def item(effect, *, accepted=True, repro=True, matched=None):
    out = {
        "conditions": ["A", "B", "C", "D"],
        "expert_mass": {"A": 0.1, "B": 0.1 + effect, "C": 0.1, "D": 0.1 + effect},
        "routing_reproduction": {"ok": repro} if repro is not None else None,
        "realized": {"accepted_dose": accepted},
        "reinjection": {"survival_ratio": 0.8},
    }
    if matched is not None:
        out["matched_on_realized_norm"] = matched
    return out


def chunks(effects_by_dose, *, bad_p2f2=False, no_repro=False, control_effect=0.0):
    out = []
    for c in range(12):
        ids = [f"r{c * 4 + i}" for i in range(4)]
        rows = []
        for dose in FROZEN_DOSES:
            eff = effects_by_dose[dose][c * 4: c * 4 + 4]
            treat = [item(e, accepted=not (bad_p2f2 and c == 0),
                          repro=None if no_repro else True) for e in eff]
            ctrls = [item(control_effect, matched=True) for _ in range(4 * 32)]
            rows.append({
                "dose": dose, "prompt_archive": treat, "control_archive": ctrls,
                "controls_matched_by_prompt": [
                    {"control_effects_B_minus_C": [control_effect] * 32} for _ in ids],
                "prompt_realizations": [], "rejected_realizations": [],
            })
        out.append({"ok": True, "direction_file_sha256": FROZEN_DIRECTION_SHA256,
                    "doses": list(FROZEN_DOSES), "record_ids": ids, "prompt_start": c * 4,
                    "p2f1": {"doses": rows, "n_isotropic_controls": 32}})
    return out


rng = np.random.Generator(np.random.PCG64(7))


def flips(n, size=0.1):
    e = np.zeros(48)
    e[rng.choice(48, n, replace=False)] = size
    return e.tolist()


cases = {
    "pass_12_flips_each_dose": {d: flips(12) for d in FROZEN_DOSES},
    "inconclusive_two_flips_at_low_dose": {0.6: flips(2), 1.125: flips(12), 2.0: flips(12)},
    "scientific_fail_null_low_dose": {0.6: [0.0] * 48, 1.125: flips(12), 2.0: flips(12)},
    "scientific_fail_adverse": {d: (-np.asarray(flips(12))).tolist() for d in FROZEN_DOSES},
}
out = {}
for name, eff in cases.items():
    r = aggregate_evaluation_chunks(chunks(eff))
    out[name] = {"outcome": r["outcome"], "failure_class": r["failure_class"],
                 "summary_keys_ok": all(
                     abs(row["summary"]["mean_reinjection_survival"] - 0.8) < 1e-9
                     and row["summary"]["B_minus_C_equals_B_minus_A"]
                     and "mean_D_minus_A" in row["summary"]
                     and "interaction" in row["summary"]
                     for row in r["p2f1"]["doses"])}
good = {d: flips(12) for d in FROZEN_DOSES}
r = aggregate_evaluation_chunks(chunks(good, bad_p2f2=True))
out["numerical_fail"] = {"outcome": r["outcome"], "failure_class": r["failure_class"]}
r = aggregate_evaluation_chunks(chunks(good, no_repro=True))
out["integrity_fail_missing_routing_reproduction"] = {
    "outcome": r["outcome"], "failure_class": r["failure_class"]}
r = aggregate_evaluation_chunks(chunks(good, bad_p2f2=True))
out["literal_flags_on_failed_run"] = {
    "scientific_gate_validated": r["scientific_gate_validated"],
    "raw_measurements_preserved": r["raw_measurements_preserved"]}
print(json.dumps(out, indent=1))
r = aggregate_evaluation_chunks(chunks(good))
print(json.dumps({k: v for k, v in r["p2f1"]["doses"][0]["summary"].items() if k != "abcd"}, indent=1))
