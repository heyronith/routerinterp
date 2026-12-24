"""$0 CPU verification of IPR-03 conditions at 9e8b4d8 (run on a git-archive copy).

Usage: python -I verify_9e8b4d8.py /tmp/rev2
No Modal calls: every launch is replaced by an in-process fake.
"""
import glob
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(sys.argv[1])
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from routerinterp.execution.budget import PreflightError  # noqa: E402
from routerinterp.representations.ipr03_prospective import supervise as sup  # noqa: E402
from routerinterp.representations.ipr03_prospective.costs import (  # noqa: E402
    prospective_cost_estimate,
)
from routerinterp.representations.ipr03_prospective.dominance import (  # noqa: E402
    evaluate_dominance_gate,
)
from routerinterp.representations.ipr03_prospective.preflight import (  # noqa: E402
    evaluate_numerical_preflight,
)
from routerinterp.representations.ipr03_prospective.worker import (  # noqa: E402
    run_preflight_worker,
)
from routerinterp.representations.ipr03_r4.engineering_model import (  # noqa: E402
    InstrumentedTorchFixture,
)

out = {}

# 1. Preflight code on the 16 archived calibration states (code-equivalence check).
A = ROOT / "execution_records/ipr_03_calibration/production/archived_checkpoints"
P = ROOT / (
    "execution_records/ipr_03_calibration/production/retrieved/outputs/"
    "policy_evidence/bf16_incumbent"
)
dj = json.loads((P / "direction.json").read_text())
u = np.asarray(
    dj.get("direction") or dj.get("vector") or dj["unit_direction"], dtype=np.float64
)
states, ids = [], []
for f in sorted(glob.glob(str(A / "chunk_carried_bf16_incumbent_*.json"))):
    s = json.loads(Path(f).read_text())
    states.append(np.asarray(s["state"], dtype=np.float64))
    ids.append(Path(f).stem)
t0 = time.time()
pf = evaluate_numerical_preflight(
    carried_states=states, direction=u, record_ids=ids, require_full_grid=False
)
elapsed = time.time() - t0
rows = pf["rows"]
by_dose = {}
for dose in (0.6, 1.125, 2.0):
    r = [x for x in rows if x["dose"] == dose]
    by_dose[str(dose)] = {
        "min_cosine": min(x["directional_cosine"] for x in r),
        "min_ratio": min(x["realized_over_requested"] for x in r),
        "max_match_rel_error": max(
            x.get("realized_norm_relative_error", 0.0) for x in r
        ),
        "treatment_min_cosine": min(
            x["directional_cosine"] for x in r if x["kind"] == "treatment"
        ),
    }
out["preflight_on_calibration_states"] = {
    "n_states": len(states),
    "dim": int(u.shape[0]),
    "ok": pf["ok"],
    "n_failures": len(pf["failures"]),
    "n_perturbations": pf["n_perturbations"],
    "cpu_seconds": elapsed,
    "cpu_seconds_extrapolated_to_48": elapsed * 48 / len(states),
    "by_dose": by_dose,
}

# 2. A breaching state makes the preflight fail (scaled to norm ~300).
big = states[0] / np.linalg.norm(states[0]) * 300.0
pf_bad = evaluate_numerical_preflight(
    carried_states=[big], direction=u, record_ids=["scaled"], require_full_grid=False
)
out["breaching_state"] = {
    "ok": pf_bad["ok"],
    "n_failures": len(pf_bad["failures"]),
    "first_failure": pf_bad["failures"][:1],
}


# 3. Worker stops before any B-D pack when preflight fails.
class BigStateFixture(InstrumentedTorchFixture):
    def capture_condition_a(self, *, tokens, prompt_index=0):
        got = super().capture_condition_a(tokens=tokens, prompt_index=prompt_index)
        arr = np.asarray(got["carried_state"], dtype=np.float64).reshape(-1)
        got["carried_state"] = (arr / max(np.linalg.norm(arr), 1e-9) * 5000.0).tolist()
        return got

    def run_abcd_pack(self, *a, **k):  # must never be reached by the preflight
        raise AssertionError("B-D pack executed during preflight")


with tempfile.TemporaryDirectory() as tmp:
    model = BigStateFixture(dim=32, seed=0)
    raised = None
    try:
        run_preflight_worker(
            {"stage": "numerical_preflight", "output_dir": f"{tmp}/pf",
             "token_batches": [list(range(8, 16))] * 2},
            fixture_model=model,
            require_paid_authorization=False,
        )
    except PreflightError as exc:
        raised = str(exc)
    mon = json.loads(Path(f"{tmp}/pf/monitor.json").read_text())
    wf = json.loads(Path(f"{tmp}/pf/worker_failure.json").read_text())
    out["worker_preflight_failure"] = {
        "raised": raised,
        "monitor_status": mon.get("status"),
        "intervention_packs_executed": wf.get("intervention_packs_executed"),
        "archive_preserved": Path(f"{tmp}/pf/preflight_archive.json").is_file(),
        "states_preserved": Path(f"{tmp}/pf/carried_states.json").is_file(),
    }


# 4. Supervisor: evaluation never launches after a failed or crashed preflight.
class FakeBackend:
    pass


def run_supervisor(mode):
    calls = []

    def fake_launch(*, payload, output_dir, **_):
        calls.append(payload["stage"])
        if payload["stage"] == "numerical_preflight":
            if mode == "raise":
                raise PreflightError("numerical preflight failed (simulated)")
            d = Path(output_dir) / "retrieved"
            d.mkdir(parents=True, exist_ok=True)
            (d / "result.json").write_text(json.dumps({"ok": mode == "pass"}))
            return {"ok": True}
        raise AssertionError("evaluation launched")

    with tempfile.TemporaryDirectory() as tmp:
        saved = (sup.launch_prospective_campaign, sup.require_prospective_authorized,
                 sup.PAID_EXECUTION_AUTHORIZED, sup.PROSPECTIVE_EVALUATION_AUTHORIZED,
                 sup.ProductionProspectiveBackend)
        sup.launch_prospective_campaign = fake_launch
        sup.require_prospective_authorized = lambda: None
        sup.PAID_EXECUTION_AUTHORIZED = True
        sup.PROSPECTIVE_EVALUATION_AUTHORIZED = True
        sup.ProductionProspectiveBackend = FakeBackend
        err = None
        try:
            sup.supervise_prospective_campaign(root=Path(tmp))
        except (PreflightError, AssertionError) as exc:
            err = f"{type(exc).__name__}: {exc}"
        finally:
            (sup.launch_prospective_campaign, sup.require_prospective_authorized,
             sup.PAID_EXECUTION_AUTHORIZED, sup.PROSPECTIVE_EVALUATION_AUTHORIZED,
             sup.ProductionProspectiveBackend) = saved
    return {"launched_stages": calls, "error": err}


out["supervisor_preflight_not_ok"] = run_supervisor("fail")
out["supervisor_preflight_raises"] = run_supervisor("raise")

# 5. Dominance gate edge cases beyond the repository tests.
rng = np.random.Generator(np.random.PCG64(1))
noise = rng.normal(0, 0.0076, 48)
eff = np.zeros(48)
eff[:6] = 0.08
out["dominance_six_flips_with_control_noise"] = evaluate_dominance_gate(
    treatment_effects=eff.tolist(), paired_differences=(eff - noise).tolist()
)["ok"]
eff5 = np.zeros(48)
eff5[:5] = 0.30
out["dominance_five_large_flips"] = evaluate_dominance_gate(
    treatment_effects=eff5.tolist(), paired_differences=eff5.tolist()
)

# 6. Cost model.
c = prospective_cost_estimate()
out["cost"] = {k: c.get(k) for k in (
    "projected_usd_total", "per_invocation_timeout_reservation_usd",
    "sequential_peak_outstanding_usd", "proposed_ceiling_usd",
    "ceiling_covers_sequential_peak", "n_invocations", "preflight_included_in_ceiling")}
out["cost"]["preflight"] = {k: c["preflight"][k] for k in (
    "projected_wall_seconds", "projected_usd", "n_forward_equivalents",
    "n_numerical_perturbations")}
d5 = out["dominance_five_large_flips"]
out["dominance_five_large_flips"] = {
    "ok": d5["ok"], "loo_ok": d5["leave_one_prompt_out_lower_bound_positive"],
    "n_support": d5["n_supporting_prompts"]}
print(json.dumps(out, indent=1, default=str))
