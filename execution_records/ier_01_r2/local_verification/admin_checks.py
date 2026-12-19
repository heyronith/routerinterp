"""IER-01-R2 administrative checks: frozen protocol, archive seals, expenditure, integrity, authorization.

Reads committed records only (identifiers, hashes, billing). No activation tensors, no analysis output. $0.
Usage: python admin_checks.py <repo checkout at reviewed HEAD>
"""
import collections
import glob
import hashlib
import importlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(sys.argv[1])
sys.path.insert(0, str(REPO / "src"))
HEAD = "405f6dc8aeb157c73d5fdeac1d33fd834a73cb5c"
T = REPO / "execution_records/t011_r2"
PE, CC = T / "paired_extraction", T / "closeout_correction"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git(*a):
    return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout


def spec_at(commit):
    src = git("show", f"{commit}:src/routerinterp/representations/t011_r2/spec.py")
    mod = type(sys)("spec_" + commit)
    exec(compile(src, f"spec@{commit}", "exec"), mod.__dict__)
    return mod


out = {"reviewed_head": git("rev-parse", "HEAD").strip(), "expected_head": HEAD}

# 1. Frozen protocol.
s0, s1, s2 = spec_at("8aa5508"), spec_at("2e335d9"), spec_at(HEAD)
proto = {n: {"unchanged_vs_8aa5508": getattr(s0, n, None) == getattr(s2, n, None),
             "unchanged_vs_2e335d9": getattr(s1, n, None) == getattr(s2, n, None)}
         for n in ("ACCEPTANCE_CRITERIA", "CONTRASTS", "N_ITERATIONS", "PILOT_N_RECORDS", "DIRECTION_MODES", "N_BOOTSTRAP")}
proto["N_BOOTSTRAP_value"] = s2.N_BOOTSTRAP
proto["projection_threshold"] = s2.ACCEPTANCE_CRITERIA["projection_spearman_identical_sample_min"]
changed = {}
for k in sorted(set(s0.AGGREGATION_RULES) | set(s2.AGGREGATION_RULES)):
    a, b = s0.AGGREGATION_RULES.get(k, {}), s2.AGGREGATION_RULES.get(k, {})
    if a != b:
        changed[k] = {"keys_added_or_changed": [x for x in b if a.get(x) != b[x]], "keys_removed": [x for x in a if x not in b]}
proto["AGGREGATION_RULES_changes_vs_8aa5508"] = changed
proto["frozen_json_records_diff_8aa5508_HEAD"] = git("diff", "--stat", "8aa5508", HEAD, "--",
                                                     "execution_records/t011_r2/analysis_spec.json",
                                                     "execution_records/t011_r2/metrics_and_acceptance_criteria.json").strip() or "none"
out["frozen_protocol"] = proto

# 2. Archive seals (history untouched).
seal = json.loads((PE / "artifact_hashes.json").read_text())
files = sorted(str(p.relative_to(PE)) for p in PE.rglob("*") if p.is_file())
out["archive_seals"] = {
    "paired_extraction_sealed_entries_match": {k: sha(PE / k) == v["sha256"] for k, v in seal.items()},
    "paired_extraction_files_not_in_seal": [f for f in files if f not in seal],
    "paired_extraction_diff_530dab1_HEAD": git("diff", "--name-status", "530dab1", HEAD, "--", str(PE.relative_to(REPO))).split("\n")[:-1],
    "closeout_correction_entries_match": {k: sha(CC / k) == v["sha256"] for k, v in json.loads((CC / "artifact_hashes.json").read_text()).items()},
    "stage_hashes_json_in_archive": (PE / "stage_hashes.json").exists(),
}

# 3. Expenditure.
rows = {}
desc = {}
for f in sorted(glob.glob(str(PE / "billing_raw/*.json"))):
    d = json.loads(Path(f).read_text())
    if isinstance(d, list):
        for r in d:
            rows[(r["object_id"], r.get("interval_start"), r["resource"])] = float(r["cost"])
            desc[r["object_id"]] = r["description"]
by = collections.defaultdict(float)
for (o, _, _), c in rows.items():
    by[o] += c
fam = {o: c for o, c in by.items() if any(m in desc[o] for m in ("t011-r1", "t011-r2"))}
r2 = {o: c for o, c in by.items() if "t011-r2" in desc[o]}
sep = json.loads((CC / "expenditure_separation.json").read_text())
orig = json.loads((PE / "ledger_original_preserved.json").read_text())
consumed = sep["authorization_envelopes_usd"]["consumed"]
out["expenditure"] = {
    "recomputed_from_all_archived_billing_raw_incl_post_run": {
        "t011_r2_usd": round(sum(r2.values()), 6), "t011_r2_objects": sorted(r2),
        "t011_family_usd": round(sum(fam.values()), 6), "t011_family_objects": len(fam),
        "all_workspace_unique_usd": round(sum(by.values()), 6), "all_objects": len(by)},
    "recorded_in_expenditure_separation": {
        "t011_r2_usd": sep["t011_r2_attributable_usd"]["already_spent_usd"],
        "t011_family_usd": sep["t011_family_attributable_usd"]["already_spent_usd"],
        "all_workspace_unique_usd": sep["project_lifetime_workspace_unique_usd"]["already_spent_usd"]},
    "billing_post_run_measured_usd": json.loads((PE / "billing_post_run.json").read_text())["measured_usd"],
    "ledger_rows_added_since_preserved_original": {k: v for k, v in consumed.items() if k not in orig["consumed"]},
    "consumed_sum_decomposition": {"original": orig["consumed_usd"], "recorded_sum": sep["authorization_envelopes_usd"]["consumed_sum"],
                                   "difference": round(sep["authorization_envelopes_usd"]["consumed_sum"] - orig["consumed_usd"], 6)},
    "T011-R2-C-test_has_billing_object": False,
    "T011-R2-C-test_referenced_in_repo": [l for l in git("grep", "-n", "T011-R2-C-test", HEAD).split("\n") if l][:6],
    "expenditure_report_billing_inputs": "archived_billing_raw_paths(): ronithworks_2026-12.json, heyronith_2026-12.json only (post_run exports excluded)",
}

# 4. Activation integrity (identifiers only; cross-session hash equality deliberately NOT compared).
ret = json.loads((PE / "retrieve.json").read_text())
ai = json.loads((CC / "activation_integrity.json").read_text())
sess = {}
for sid, s in ret["sessions"].items():
    b = s["integrity"]["binding"]
    sess[sid] = {"n_activation_hashes": len(b["activation_hashes"]), "execution_sha": b["execution_sha"],
                 "extractor_kind": b["extractor_kind"], "launch_id": b.get("launch_id"),
                 "container_id_matches_integrity_record": b["container_id"] == ai["sessions"][sid]["container_id"],
                 "model_init_id_matches_integrity_record": b["model_init_id"] == ai["sessions"][sid]["model_init_id"]}
mon = json.loads((PE / "monitor.json").read_text())
lau = json.loads((PE / "launch.json").read_text())
out["activation_integrity"] = {
    "sessions": sess,
    "distinct_container_ids": len({ret["sessions"][s]["integrity"]["binding"]["container_id"] for s in ret["sessions"]}) == 2,
    "distinct_model_init_ids": len({ret["sessions"][s]["integrity"]["binding"]["model_init_id"] for s in ret["sessions"]}) == 2,
    "integrity_record_ok": ai["ok"], "integrity_record_scientific_statistics_computed": ai["scientific_statistics_computed"],
    "integrity_record_root_is_local_absolute_path": ai["activations_root"].startswith("/Users/"),
    "closeout_correction_provenance_working_tree": json.loads((CC / "provenance.json").read_text())["working_tree"],
    "monitor_verified_termination": mon["verified_termination"], "stop_state": mon["stop_evidence"]["state"],
    "stop_app_id_matches_launch": mon["stop_evidence"]["app_id"] == lau["app_id"],
    "billing_app_id_matches_launch": json.loads((PE / "billing_post_run.json").read_text())["app_id"] == lau["app_id"],
    "cross_session_hash_equality_checked": "no (withheld: would reveal the T011-R2 reproducibility outcome)",
}

# 5. Authorization.
spec = importlib.import_module("routerinterp.representations.t011_r2.spec")
toml = (REPO / "configs/authorizations.toml").read_text().splitlines()
out["authorization"] = {
    "GPU_EXECUTION_AUTHORIZED": spec.GPU_EXECUTION_AUTHORIZED,
    "T011-R2_entries": [{"run_id": l.split('run_id = "')[1].split('"')[0], "disabled": "disabled = true" in l,
                         "status": l.split('status = "')[1].split('"')[0]} for l in toml if 'task_id = "T011-R2' in l],
    "T011-R1_entry_status": [l.split('status = "')[1].split('"')[0] for l in toml if 'task_id = "T011-R1"' in l],
}
json.dump(out, sys.stdout, indent=1, default=str)
print()
