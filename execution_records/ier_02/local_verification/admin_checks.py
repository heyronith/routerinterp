"""IER-02 administrative checks on committed T012 records (hashes, chronology, billing, visibility).
Reads committed JSON only; no genuine statistics recomputed. $0.
Usage: python admin_checks.py <checkout at 45455d8>"""
import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(sys.argv[1])
P = REPO / "execution_records/t012/production"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git(*a):
    return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout.strip()


def js(p):
    return json.loads(Path(p).read_text())


out = {"head": git("rev-parse", "HEAD")}

# Seals
seals = {}
for rel, base in (("artifact_hashes.json", P), ("t012_c/corrected_analysis_prep/summary.json", P / "t012_c/corrected_analysis_prep")):
    d = js(P / rel)
    entries = d.get("artifact_hashes", d)
    res = {}
    for k, v in entries.items():
        h = v["sha256"] if isinstance(v, dict) else v
        f = base / k
        res[k] = (sha(f) == h) if f.is_file() else "missing"
    seals[rel] = {"n": len(res), "mismatch_or_missing": {k: v for k, v in res.items() if v is not True}}
out["seals"] = seals
out["patched_vs_original"] = {
    "retrieved_analyze_sha": sha(P / "routing_analysis/retrieved/analyze.json"),
    "statistical_results_sha": sha(P / "statistical_results.json"),
    "original_modal_analyze_sha": sha(P / "t012_c/original_modal_analyze/analyze.json"),
    "original_seal_first_commit": git("log", "--diff-filter=A", "--format=%h %cI", "--",
                                      "execution_records/t012/production/t012_c/original_modal_analyze/artifact_seal.json"),
    "retrieve_record_contains_output_hash": "sha256" in json.dumps(js(P / "routing_analysis/monitor_retrieve_billing.json")),
    "integrity_verification_original_holm_rejected_any_layer": js(P / "t012_c/corrected_analysis_prep/integrity_verification.json")["checks"]["original_modal_seal"]["original_holm_rejected_any_layer"],
    "original_file_holm_rejected_any_layer": js(P / "t012_c/original_modal_analyze/analyze.json")["positive_scientific_association"]["holm_rejected_any_layer"],
    "production_REPORT_asserts_positive": '"holm_rejected_any_layer": true' in (P / "REPORT.md").read_text(),
}

# Chronology
la = js(P / "routing_analysis/launch_state.json")
launch = dt.datetime.fromtimestamp(la["launched_at_unix"], dt.UTC)
stop = js(P / "routing_analysis/monitor_retrieve_billing.json")["termination"]["stopped_at"]
versions = {}
for c in git("log", "--format=%h", "--", "execution_records/t012/production/protocol/protocol_archive.json").split():
    v = json.loads(git("show", f"{c}:execution_records/t012/production/protocol/protocol_archive.json"))
    versions[c] = {"recorded_at_utc": v["recorded_at_utc"], "commit_time": git("log", "-1", "--format=%cI", c)}
v_old = json.loads(git("show", "b9457e3:execution_records/t012/production/protocol/protocol_archive.json"))
v_new = js(P / "protocol/protocol_archive.json")
v_old.pop("recorded_at_utc"); v_new.pop("recorded_at_utc")
iv = js(P / "t012_c/corrected_analysis_prep/integrity_verification.json")["checks"]["protocol_chronology"]
out["chronology"] = {
    "analysis_launched_utc": launch.isoformat(), "analysis_stopped_utc": stop,
    "analysis_git_commit": la["git_commit_sha"],
    "protocol_archive_versions": versions,
    "archive_content_identical_except_timestamp": v_old == v_new,
    "committed_archive_recorded_after_analysis_stop": versions[git("log", "-1", "--format=%h", "--", "execution_records/t012/production/protocol/protocol_archive.json")]["recorded_at_utc"] > stop.replace(" ", "T"),
    "t012c_verifier_protocol_timestamp": iv["protocol_recorded_at_utc"],
    "t012c_verifier_timestamp_matches_any_committed_version": iv["protocol_recorded_at_utc"] in [x["recorded_at_utc"] for x in versions.values()],
    "t012c_verifier_analysis_launch_timestamp": iv["analysis_launch_timestamp"],
    "t012c_verifier_ok": iv["ok"],
    "amendment_recorded_utc": js(P / "t012_c/corrected_analysis_prep/amendment/statistical_amendment.json")["recorded_at_utc"],
}

# Billing
mb = js(P / "measured_billing.json")
rows = {r["object_id"]: float(r["cost"]) for r in js(P / "billing_report_raw.json")}
apps = {k: v["app_id"] for k, v in mb["apps"].items()}
launch_apps = {d: js(P / d / "launch_state.json")["app_id"] for d in
               ("routing_extraction", "routing_extraction_attempt1_inference_mode_failure",
                "routing_extraction_attempt2_weight_renorm", "routing_analysis")}
out["billing"] = {
    "every_launch_app_billed": all(a in rows for a in launch_apps.values()),
    "every_billed_t012_app_has_launch_record": all(a in launch_apps.values() for a in apps.values()),
    "recomputed_t012_total": round(sum(rows[a] for a in apps.values()), 6),
    "recorded_total": mb["combined_total_usd"],
    "recomputed_gpu": round(sum(rows[a] for k, a in apps.items() if k.startswith("gpu")), 6),
    "recomputed_cpu": round(sum(rows[a] for k, a in apps.items() if k.startswith("cpu")), 6),
    "excluded_rows": {k: v for k, v in rows.items() if k not in apps.values()},
    "billing_recorded_utc": mb["recorded_at_utc"],
    "billing_interval": "daily (2026-12-19), fetched same day",
    "cpu_app_had_billing_rows_at_retrieve": js(P / "routing_analysis/monitor_retrieve_billing.json")["billing"]["ok"],
    "t012_in_configs_authorizations_toml": "T012" in (REPO / "configs/authorizations.toml").read_text(),
}

# Technical visibility (records only)
es = js(P / "routing_extraction/retrieved/extraction_summary.json")
out["technical_visibility"] = {
    "n_records": es["n_records"], "n_sites": es["n_routing_sites_expected"],
    "activation_coverify": {k: es["activation_hash_coverify"][k] for k in ("n_observed", "n_reference", "n_mismatches", "bitwise_match")},
    "extractor_is_mock": es["extractor_is_mock"],
    "analysis_records_with_24_sites": js(P / "t012_c/original_modal_analyze/analyze.json")["technical_router_visibility"],
    "routing_trace_hash_manifest_in_repo": any("routing.json" in k for k in js(P / "artifact_hashes.json")),
}

# CI chronology for paid-run commits
ci = {}
for c in ("e9abd67", "1a6b232", "8040275", "268d0bd", "4b523e2", "45455d8"):
    full = git("rev-parse", c)
    r = subprocess.run(["gh", "run", "list", "-R", "heyronith/routerinterp", "--commit", full, "--json", "conclusion"],
                       capture_output=True, text=True).stdout.strip()
    ci[c] = json.loads(r) if r else "n/a"
out["ci_by_commit"] = ci
json.dump(out, sys.stdout, indent=1, default=str)
print()
