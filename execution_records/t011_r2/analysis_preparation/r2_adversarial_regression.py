"""T011-R2-D adversarial closeout regression (R2-F1/F2).

Synthetic artifacts only. Isolated ledger. Patches clean-tree requirement so
evidence can be regenerated on a dirty worktree before commit. $0, CPU, no Modal.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

from routerinterp.execution.budget import PreflightError  # noqa: E402
from routerinterp.representations.t011_r2.closeout import write_stage_artifact  # noqa: E402
from routerinterp.representations.t011_r2.command import cmd_closeout  # noqa: E402
from routerinterp.representations.t011_r2.spec import (  # noqa: E402
    EXECUTION_SHA_T011_R2_B,
    N_BOOTSTRAP,
    PROPOSED_SESSION_A,
    PROPOSED_SESSION_B,
)

E = EXECUTION_SHA_T011_R2_B
OTHER = "f" * 40
A, B = PROPOSED_SESSION_A, PROPOSED_SESSION_B


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def base(tmp: Path) -> dict:
    acts = str(tmp / "acts")

    def sess(s: str) -> dict:
        return {
            "dest": f"{acts}/{s}",
            "integrity": {
                "execution_sha": E,
                "binding": {"execution_sha": E, "launch_id": "ap-SYNTH"},
            },
        }

    return {
        "launch": {
            "ok": True,
            "app_id": "ap-SYNTH",
            "run_id": "SYNTH-closeout",
            "launch": {"git_commit_sha": E, "preflight": {"git_commit_sha": E}},
        },
        "monitor": {
            "ok": True,
            "app_id": "ap-SYNTH",
            "status": "completed",
            "verified_termination": True,
            "stop_evidence": {
                "app_id": "ap-SYNTH",
                "state": "STOPPED",
                "verified": True,
            },
        },
        "retrieve": {
            "ok": True,
            "genuine_artifacts": True,
            "synthetic": False,
            "dest_root": acts,
            "sessions": {A: sess(A), B: sess(B)},
        },
        "analyze": {
            "ok": True,
            "synthetic": False,
            "genuine_retrieved_activations": True,
            "n_bootstrap": N_BOOTSTRAP,
            "activations_root": acts,
            "execution_sha": E,
            "unified_decision": "SYNTHETIC_PLACEHOLDER",
        },
        "billing": {
            "source": "synthetic billing export",
            "measured_usd": 0.1,
            "app_id": "ap-SYNTH",
        },
    }


def run_closeout(tmp: Path, arts: dict, billing, seal: bool = True):
    d = tmp / "artifacts"
    d.mkdir(parents=True, exist_ok=True)
    for stage in ("launch", "monitor", "retrieve", "analyze"):
        if stage in arts:
            if seal:
                write_stage_artifact(d, stage, arts[stage])
            else:
                (d / f"{stage}.json").write_text(json.dumps(arts[stage]))
    ledger = tmp / "ledger.json"
    ledger.write_text(json.dumps({"reserved": {}, "consumed": {}}))
    os.environ["ROUTERINTERP_LEDGER"] = str(ledger)
    try:
        out = cmd_closeout(
            artifact_dir=d, billing=billing, require_artifacts=True, append_ledger=True
        )
        return {"accepted": True, "gpu_jobs_executed": out.get("gpu_jobs_executed")}, d
    except (PreflightError, SystemExit) as exc:
        return {"accepted": False, "refusal": str(exc)[:260]}, d


def case(name, mutate=None, billing_mut=None, expect="refuse", post=None):
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        arts = base(tmp)
        if mutate:
            mutate(arts)
        billing = arts.pop("billing")
        if billing_mut is not None:
            billing = billing_mut(billing)
        if post is None:
            res, _ = run_closeout(tmp, arts, billing)
        else:
            res = post(tmp, arts, billing)
    res["expected"] = expect
    res["defect"] = (expect == "refuse") == res["accepted"]
    return name, res


def drop(path):
    def f(a):
        obj = a
        for k in path[:-1]:
            obj = obj[k]
        obj.pop(path[-1], None)

    return f


def setv(path, value):
    def f(a):
        obj = a
        for k in path[:-1]:
            obj = obj[k]
        obj[path[-1]] = value

    return f


def chain(*fs):
    def f(a):
        for g in fs:
            g(a)

    return f


def tamper_after_seal(tmp, arts, billing):
    res, d = run_closeout(tmp, {k: v for k, v in arts.items() if k != "analyze"}, billing)
    write_stage_artifact(d, "analyze", arts["analyze"])
    p = d / "analyze.json"
    p.write_text(p.read_text().replace("SYNTHETIC_PLACEHOLDER", "TAMPERED"))
    return run_closeout(tmp, {}, billing)[0]


def tamper_and_reseal(tmp, arts, billing):
    arts["analyze"]["unified_decision"] = "TAMPERED_AND_RESEALED"
    return run_closeout(tmp, arts, billing)[0]


def main() -> None:
    import routerinterp.representations.t011_r2.command as command_mod

    command_mod.require_verified_git_sha = lambda allow_dirty=False: (E, "clean")

    results = dict(
        [
            case("C00_control_valid", expect="accept"),
            case("C01_analyze_tampered_after_seal", post=tamper_after_seal),
            case(
                "C02_analyze_tampered_and_stage_hashes_resealed_in_same_dir",
                post=tamper_and_reseal,
                expect="accept",
            ),
            case(
                "C03_launch_app_id_only_as_nested_launch_id",
                chain(
                    drop(["launch", "app_id"]),
                    setv(["launch", "launch", "launch_id"], "ap-SYNTH"),
                ),
            ),
            case("C04_launch_ok_false_but_app_id_present", setv(["launch", "ok"], False)),
            case(
                "C05_launch_missing_execution_sha",
                chain(
                    drop(["launch", "launch", "git_commit_sha"]),
                    drop(["launch", "launch", "preflight"]),
                ),
            ),
            case(
                "C06_retrieve_missing_execution_sha",
                chain(
                    *[
                        drop(["retrieve", "sessions", s, "integrity", k])
                        for s in (A, B)
                        for k in ("execution_sha",)
                    ],
                    *[
                        drop(
                            [
                                "retrieve",
                                "sessions",
                                s,
                                "integrity",
                                "binding",
                                "execution_sha",
                            ]
                        )
                        for s in (A, B)
                    ],
                ),
            ),
            case(
                "C07_retrieve_sessions_inconsistent_execution_sha",
                chain(
                    setv(
                        ["retrieve", "sessions", B, "integrity", "execution_sha"],
                        OTHER,
                    ),
                    setv(
                        [
                            "retrieve",
                            "sessions",
                            B,
                            "integrity",
                            "binding",
                            "execution_sha",
                        ],
                        OTHER,
                    ),
                ),
            ),
            case("C08_retrieve_ok_false", setv(["retrieve", "ok"], False)),
            case(
                "C09_retrieve_not_genuine",
                chain(
                    setv(["retrieve", "genuine_artifacts"], False),
                    setv(["retrieve", "synthetic"], True),
                ),
            ),
            case(
                "C10_analyze_synthetic",
                chain(
                    setv(["analyze", "synthetic"], True),
                    setv(["analyze", "genuine_retrieved_activations"], False),
                ),
            ),
            case("C11_analyze_ok_false", setv(["analyze", "ok"], False)),
            case("C12_analyze_missing_n_bootstrap", drop(["analyze", "n_bootstrap"])),
            case("C13_analyze_n_bootstrap_16", setv(["analyze", "n_bootstrap"], 16)),
            case(
                "C14_analyze_execution_sha_mismatch",
                setv(["analyze", "execution_sha"], OTHER),
            ),
            case(
                "C15_monitor_and_stop_evidence_missing_app_id",
                chain(
                    drop(["monitor", "app_id"]),
                    drop(["monitor", "stop_evidence", "app_id"]),
                ),
            ),
            case("C16_monitor_app_id_mismatch", setv(["monitor", "app_id"], "ap-OTHER")),
            case(
                "C17_monitor_not_verified_terminated",
                setv(["monitor", "verified_termination"], False),
            ),
            case(
                "C18_retrieve_launch_id_mismatch",
                setv(
                    ["retrieve", "sessions", A, "integrity", "binding", "launch_id"],
                    "ap-OTHER",
                ),
            ),
            case(
                "C19_analyze_activations_root_mismatch",
                setv(["analyze", "activations_root"], "/elsewhere"),
            ),
            case(
                "C20_analyze_activations_root_missing",
                drop(["analyze", "activations_root"]),
            ),
            case("C21_billing_missing", billing_mut=lambda b: None),
            case("C22_billing_source_empty", billing_mut=lambda b: dict(b, source="")),
            case("C23_billing_negative", billing_mut=lambda b: dict(b, measured_usd=-1)),
            case(
                "C24_billing_infinite", billing_mut=lambda b: dict(b, measured_usd="inf")
            ),
            case(
                "C25_billing_boolean", billing_mut=lambda b: dict(b, measured_usd=True)
            ),
            case(
                "C26_billing_for_different_app",
                billing_mut=lambda b: dict(b, app_id="ap-OTHER"),
            ),
        ]
    )

    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        arts = base(tmp)
        billing = arts.pop("billing")
        d = tmp / "artifacts"
        d.mkdir()
        for s in ("launch", "monitor", "retrieve", "analyze"):
            (d / f"{s}.json").write_text(json.dumps(arts[s]))
        os.environ["ROUTERINTERP_LEDGER"] = str(tmp / "l.json")
        Path(os.environ["ROUTERINTERP_LEDGER"]).write_text(
            '{"reserved":{},"consumed":{}}'
        )
        try:
            cmd_closeout(artifact_dir=d, billing=billing, require_artifacts=True)
            accepted = True
            refusal = None
        except PreflightError as exc:
            accepted = False
            refusal = str(exc)[:200]
        results["C27_no_stage_hashes"] = {
            "accepted": accepted,
            "expected": "refuse",
            "defect": accepted,
            "refusal": refusal,
        }

    # Historical bind + synthetic analyze must refuse.
    pe = REPO / "execution_records/t011_r2/paired_extraction"
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        d = tmp / "artifacts"
        d.mkdir()
        for n in ("launch.json", "monitor.json", "retrieve.json"):
            shutil.copyfile(pe / n, d / n)
        retrieve = json.loads((d / "retrieve.json").read_text())
        synth = {
            "ok": True,
            "synthetic": True,
            "genuine_retrieved_activations": False,
            "n_bootstrap": N_BOOTSTRAP,
            "activations_root": retrieve["dest_root"],
            "execution_sha": E,
            "unified_decision": "SYNTHETIC_PLACEHOLDER",
        }
        write_stage_artifact(d, "analyze", synth)
        bill = dict(
            json.loads((pe / "billing_post_run.json").read_text()),
            source="billing_post_run.json",
        )
        os.environ["ROUTERINTERP_LEDGER"] = str(tmp / "l.json")
        Path(os.environ["ROUTERINTERP_LEDGER"]).write_text(
            json.dumps(
                {
                    "reserved": {},
                    "consumed": {"T011-R2-B-paired-path-c-extraction": 0.238578},
                }
            )
        )
        try:
            cmd_closeout(artifact_dir=d, billing=bill, require_artifacts=True)
            hist_accepted = True
            hist_refusal = None
        except PreflightError as exc:
            hist_accepted = False
            hist_refusal = str(exc)[:200]
        results["D_historical_plus_synthetic_analyze"] = {
            "accepted": hist_accepted,
            "expected": "refuse",
            "defect": hist_accepted,
            "refusal": hist_refusal,
            "530dab1_hashes_match": {
                n: sha(pe / n)
                == json.loads((pe / "artifact_hashes.json").read_text())[n]["sha256"]
                for n in ("launch.json", "monitor.json", "retrieve.json")
            },
        }

    src = (REPO / "src/routerinterp/representations/t011_r2/command.py").read_text()
    main_body = src[src.index("def main(") :]
    results["P1_production_cli_seals_stages"] = {
        "write_stage_artifact_in_main": "write_stage_artifact" in main_body,
        "ok": "write_stage_artifact" in main_body,
    }

    previously_accepted = [
        "C03_launch_app_id_only_as_nested_launch_id",
        "C04_launch_ok_false_but_app_id_present",
        "C05_launch_missing_execution_sha",
        "C06_retrieve_missing_execution_sha",
        "C07_retrieve_sessions_inconsistent_execution_sha",
        "C08_retrieve_ok_false",
        "C09_retrieve_not_genuine",
        "C10_analyze_synthetic",
        "C11_analyze_ok_false",
        "C12_analyze_missing_n_bootstrap",
        "C15_monitor_and_stop_evidence_missing_app_id",
        "C20_analyze_activations_root_missing",
        "C24_billing_infinite",
        "C25_billing_boolean",
        "C26_billing_for_different_app",
    ]
    results["r2_f1_previously_accepted_now_refused"] = {
        k: (not results[k]["accepted"]) for k in previously_accepted
    }
    results["summary_defects"] = sorted(
        k
        for k, v in results.items()
        if isinstance(v, dict) and v.get("defect") is True
    )
    results["all_r2_f1_refused"] = all(
        results["r2_f1_previously_accepted_now_refused"].values()
    )
    print(json.dumps(results, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
