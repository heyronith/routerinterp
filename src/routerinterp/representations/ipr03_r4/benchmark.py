"""Bounded CPU and GPU benchmark workloads and remote-runtime inventory."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from routerinterp.execution.budget import PreflightError
from routerinterp.execution.budget_types import repo_root

TASK_LABEL = "IPR-03-R4.2"
DISCOVERY_DIM = 1536
DISCOVERY_RECORDS = 840
GPU_SEQUENCE_LENGTHS = (127, 173, 202)
CPU_PARALLEL_WORKERS = (1, 2, 4)
CPU_BENCHMARK_CEILING_USD = 1.00
GPU_BENCHMARK_CEILING_USD = 1.75
BENCHMARK_ENVELOPE_USD = 3.00
CPU_BENCHMARK_TIMEOUT_SECONDS = 1800.0
GPU_BENCHMARK_TIMEOUT_SECONDS = 1800.0
CPU_CORES = 8.0
CPU_MEMORY_GIB = 32.0
GPU_TYPE = "L40S"
VOLUME_MOUNT = "/models"
OUTPUT_PREFIX = "ipr03_r4_2"

DISCOVERY_TEXT_FILE = Path("execution_records/ipr_03_r4_2/inputs/discovery_texts.json")
DISCOVERY_TEXT_SHA256 = (
    "267ac52c165c1f21db035f161888e2b1cdb9af585fe29ba1584b83fdeaf8aa9a"
)
EVIDENCE_MANIFEST = Path(
    "execution_records/ipr_03_r4_2/inputs/committed_evidence_manifest.json"
)
EVIDENCE_MANIFEST_SHA256 = (
    "f00ebd26aac7a5b66b3a67dd682d9931f9206139cad2c2fe99db13beb17f5fbf"
)
DISCOVERY_EVIDENCE = Path("execution_records/t010_b_r1/artifacts/extraction/primary")
FEATURE_ITERATIONS = (0, 1, 2, 3, 4, 5, 7)
CPU_HOURLY_USD = (CPU_CORES * 0.0000131 + CPU_MEMORY_GIB * 0.00000222) * 3600.0
GPU_HOURLY_USD = (4.0 * 0.0000131 + 48.0 * 0.00000222 + 0.000553) * 3600.0
ROUTING_MANIFEST = Path(
    "execution_records/t012/production/t012_d/prep/routing_activation_manifest.json"
)

REQUIRED_SOURCE_FILES = (
    "src/routerinterp/representations/ipr03_r4/benchmark.py",
    "src/routerinterp/representations/ipr03_r4/engineering_model.py",
    "src/routerinterp/representations/ipr03_r4/lifecycle.py",
    "src/routerinterp/representations/ipr03_r4/integrity.py",
    "src/routerinterp/representations/ipr03_r2/nine_contrast.py",
    "src/routerinterp/representations/ipr03_r2/authorization.py",
    "src/routerinterp/instrumentation/conditions.py",
    "src/routerinterp/runtime/huginn.py",
    "src/routerinterp/models/checkpoint.py",
    "src/routerinterp/fidelity/numerical_policy.py",
    "modal_jobs/ipr03_r4_cpu_benchmark.py",
    "modal_jobs/ipr03_r4_gpu_benchmark.py",
    "configs/model.toml",
    "configs/dataset_qc.toml",
    "pyproject.toml",
)
REQUIRED_DEPENDENCIES = {
    "cpu": ("numpy", "torch"),
    "gpu": ("numpy", "torch", "safetensors"),
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runtime_root() -> Path:
    configured = os.environ.get("ROUTERINTERP_ROOT")
    if configured and (Path(configured) / "src" / "routerinterp").is_dir():
        return Path(configured)
    return repo_root()


def required_inputs(kind: str) -> tuple[str, ...]:
    del kind
    return (
        str(DISCOVERY_TEXT_FILE),
        str(EVIDENCE_MANIFEST),
        str(ROUTING_MANIFEST),
    )


def build_runtime_inventory(kind: str, root: Path | None = None) -> dict[str, Any]:
    root = Path(root or runtime_root())
    files: dict[str, Any] = {}
    missing: list[str] = []
    for rel in (*REQUIRED_SOURCE_FILES, *required_inputs(kind)):
        path = root / rel
        if not path.is_file():
            missing.append(rel)
            continue
        files[rel] = {"sha256": _sha256(path), "bytes": path.stat().st_size}
    evidence_dir = root / DISCOVERY_EVIDENCE
    evidence_files = sorted(evidence_dir.glob("ep-discovery-*.json"))
    if len(evidence_files) != DISCOVERY_RECORDS:
        missing.append(f"{DISCOVERY_EVIDENCE} ({len(evidence_files)} records)")
    evidence_digest = hashlib.sha256()
    for path in evidence_files:
        evidence_digest.update(path.name.encode())
        evidence_digest.update(_sha256(path).encode())
    authentication: dict[str, Any] = {"git_checkout_used": False}
    manifest_path = root / EVIDENCE_MANIFEST
    if manifest_path.is_file():
        manifest_digest = _sha256(manifest_path)
        authentication["evidence_manifest_sha256"] = manifest_digest
        if manifest_digest != EVIDENCE_MANIFEST_SHA256:
            missing.append(f"{EVIDENCE_MANIFEST} (hash mismatch)")
        else:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            mismatched = [
                rel
                for rel, digest in manifest["files"].items()
                if not (root / rel).is_file() or _sha256(root / rel) != digest
            ]
            listed = {Path(rel).name for rel in manifest["files"]}
            unexpected = sorted(
                path.name for path in evidence_files if path.name not in listed
            )
            authentication["evidence_files_verified"] = len(manifest["files"]) - len(
                mismatched
            )
            if mismatched or unexpected or len(manifest["files"]) != DISCOVERY_RECORDS:
                missing.append(
                    f"{DISCOVERY_EVIDENCE} authentication failed: "
                    f"mismatched={mismatched[:5]}, unexpected={unexpected[:5]}"
                )
    text_path = root / DISCOVERY_TEXT_FILE
    if text_path.is_file():
        text_digest = _sha256(text_path)
        authentication["discovery_text_sha256"] = text_digest
        if text_digest != DISCOVERY_TEXT_SHA256:
            missing.append(f"{DISCOVERY_TEXT_FILE} (hash mismatch)")
    dependencies = {}
    for name in REQUIRED_DEPENDENCIES[kind]:
        try:
            module = importlib.import_module(name)
            dependencies[name] = {
                "available": True,
                "version": str(getattr(module, "__version__", "unknown")),
            }
        except Exception as exc:  # noqa: BLE001
            dependencies[name] = {
                "available": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
            missing.append(f"dependency:{name}")
    return {
        "kind": kind,
        "root": str(root),
        "git_checkout_required": False,
        "files": files,
        "discovery_evidence": {
            "path": str(DISCOVERY_EVIDENCE),
            "n_records": len(evidence_files),
            "sha256": evidence_digest.hexdigest(),
        },
        "dependencies": dependencies,
        "authentication": authentication,
        "missing": missing,
        "ok": not missing,
    }


def verify_runtime_inventory(kind: str, root: Path | None = None) -> dict[str, Any]:
    inventory = build_runtime_inventory(kind, root)
    if not inventory["ok"]:
        raise PreflightError(
            f"{kind} benchmark runtime is missing required contents: "
            f"{inventory['missing']}"
        )
    return inventory


def output_path(kind: str, run_id: str) -> str:
    if kind not in {"cpu", "gpu"}:
        raise PreflightError(f"unknown benchmark kind: {kind}")
    raw = str(run_id)
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in raw)
    if not safe:
        raise PreflightError("benchmark run_id is required for a unique output path")
    suffix = hashlib.sha256(raw.encode()).hexdigest()[:12]
    return f"{OUTPUT_PREFIX}/{kind}_benchmark/{safe}-{suffix}"


def write_artifact_seal(directory: Path) -> dict[str, Any]:
    directory = Path(directory)
    hashes = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.name != "artifact_seal.json":
            hashes[str(path.relative_to(directory))] = _sha256(path)
    seal = {
        "generated_by": "benchmark_worker",
        "n_files": len(hashes),
        "sha256": hashes,
    }
    (directory / "artifact_seal.json").write_text(
        json.dumps(seal, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return seal


def verify_artifact_seal(directory: Path) -> dict[str, Any]:
    directory = Path(directory)
    seal_path = directory / "artifact_seal.json"
    if not seal_path.is_file():
        raise PreflightError(
            "retrieved output lacks worker-generated artifact_seal.json"
        )
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if seal.get("generated_by") != "benchmark_worker":
        raise PreflightError("artifact seal was not generated by the benchmark worker")
    expected = seal.get("sha256") or {}
    if not expected:
        raise PreflightError("artifact seal contains no file hashes")
    mismatches = []
    for rel, digest in expected.items():
        path = directory / rel
        if not path.is_file() or _sha256(path) != digest:
            mismatches.append(rel)
    actual = {
        str(path.relative_to(directory))
        for path in directory.rglob("*")
        if path.is_file() and path.name != "artifact_seal.json"
    }
    extra = sorted(actual - set(expected))
    if mismatches or extra:
        raise PreflightError(
            f"retrieved artifacts do not match worker seal: "
            f"mismatches={mismatches}, extra={extra}"
        )
    return {"ok": True, "n_files": len(expected), "seal_verified": True}


def resolve_retrieved_benchmark_directory(
    retrieve_dir: Path,
    *,
    remote_volume_path: str,
) -> dict[str, Any]:
    """Resolve the one directory that contains the worker-generated seal.

    ``modal volume get`` downloads a remote directory into a subdirectory named
    after that remote directory. The download root itself is accepted only when
    it directly contains the worker seal. Exactly one of these locations may
    contain the seal.
    """
    retrieve_dir = Path(retrieve_dir)
    expected_name = Path(str(remote_volume_path).rstrip("/")).name
    if not expected_name or expected_name in {".", ".."}:
        raise PreflightError("remote benchmark output path has no directory name")

    candidates: list[Path] = []
    if (retrieve_dir / "artifact_seal.json").is_file():
        candidates.append(retrieve_dir)
    nested = retrieve_dir / expected_name
    if nested.is_dir() and (nested / "artifact_seal.json").is_file():
        candidates.append(nested)

    unexpected = []
    if retrieve_dir.is_dir():
        for child in sorted(retrieve_dir.iterdir()):
            if (
                child.is_dir()
                and child.name != expected_name
                and (child / "artifact_seal.json").is_file()
            ):
                unexpected.append(child.name)
    if unexpected:
        raise PreflightError(
            "retrieved output contains a worker seal outside the expected "
            f"download directory {expected_name!r}: {unexpected}"
        )
    if not candidates:
        raise PreflightError(
            "retrieved output lacks worker-generated artifact_seal.json in "
            f"the expected download directory {expected_name!r}"
        )
    if len(candidates) != 1:
        raise PreflightError(
            "retrieved output has more than one worker seal location; "
            "refusing ambiguous artifact resolution"
        )
    resolved = candidates[0]
    return {
        "directory": resolved,
        "layout": "download_root"
        if resolved == retrieve_dir
        else "nested_download_directory",
        "expected_nested_directory": expected_name,
        "unique": True,
    }


def verify_retrieved_run_identity(
    directory: Path,
    *,
    kind: str,
    run_id: str,
    remote_volume_path: str,
    execution_git_sha: str | None = None,
) -> dict[str, Any]:
    """Require the retrieved benchmark artifact to identify the launched run."""
    directory = Path(directory)
    expected_kind = kind.removesuffix("_benchmark")
    result_path = directory / "benchmark.json"
    failure_path = directory / "failure.json"
    if result_path.is_file() and failure_path.is_file():
        raise PreflightError(
            "retrieved output contains both benchmark.json and failure.json"
        )
    if result_path.is_file():
        record_path = result_path
    elif failure_path.is_file():
        record_path = failure_path
    else:
        raise PreflightError(
            "retrieved output lacks benchmark.json or failure.json for run identity"
        )
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise PreflightError(f"{record_path.name} must be a JSON object")
    if record.get("run_id") != run_id:
        raise PreflightError(
            f"retrieved run_id {record.get('run_id')!r} != launched run_id {run_id!r}"
        )
    if record_path == result_path:
        if record.get("output_path") != remote_volume_path:
            raise PreflightError(
                f"retrieved output_path {record.get('output_path')!r} != "
                f"expected {remote_volume_path!r}"
            )
    else:
        recorded_kind = record.get("kind")
        if recorded_kind is not None and recorded_kind != expected_kind:
            raise PreflightError(
                f"retrieved failure kind {recorded_kind!r} "
                f"!= expected {expected_kind!r}"
            )
        if "output_path" in record and record.get("output_path") != remote_volume_path:
            raise PreflightError(
                f"retrieved output_path {record.get('output_path')!r} != "
                f"expected {remote_volume_path!r}"
            )
    recorded_sha = record.get("execution_git_sha")
    if (
        execution_git_sha
        and recorded_sha is not None
        and recorded_sha != execution_git_sha
    ):
        raise PreflightError(
            f"retrieved execution_git_sha {recorded_sha!r} != "
            f"launched {execution_git_sha!r}"
        )
    return {
        "ok": True,
        "record": record_path.name,
        "run_id": run_id,
        "output_path": remote_volume_path,
        "execution_git_sha": recorded_sha,
    }


def verify_retrieved_benchmark_artifacts(
    retrieve_dir: Path,
    *,
    kind: str,
    run_id: str,
    remote_volume_path: str,
    execution_git_sha: str | None = None,
) -> dict[str, Any]:
    resolution = resolve_retrieved_benchmark_directory(
        retrieve_dir, remote_volume_path=remote_volume_path
    )
    directory = Path(resolution["directory"])
    seal = verify_artifact_seal(directory)
    identity = verify_retrieved_run_identity(
        directory,
        kind=kind,
        run_id=run_id,
        remote_volume_path=remote_volume_path,
        execution_git_sha=execution_git_sha,
    )
    return {
        **seal,
        "resolved_directory": str(directory),
        "layout": resolution["layout"],
        "expected_nested_directory": resolution["expected_nested_directory"],
        "unique_resolution": True,
        "run_identity": identity,
    }


def load_manifest_authenticated_evidence(root: Path) -> dict[str, dict[str, Any]]:
    """Authenticate discovery evidence against a pinned manifest, without Git."""
    manifest_path = root / EVIDENCE_MANIFEST
    if not manifest_path.is_file():
        raise PreflightError(f"committed evidence manifest missing: {manifest_path}")
    if _sha256(manifest_path) != EVIDENCE_MANIFEST_SHA256:
        raise PreflightError("committed evidence manifest does not match pinned hash")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files") or {}
    if len(files) != DISCOVERY_RECORDS:
        raise PreflightError(
            f"evidence manifest lists {len(files)} records, "
            f"expected {DISCOVERY_RECORDS}"
        )
    present = {
        str(path.relative_to(root))
        for path in (root / DISCOVERY_EVIDENCE).glob("ep-discovery-*.json")
    }
    if present != set(files):
        raise PreflightError("discovery evidence file set differs from the manifest")
    evidence: dict[str, dict[str, Any]] = {}
    for rel, digest in sorted(files.items()):
        raw = (root / rel).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise PreflightError(f"discovery evidence hash mismatch: {rel}")
        record = json.loads(raw)
        if record.get("partition") != "discovery" or record.get("pool") != "primary":
            raise PreflightError(f"evidence record is not primary discovery: {rel}")
        rid = str(record.get("record_id") or "")
        iterations = {}
        for item in (record.get("capture") or {}).get("iterations") or []:
            values = item.get("last_token_values")
            arr = np.asarray(values, dtype=np.float32)
            expected = item.get("last_token_sha256")
            actual = hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
            if expected and actual != expected:
                raise PreflightError(
                    f"activation hash mismatch: {rid} iteration "
                    f"{item.get('recurrent_iteration')}"
                )
            iterations[int(item["recurrent_iteration"])] = {
                "last_token_values": values,
                "last_token_sha256": expected,
            }
        if not rid:
            raise PreflightError(f"discovery evidence has no record_id: {rel}")
        if rid in evidence:
            raise PreflightError(f"duplicate discovery evidence record_id: {rid}")
        evidence[rid] = {
            "path": rel,
            "file_sha256": digest,
            "text_sha256": record.get("text_sha256"),
            "research_category": record.get("research_category"),
            "partition": record.get("partition"),
            "pool": record.get("pool"),
            "topic": record.get("topic_or_scenario_family"),
            "last_token_index": record.get("last_token_index"),
            "token_ids": (record.get("token_metadata") or {}).get("token_ids"),
            "iterations": iterations,
        }
    return evidence


def load_authenticated_discovery(
    root: Path | None = None,
) -> dict[str, Any]:
    """Load discovery records, texts, token ids and activations from image inputs."""
    root = Path(root or runtime_root())
    evidence = load_manifest_authenticated_evidence(root)
    text_path = root / DISCOVERY_TEXT_FILE
    if not text_path.is_file():
        raise PreflightError(f"authenticated discovery text missing: {text_path}")
    if _sha256(text_path) != DISCOVERY_TEXT_SHA256:
        raise PreflightError("discovery text bundle does not match its pinned hash")
    texts: dict[str, str] = {}
    for row in json.loads(text_path.read_text(encoding="utf-8")):
        rid = str(row.get("record_id") or "")
        if row.get("partition") != "discovery":
            raise PreflightError(f"non-discovery text refused: {rid}")
        if rid in evidence:
            texts[rid] = str(row.get("raw_text") or "")
    ids = sorted(evidence)
    records, text_list, topics, lengths, token_batches = [], [], [], [], []
    features = {it: [] for it in FEATURE_ITERATIONS}
    for rid in ids:
        ref = evidence[rid]
        text = texts.get(rid)
        if text is None:
            raise PreflightError(f"discovery text missing for {rid}")
        if hashlib.sha256(text.encode()).hexdigest() != ref["text_sha256"]:
            raise PreflightError(f"discovery text hash mismatch for {rid}")
        records.append(
            {
                "record_id": rid,
                "research_category": ref["research_category"],
                "topic": ref["topic"],
                "partition": "discovery",
                "session": "discovery",
            }
        )
        text_list.append(text)
        topics.append(str(ref["topic"]))
        token_ids = [int(x) for x in (ref.get("token_ids") or [])]
        token_batches.append(token_ids)
        lengths.append(len(token_ids))
        for it in features:
            features[it].append(ref["iterations"][it]["last_token_values"])
    return {
        "records": records,
        "texts": text_list,
        "topics": topics,
        "lengths": np.asarray(lengths, dtype=np.float64),
        "token_batches": token_batches,
        "features_by_iter": {
            it: np.asarray(values, dtype=np.float64) for it, values in features.items()
        },
        "n_records": len(ids),
    }


def _contrast_unit(args: tuple[Any, ...]) -> dict[str, Any]:
    contrast, iteration, features, records, texts, topics, lengths, n_boot, n_perm = (
        args
    )
    from routerinterp.representations.ipr03_r2.nine_contrast import run_single_contrast

    started = time.perf_counter()
    result = run_single_contrast(
        contrast=contrast,
        features=features,
        records=records,
        texts=texts,
        topics=topics,
        lengths=lengths,
        n_bootstrap=n_boot,
        n_permutations=n_perm,
    )
    return {
        "contrast": contrast,
        "iteration": iteration,
        "seconds": time.perf_counter() - started,
        "ok": bool(result.get("ok")),
        "scientific_eligibility": result.get("scientific_eligibility"),
    }


def _nested_logistic_unit(args: tuple[Any, ...]) -> dict[str, Any]:
    contrast, iteration, features, records, topics = args
    from routerinterp.representations.ipr03_r2.nine_contrast import (
        contrast_mask,
        shared_outer_folds,
    )
    from routerinterp.representations.t011_r1.nested import nested_logistic

    started = time.perf_counter()
    include, labels = contrast_mask(records, contrast)
    idx = np.where(include)[0]
    top = [topics[i] for i in idx]
    result = nested_logistic(
        labels[idx],
        top,
        features=features[idx],
        folds=shared_outer_folds(top),
    )
    return {
        "contrast": contrast,
        "iteration": iteration,
        "computation": "nested_logistic",
        "n_included": int(idx.size),
        "dim": int(features.shape[1]),
        "seconds": time.perf_counter() - started,
        "ok": bool(np.isfinite(result["oof_scores"]).all()),
        "n_fits": result["solver"]["n_fits"],
        "auroc": result["auroc"],
    }


def _pool_probe(_: int) -> int:
    return 1


def _measure_pool_overhead(workers: int) -> float:
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_pool_probe, range(workers)))
    return time.perf_counter() - started


def benchmark_cpu_workload(
    *,
    n_bootstrap: int,
    n_permutations: int,
    contrasts: tuple[str, ...],
    iterations: tuple[int, ...],
    parallel_workers: tuple[int, ...] = CPU_PARALLEL_WORKERS,
    parallel_iterations: tuple[int, ...] = (0, 1, 2, 3),
    root: Path | None = None,
) -> dict[str, Any]:
    load_started = time.perf_counter()
    data = load_authenticated_discovery(root)
    load_seconds = time.perf_counter() - load_started
    if data["n_records"] != DISCOVERY_RECORDS:
        raise PreflightError("CPU benchmark requires all 840 discovery records")
    for arr in data["features_by_iter"].values():
        if arr.shape != (DISCOVERY_RECORDS, DISCOVERY_DIM):
            raise PreflightError(f"unexpected discovery feature shape {arr.shape}")

    complete_units = [
        (
            contrast,
            it,
            data["features_by_iter"][it],
            data["records"],
            data["texts"],
            data["topics"],
            data["lengths"],
            n_bootstrap,
            n_permutations,
        )
        for contrast in contrasts
        for it in iterations
    ]
    complete_started = time.perf_counter()
    complete_results = [_contrast_unit(unit) for unit in complete_units]
    complete_seconds = time.perf_counter() - complete_started

    parallel_units = [
        (
            contrasts[0],
            it,
            data["features_by_iter"][it],
            data["records"],
            data["topics"],
        )
        for it in parallel_iterations
    ]
    measurements = []
    for workers in parallel_workers:
        overhead = 0.0 if workers == 1 else _measure_pool_overhead(workers)
        started = time.perf_counter()
        if workers == 1:
            outputs = [_nested_logistic_unit(unit) for unit in parallel_units]
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                outputs = list(pool.map(_nested_logistic_unit, parallel_units))
        wall = time.perf_counter() - started
        compute = sum(float(item["seconds"]) for item in outputs)
        measurements.append(
            {
                "workers": workers,
                "wall_seconds": wall,
                "summed_unit_seconds": compute,
                "units_per_second": len(parallel_units) / wall if wall > 0 else 0.0,
                "n_units": len(parallel_units),
                "process_pool_startup_overhead_seconds": overhead,
                "unit_results": outputs,
            }
        )
    serial = next(item for item in measurements if item["workers"] == 1)
    for item in measurements:
        item["measured_speedup_vs_serial"] = (
            serial["wall_seconds"] / item["wall_seconds"]
            if item["wall_seconds"] > 0
            else 0.0
        )
        item["linear_scaling_assumed"] = False
    return {
        "ok": all(result["ok"] for result in complete_results)
        and all(
            result["ok"] for item in measurements for result in item["unit_results"]
        ),
        "workload": "nested_contrast_analysis",
        "input_source": "authenticated_committed_discovery",
        "n_records": data["n_records"],
        "dim": DISCOVERY_DIM,
        "n_bootstrap": n_bootstrap,
        "n_permutations": n_permutations,
        "contrasts": list(contrasts),
        "iterations": list(iterations),
        "input_load_overhead_seconds": load_seconds,
        "complete_nested_contrast": {
            "wall_seconds": complete_seconds,
            "n_units": len(complete_units),
            "unit_results": complete_results,
        },
        "parallel_unit_computation": "nested_logistic",
        "parallel_iterations": list(parallel_iterations),
        "parallel_throughput": measurements,
        "includes": [
            "nested_logistic",
            "tfidf",
            "bag_of_words",
            "residualized_direction",
            "paired_bootstrap",
            "permutations",
            "length_sensitivity",
        ],
    }


def benchmark_gpu_workload(
    model: Any,
    *,
    token_batches: list[list[int]],
    sequence_lengths: tuple[int, ...] = GPU_SEQUENCE_LENGTHS,
    n_packs_per_length: int = 2,
) -> dict[str, Any]:
    load_note_started = time.perf_counter()
    dim = int(model.cfg.model_dim)
    direction = np.zeros(dim, dtype=np.float64)
    direction[0] = 1.0
    setup_seconds = time.perf_counter() - load_note_started
    rows = []
    for length in sequence_lengths:
        exact = [tokens for tokens in token_batches if len(tokens) == length]
        candidates = exact or [
            tokens for tokens in token_batches if len(tokens) >= length
        ]
        if not candidates:
            raise PreflightError(
                f"no authenticated discovery prompt has sequence length >= {length}"
            )
        tokens = candidates[0][:length]
        before = int(model.n_condition_forwards)
        started = time.perf_counter()
        for i in range(n_packs_per_length):
            model.run_abcd_pack(
                tokens=tokens,
                direction=direction,
                dose=0.5,
                prompt_index=i,
                story_token_index=length - 1,
            )
        elapsed = time.perf_counter() - started
        forwards = int(model.n_condition_forwards) - before
        rows.append(
            {
                "sequence_length": length,
                "n_packs": n_packs_per_length,
                "n_condition_forwards": forwards,
                "wall_seconds": elapsed,
                "measured_seconds_per_forward": elapsed / max(forwards, 1),
                "token_policy": "last_story_token",
                "exact_length_source": bool(exact),
            }
        )
    return {
        "ok": True,
        "workload": "path_c_abcd_packs",
        "setup_overhead_seconds": setup_seconds,
        "sequence_lengths": rows,
        "input_source": "authenticated_committed_discovery_token_ids",
    }


def local_execution_git_sha() -> str | None:
    """Read the launcher checkout SHA for run provenance."""
    import subprocess

    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root(),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return sha or None


def memory_consumption(*, include_gpu: bool = False) -> dict[str, Any]:
    """Record peak process memory. Linux reports ru_maxrss in KiB."""
    import platform
    import resource

    scale = 1 if platform.system() == "Darwin" else 1024
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
    children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * scale
    result: dict[str, Any] = {
        "platform": platform.system(),
        "process_peak_rss_bytes": int(own),
        "largest_child_peak_rss_bytes": int(children),
        "child_peak_is_maximum_of_children": True,
    }
    try:
        import psutil

        process = psutil.Process()
        current = process.memory_info().rss
        child_current = sum(
            child.memory_info().rss for child in process.children(recursive=True)
        )
        result["process_current_rss_bytes"] = int(current)
        result["children_current_rss_bytes"] = int(child_current)
    except Exception as exc:  # noqa: BLE001
        result["current_rss_error"] = f"{type(exc).__name__}: {exc}"
    if include_gpu:
        try:
            import torch

            if torch.cuda.is_available():
                result["cuda_device"] = torch.cuda.get_device_name(0)
                result["cuda_peak_allocated_bytes"] = int(
                    torch.cuda.max_memory_allocated()
                )
                result["cuda_peak_reserved_bytes"] = int(
                    torch.cuda.max_memory_reserved()
                )
            else:
                result["cuda_available"] = False
        except Exception as exc:  # noqa: BLE001
            result["cuda_memory_error"] = f"{type(exc).__name__}: {exc}"
    return result


def persist_benchmark_output(
    *,
    kind: str,
    run_id: str,
    result: dict[str, Any],
    inventory: dict[str, Any],
    volume_mount: str = VOLUME_MOUNT,
) -> dict[str, Any]:
    remote = output_path(kind, run_id)
    directory = Path(volume_mount) / remote
    if directory.exists() and any(directory.iterdir()):
        raise PreflightError(f"benchmark output path already contains files: {remote}")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "benchmark.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    (directory / "runtime_inventory.json").write_text(
        json.dumps(inventory, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    seal = write_artifact_seal(directory)
    try:
        import modal

        modal.Volume.from_name("routerinterp-models").commit()
    except Exception:  # noqa: BLE001
        pass
    return {
        "output_path": remote,
        "artifact_seal": seal,
        "artifacts": ["benchmark.json", "runtime_inventory.json", "artifact_seal.json"],
    }


def persist_benchmark_failure(
    *,
    kind: str,
    run_id: str,
    exc: BaseException,
    volume_mount: str = VOLUME_MOUNT,
) -> dict[str, Any]:
    import traceback

    remote = output_path(kind, run_id)
    directory = Path(volume_mount) / remote
    if directory.exists() and any(directory.iterdir()):
        return {"output_path": remote, "written": False, "reason": "path_not_empty"}
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "failure.json").write_text(
        json.dumps(
            {
                "ok": False,
                "status": "failed",
                "kind": kind,
                "run_id": run_id,
                "error": {"type": type(exc).__name__, "message": str(exc)},
                "traceback": "".join(
                    traceback.format_exception(type(exc), exc, exc.__traceback__)
                ),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    seal = write_artifact_seal(directory)
    try:
        import modal

        modal.Volume.from_name("routerinterp-models").commit()
    except Exception:  # noqa: BLE001
        pass
    return {"output_path": remote, "written": True, "artifact_seal": seal}
