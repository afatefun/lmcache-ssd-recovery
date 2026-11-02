#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the persisted one-hole/RAID0 three-mode comparison atomically."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from run_matrix import (
    build_server_environment,
    run_batched_ranged_preflight,
    run_pipelined_recovery_preflight,
    run_preflight,
    run_profile_once,
    stop_process_group,
    validate_result,
    wait_for_server,
)
from run_profile import load_requests, write_fault_spec
from summarize_results import format_markdown, summarize_paths

MODES = ("normal", "full_recompute", "two_stage")


def prepare_source_runtime_extensions() -> list[Path]:
    """Expose wheel-built extensions to a PYTHONPATH source checkout."""
    repo_root = Path(__file__).resolve().parents[3]
    source_package = repo_root / "vllm" / "vllm"
    try:
        installed_package = Path(
            importlib.metadata.distribution("vllm").locate_file("vllm")
        ).resolve()
    except importlib.metadata.PackageNotFoundError:
        return []
    if not source_package.is_dir() or installed_package == source_package.resolve():
        return []

    candidates = [
        *(
            (path, source_package / path.name)
            for path in installed_package.glob("*.so")
        ),
        *(
            (path, source_package / "vllm_flash_attn" / path.name)
            for path in (installed_package / "vllm_flash_attn").glob("*.so")
        ),
    ]
    flashmla = installed_package / "third_party/flashmla/flash_mla_interface.py"
    if flashmla.exists():
        candidates.append(
            (
                flashmla,
                source_package / "third_party/flashmla/flash_mla_interface.py",
            )
        )

    created: list[Path] = []
    for source, destination in candidates:
        if destination.exists() or destination.is_symlink():
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(source)
        created.append(destination)
    return created


def cleanup_source_runtime_extensions(paths: list[Path]) -> None:
    for path in paths:
        if path.is_symlink():
            path.unlink()


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text())
    if config.get("schema_version") != 1:
        raise ValueError("unsupported experiment config schema")
    if tuple(config["mode_directories"]) != MODES:
        raise ValueError(f"mode_directories must be ordered as {MODES}")
    if set(config["scenarios"]) != {"one-hole", "raid0"}:
        raise ValueError("config must contain one-hole and raid0 scenarios")
    return config


def build_schedule(config: dict[str, Any]) -> list[tuple[int, str, str, str]]:
    repeats = int(config["workload"]["repeats"])
    scenarios = tuple(config["scenarios"])
    schedule: list[tuple[int, str, str, str]] = []
    for repeat in range(repeats):
        mode_order = MODES[repeat % 3 :] + MODES[: repeat % 3]
        dataset_order = ("leval", "loogle") if repeat % 2 == 0 else ("loogle", "leval")
        scenario_order = scenarios if repeat % 2 == 0 else tuple(reversed(scenarios))
        for dataset in dataset_order:
            for scenario in scenario_order:
                for mode in mode_order:
                    schedule.append((repeat, dataset, scenario, mode))
    return schedule


def server_command(config: dict[str, Any]) -> str:
    server = config["server"]
    connector_extra_config = {
        "kv_hole_recovery_execution": server["kv_hole_recovery_execution"],
        "kv_hole_recovery_group_size": server["kv_hole_recovery_group_size"],
        "kv_hole_recovery_ranged_forward_impl": server[
            "kv_hole_recovery_ranged_forward_impl"
        ],
        "skip_failed_sync_forward": server["skip_failed_sync_forward"],
    }
    if "kv_hole_recovery_pipeline_prefetch_groups" in server:
        connector_extra_config["kv_hole_recovery_pipeline_prefetch_groups"] = server[
            "kv_hole_recovery_pipeline_prefetch_groups"
        ]
    kv_config = json.dumps(
        {
            "kv_connector": server["kv_connector"],
            "kv_role": "kv_both",
            "kv_load_failure_policy": server["kv_load_failure_policy"],
            "kv_connector_extra_config": connector_extra_config,
        },
        separators=(",", ":"),
    )
    values = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        config["model"],
        "--port",
        str(server["port"]),
        "--tensor-parallel-size",
        str(server["tensor_parallel_size"]),
        "--max-model-len",
        str(server["max_model_len"]),
        "--max-num-batched-tokens",
        str(server["max_num_batched_tokens"]),
        "--gpu-memory-utilization",
        str(server["gpu_memory_utilization"]),
    ]
    if server["enforce_eager"]:
        values.append("--enforce-eager")
    if not server["async_scheduling"]:
        values.append("--no-async-scheduling")
    if not server["enable_prefix_caching"]:
        values.append("--no-enable-prefix-caching")
    values.extend(("--kv-transfer-config", kv_config))
    return shlex.join(values)


def _validate_ranged_slices(
    request_id: str,
    expected_holes: list[list[int]],
    slices: list[dict[str, Any]],
    path: Path,
) -> None:
    if not slices:
        raise RuntimeError(f"missing ranged slice for {request_id} in {path}")

    ordered = sorted(
        slices,
        key=lambda value: (value["group_start_index"], value["step_id"]),
    )
    expected_group_start = 0
    total_group_count = int(ordered[0]["total_group_count"])
    execution_ids: set[int] = set()
    executed_ranges: list[tuple[int, int]] = []
    for index, value in enumerate(ordered):
        group_start = int(value["group_start_index"])
        group_end = int(value["group_end_index"])
        if (
            group_start != expected_group_start
            or group_end <= group_start
            or group_end > total_group_count
            or int(value["total_group_count"]) != total_group_count
        ):
            raise RuntimeError(
                f"non-contiguous ranged group progress for {request_id} in {path}"
            )
        execution_id = int(value["execution_id"])
        if execution_id in execution_ids:
            raise RuntimeError(
                f"duplicate ranged execution ID for {request_id} in {path}"
            )
        execution_ids.add(execution_id)
        is_last = index == len(ordered) - 1
        if bool(value["is_final_slice"]) != (
            is_last and group_end == total_group_count
        ):
            raise RuntimeError(f"invalid final ranged slice for {request_id} in {path}")
        expected_group_start = group_end
        executed_ranges.extend(tuple(item) for item in value["ranges"])

    if expected_group_start != total_group_count:
        raise RuntimeError(f"incomplete ranged groups for {request_id} in {path}")

    # A single oversized hole may be split at block boundaries. Merge only
    # adjacent pieces; overlap exposes duplicate execution and a gap remains a
    # distinct range, so the final exact comparison catches both cases.
    merged_ranges: list[tuple[int, int]] = []
    for start, end in sorted(executed_ranges):
        if start >= end:
            raise RuntimeError(f"invalid ranged interval for {request_id} in {path}")
        if merged_ranges and start < merged_ranges[-1][1]:
            raise RuntimeError(
                f"overlapping ranged intervals for {request_id} in {path}"
            )
        if merged_ranges and start == merged_ranges[-1][1]:
            merged_ranges[-1] = (merged_ranges[-1][0], end)
        else:
            merged_ranges.append((start, end))
    if merged_ranges != [tuple(value) for value in expected_holes]:
        raise RuntimeError(f"ranged hole coverage mismatch for {request_id} in {path}")


def validate_direct_result(path: Path, max_num_batched_tokens: int = 8192) -> None:
    payload = json.loads(path.read_text())
    metrics = payload["recovery_metrics"]
    modes = metrics.get("disk_io_modes") or {}
    physical = int((payload.get("proc_io_delta") or {}).get("read_bytes", 0))
    if metrics.get("disk_read_errors"):
        raise RuntimeError(f"O_DIRECT errors in {path}")
    if metrics.get("disk_successful_reads", 0) <= 0 or modes.get("odirect", 0) <= 0:
        raise RuntimeError(f"no successful O_DIRECT reads in {path}")
    if modes.get("buffered", 0) or physical <= 0:
        raise RuntimeError(f"direct-I/O validation failed in {path}")
    if not all(request["success"] for request in payload["requests"]):
        raise RuntimeError(f"request failure in {path}")
    if payload["mode"] == "two_stage":
        count = len(payload["requests"])
        timings = metrics.get("profile_timings", {})
        if not 0 < metrics.get("initial_forward_skipped", 0) <= count:
            raise RuntimeError(f"missing initial-forward skips in {path}")
        plans = metrics.get("hole_recovery_plans") or {}
        rounds = metrics.get("recovery_rounds_by_request") or {}
        pipeline_completions = metrics.get("pipelined_recovery_completions") or {}
        if pipeline_completions:
            pipeline_profiles = metrics.get("pipeline_profiles") or []
            for request_id, plan in plans.items():
                expected_tokens = sum(end - start for start, end in plan["holes"])
                completion = pipeline_completions.get(request_id)
                if rounds.get(request_id, 0) != 1 or completion is None:
                    raise RuntimeError(
                        f"missing atomic pipeline completion for {request_id} in {path}"
                    )
                if completion["recomputed_tokens"] != expected_tokens:
                    raise RuntimeError(
                        f"pipeline token mismatch for {request_id} in {path}"
                    )
                ranks = {
                    value["tp_rank"]
                    for value in pipeline_profiles
                    if value["request_id"] == request_id
                }
                if ranks != {0, 1}:
                    raise RuntimeError(
                        f"missing TP pipeline profile for {request_id} in {path}"
                    )
            if not pipeline_profiles:
                raise RuntimeError(f"missing pipeline profile records in {path}")
        else:
            ranged_tokens = metrics.get("ranged_tokens_by_request") or {}
            ranged_slices = metrics.get("ranged_slices_by_request") or {}
            for request_id, plan in plans.items():
                expected_tokens = sum(end - start for start, end in plan["holes"])
                if rounds.get(request_id, 0) < 1:
                    raise RuntimeError(
                        f"missing ranged slice for {request_id} in {path}"
                    )
                if ranged_tokens.get(request_id) != expected_tokens:
                    raise RuntimeError(
                        f"ranged token mismatch for {request_id} in {path}"
                    )
                _validate_ranged_slices(
                    request_id,
                    plan["holes"],
                    ranged_slices.get(request_id, []),
                    path,
                )
            if timings.get("ranged_forward_ms", {}).get("count", 0) < 1:
                raise RuntimeError(f"missing ranged-forward profile records in {path}")
            if any(
                step.get("ranged_token_count", 0) > max_num_batched_tokens
                for step in metrics.get("profile_steps", [])
            ):
                raise RuntimeError(f"ranged step exceeds token budget in {path}")
            if metrics.get("ranged_profile_mismatches"):
                raise RuntimeError(f"TP ranged profile mismatch in {path}")
            if metrics.get("profile_missing_worker_steps"):
                raise RuntimeError(f"missing TP worker profile records in {path}")


def validate_batched_preflight(path: Path, max_num_batched_tokens: int) -> None:
    payload = json.loads(path.read_text())
    metrics = payload["recovery_metrics"]
    plans = metrics.get("hole_recovery_plans") or {}
    slices = metrics.get("ranged_slices_by_request") or {}
    for request_id, plan in plans.items():
        _validate_ranged_slices(
            request_id,
            plan["holes"],
            slices.get(request_id, []),
            path,
        )
    if any(
        step.get("ranged_token_count", 0) > max_num_batched_tokens
        for step in metrics.get("profile_steps", [])
    ):
        raise RuntimeError(f"batched preflight step exceeds token budget in {path}")
    if metrics.get("ranged_profile_mismatches"):
        raise RuntimeError(f"TP ranged profile mismatch in {path}")
    if metrics.get("profile_missing_worker_steps"):
        raise RuntimeError(f"missing worker profile in {path}")


def validate_pipeline_preflight(path: Path, scenario: str) -> None:
    payload = json.loads(path.read_text())
    metrics = payload["recovery_metrics"]
    profiles = metrics.get("pipeline_profiles", [])
    if not profiles:
        raise RuntimeError(f"pipeline preflight emitted no timeline in {path}")
    if not any(value["pipeline_read_forward_overlap_ms"] > 0 for value in profiles):
        raise RuntimeError(
            f"pipeline preflight proved no read/forward overlap in {path}"
        )
    if scenario == "raid0" and not any(
        value["pipeline_copy_forward_overlap_ms"] > 0 for value in profiles
    ):
        raise RuntimeError(f"RAID0 preflight proved no copy/forward overlap in {path}")


def atomic_publish(staging: Path, destinations: dict[Path, Path]) -> None:
    backups: dict[Path, Path] = {}
    published: list[Path] = []
    try:
        for source, destination in destinations.items():
            destination.parent.mkdir(parents=True, exist_ok=True)
            backup = destination.with_name(f".{destination.name}.previous")
            shutil.rmtree(backup, ignore_errors=True)
            if destination.exists():
                os.replace(destination, backup)
                backups[destination] = backup
            os.replace(source, destination)
            published.append(destination)
    except Exception:
        for destination in reversed(published):
            shutil.rmtree(destination, ignore_errors=True)
        for destination, backup in backups.items():
            if backup.exists():
                os.replace(backup, destination)
        raise
    for backup in backups.values():
        shutil.rmtree(backup)
    shutil.rmtree(staging, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "Benchmark/results/parallel_two_request/configs/"
            "ssd_failure_recovery_matrix.json"
        ),
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Run concurrency preflights, stop the service, and publish no results",
    )
    parser.add_argument(
        "--two-stage-only",
        action="store_true",
        help="Run and publish only the configured two-stage recovery mode",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    config_bytes = args.config.read_bytes()
    config_sha256 = hashlib.sha256(config_bytes).hexdigest()
    workload = config["workload"]
    server = config["server"]
    lmcache = config["lmcache"]

    cache_dir = Path(lmcache["cache_dir"]).resolve()
    expected_parent = Path("/data03/lmcache-ssd-failure-bench").resolve()
    if cache_dir.parent != expected_parent:
        raise ValueError(f"refusing to clear unexpected cache directory {cache_dir}")
    shutil.rmtree(cache_dir, ignore_errors=True)
    cache_dir.mkdir(parents=True)
    fault_spec = Path(lmcache["fault_spec"])
    fault_spec.parent.mkdir(parents=True, exist_ok=True)
    write_fault_spec(fault_spec, {"enabled": False})

    experiment_root = Path(
        config.get("experiment_root", "Benchmark/results")
    )
    staging = experiment_root / (
        ".consistent_matrix_preflight"
        if args.preflight_only
        else ".consistent_matrix_staging"
    )
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    server_log = staging / "server.log"
    datasets = {
        name: load_requests(Path(path), int(workload["requests_per_pass"]))
        for name, path in config["datasets"].items()
    }
    for requests in datasets.values():
        for request in requests:
            if request.max_tokens != int(workload["max_output_tokens"]):
                raise ValueError(
                    "prepared dataset max_tokens differs from persisted config"
                )

    selected_modes = ("two_stage",) if args.two_stage_only else MODES
    outputs: dict[tuple[str, str], list[Path]] = {
        (scenario, mode): []
        for scenario in config["scenarios"]
        for mode in selected_modes
    }
    mode_dirs: dict[tuple[str, str], Path] = {}
    for scenario in config["scenarios"]:
        for mode in selected_modes:
            path = staging / scenario / config["mode_directories"][mode]
            path.mkdir(parents=True)
            mode_dirs[(scenario, mode)] = path

    command = server_command(config)
    environment = build_server_environment(Path(lmcache["config"]))
    environment.update({str(k): str(v) for k, v in config["environment"].items()})
    port = int(server["port"])
    api_url = f"http://127.0.0.1:{port}/v1/completions"
    health_url = f"http://127.0.0.1:{port}/health"

    runtime_extension_links = prepare_source_runtime_extensions()
    succeeded = False
    try:
        with server_log.open("wb") as log_file:
            process = subprocess.Popen(
                command,
                shell=True,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=environment,
                preexec_fn=os.setsid,
            )
            try:
                wait_for_server(
                    health_url, process, float(server["ready_timeout_seconds"])
                )
                log_file.flush()
                if "Using O_DIRECT for disk I/O: True" not in server_log.read_text(
                    errors="replace"
                ):
                    raise RuntimeError("LMCache did not enable O_DIRECT")
                for scenario, scenario_config in config["scenarios"].items():
                    preflight_dataset = "loogle" if scenario == "raid0" else "leval"
                    if server["kv_hole_recovery_execution"] == "pipelined_segment":
                        run_pipelined_recovery_preflight(
                            request=datasets[preflight_dataset][0],
                            api_url=api_url,
                            model=config["model"],
                            fault_spec_path=fault_spec,
                            server_log=server_log,
                            output_dir=mode_dirs[(scenario, "two_stage")],
                            quiesce_seconds=float(workload["quiesce_seconds"]),
                            fault_pattern=scenario_config["fault_pattern"],
                            scenario=scenario,
                        )
                        validate_pipeline_preflight(
                            mode_dirs[(scenario, "two_stage")] / "preflight.json",
                            scenario,
                        )
                    else:
                        run_preflight(
                            request=datasets[preflight_dataset][0],
                            api_url=api_url,
                            model=config["model"],
                            fault_spec_path=fault_spec,
                            server_log=server_log,
                            output_dir=mode_dirs[(scenario, "two_stage")],
                            quiesce_seconds=float(workload["quiesce_seconds"]),
                            fault_pattern=scenario_config["fault_pattern"],
                            scenario=scenario,
                            concurrency=int(workload["concurrency"]),
                        )
                        run_batched_ranged_preflight(
                            request=datasets[preflight_dataset][0],
                            api_url=api_url,
                            model=config["model"],
                            fault_spec_path=fault_spec,
                            server_log=server_log,
                            output_dir=mode_dirs[(scenario, "two_stage")],
                            quiesce_seconds=float(workload["quiesce_seconds"]),
                            fault_pattern=scenario_config["fault_pattern"],
                            scenario=scenario,
                            max_num_batched_tokens=int(
                                server["max_num_batched_tokens"]
                            ),
                        )
                        validate_batched_preflight(
                            mode_dirs[(scenario, "two_stage")]
                            / "batched-preflight.json",
                            int(server["max_num_batched_tokens"]),
                        )
                if args.preflight_only:
                    print(f"preflight results retained in {staging}", flush=True)
                    succeeded = True
                    return
                for repeat, dataset, scenario, mode in build_schedule(config):
                    if mode not in selected_modes:
                        continue
                    result = run_profile_once(
                        dataset_name=dataset,
                        requests=datasets[dataset],
                        mode=mode,
                        repeat=repeat,
                        api_url=api_url,
                        model=config["model"],
                        concurrency=int(workload["concurrency"]),
                        temperature=float(workload["temperature"]),
                        fault_spec_path=fault_spec,
                        server_pid=process.pid,
                        server_log=server_log,
                        output_dir=mode_dirs[(scenario, mode)],
                        quiesce_seconds=float(workload["quiesce_seconds"]),
                        fault_pattern=config["scenarios"][scenario]["fault_pattern"],
                        scenario=scenario,
                    )
                    validate_result(result, int(server["tensor_parallel_size"]))
                    validate_direct_result(
                        result, int(server["max_num_batched_tokens"])
                    )
                    outputs[(scenario, mode)].append(result)
                    print(f"completed {scenario}/{result.stem}", flush=True)
            finally:
                write_fault_spec(fault_spec, {"enabled": False})
                stop_process_group(process)

        finished_at = datetime.now(timezone.utc).isoformat()
        destinations: dict[Path, Path] = {}
        for (scenario, mode), paths in outputs.items():
            output_dir = mode_dirs[(scenario, mode)]
            root = Path(config["scenarios"][scenario]["result_root"])
            canonical_dir = root / config["mode_directories"][mode]
            for path in paths:
                payload = json.loads(path.read_text())
                payload["server_log"] = str(
                    canonical_dir / "logs" / Path(payload["server_log"]).name
                )
                path.write_text(json.dumps(payload, indent=2, sort_keys=True))
            summary = summarize_paths(paths)
            for run in summary.get("runs", []):
                run["path"] = str(canonical_dir / "results" / Path(run["path"]).name)
            (output_dir / "summary.json").write_text(
                json.dumps(summary, indent=2, sort_keys=True)
            )
            (output_dir / "summary.md").write_text(format_markdown(summary) + "\n")
            shutil.copy2(server_log, output_dir / "server.log")
            manifest = {
                "scenario": scenario,
                "mode": mode,
                "experiment_config": str(args.config),
                "experiment_config_sha256": config_sha256,
                "server_command": command,
                "server_start_count": 1,
                "finished_at": finished_at,
                "result_files": [str(path.relative_to(output_dir)) for path in paths],
            }
            (output_dir / "manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True)
            )
            destinations[output_dir] = canonical_dir
        atomic_publish(staging, destinations)
        succeeded = True
    finally:
        cleanup_source_runtime_extensions(runtime_extension_links)
        if not succeeded:
            print(f"failed run retained in {staging}", flush=True)


if __name__ == "__main__":
    main()
