#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the current-config sequential two-stage baseline atomically."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from log_metrics import parse_log_metrics
from run_consistent_matrix import atomic_publish, load_config, server_command
from run_matrix import (
    build_server_environment,
    prefixed_requests,
    quiesce,
    read_log_slice,
    run_profile_once,
    stop_process_group,
    validate_result,
    wait_for_server,
)
from run_profile import (
    extra_body_for_mode,
    fault_spec_for_mode,
    load_requests,
    run_pass,
    write_fault_spec,
)
from summarize_results import format_markdown, summarize_paths


def load_baseline_config(path: Path) -> tuple[dict, dict, str]:
    baseline = json.loads(path.read_text())
    if baseline.get("schema_version") != 1:
        raise ValueError("unsupported sequential baseline config schema")
    base_path = Path(baseline["base_experiment_config"])
    digest = hashlib.sha256(base_path.read_bytes()).hexdigest()
    if digest != baseline["base_config_sha256"]:
        raise ValueError(
            "base experiment config changed; update and review the sequential "
            "baseline config before rerunning"
        )
    config = load_config(base_path)
    config["server"].update(baseline["server_overrides"])
    return baseline, config, digest


def build_schedule(repeats: int) -> list[tuple[int, str, str]]:
    schedule: list[tuple[int, str, str]] = []
    scenarios = ("one-hole", "raid0")
    for repeat in range(repeats):
        datasets = ("leval", "loogle") if repeat % 2 == 0 else ("loogle", "leval")
        ordered_scenarios = scenarios if repeat % 2 == 0 else tuple(reversed(scenarios))
        for dataset in datasets:
            for scenario in ordered_scenarios:
                schedule.append((repeat, dataset, scenario))
    return schedule


def run_sequential_preflight(
    *,
    request,
    scenario: str,
    fault_pattern: str,
    api_url: str,
    model: str,
    fault_spec_path: Path,
    server_log: Path,
    output_dir: Path,
    quiesce_seconds: float,
) -> None:
    write_fault_spec(fault_spec_path, {"enabled": False})
    warmup = prefixed_requests([request], f"preflight-{scenario}-warmup")
    result = asyncio.run(
        run_pass(warmup, api_url, model, 1, 0.0, extra_body_for_mode("normal"))
    )
    if not result[0].success:
        raise RuntimeError(f"{scenario} sequential preflight warmup failed")
    quiesce(quiesce_seconds)

    start = server_log.stat().st_size
    write_fault_spec(
        fault_spec_path,
        fault_spec_for_mode("two_stage", fault_pattern, seed=0, rate=0.0),
    )
    measured = prefixed_requests([request], f"preflight-{scenario}-sequential")
    result = asyncio.run(
        run_pass(measured, api_url, model, 1, 0.0, extra_body_for_mode("two_stage"))
    )
    write_fault_spec(fault_spec_path, {"enabled": False})
    quiesce(quiesce_seconds)
    text = read_log_slice(server_log, start)
    metrics = parse_log_metrics(
        text, {measured[0].request_id: measured[0].prompt_tokens}
    )
    chunks = measured[0].prompt_tokens // 256
    expected_holes = 1 if scenario == "one-hole" else max(0, (chunks - 1) // 2)
    ranged_forward_count = (
        metrics.get("profile_timings", {})
        .get("ranged_forward_ms", {})
        .get("count", 0)
    )
    failed = (
        not result[0].success
        or metrics["hole_count"] != expected_holes
        or metrics["recovery_rounds"] != expected_holes
        or metrics.get("initial_forward_skipped", 0) != 0
        or ranged_forward_count > 0
    )
    if failed:
        observed = {
            "success": result[0].success,
            "expected_holes": expected_holes,
            "hole_count": metrics.get("hole_count"),
            "recovery_rounds": metrics.get("recovery_rounds"),
            "initial_forward_skipped": metrics.get("initial_forward_skipped", 0),
            "ranged_forward_count": ranged_forward_count,
        }
        raise RuntimeError(
            f"{scenario} sequential preflight semantics failed: {observed}"
        )
    (output_dir / "logs").mkdir(parents=True, exist_ok=True)
    (output_dir / "logs" / "preflight.log").write_text(text)
    (output_dir / "preflight.json").write_text(
        json.dumps(
            {
                "scenario": scenario,
                "execution": "sequential",
                "request": asdict(result[0]),
                "recovery_metrics": metrics,
            },
            indent=2,
            sort_keys=True,
        )
    )


def validate_sequential_result(path: Path) -> None:
    validate_result(path, tensor_parallel_size=2)
    payload = json.loads(path.read_text())
    metrics = payload["recovery_metrics"]
    modes = metrics.get("disk_io_modes") or {}
    if not all(request["success"] for request in payload["requests"]):
        raise RuntimeError(f"request failure in {path}")
    if metrics.get("disk_read_errors") or modes.get("buffered", 0):
        raise RuntimeError(f"direct-I/O failure in {path}")
    if modes.get("odirect", 0) <= 0:
        raise RuntimeError(f"no O_DIRECT reads in {path}")
    if int(payload.get("proc_io_delta", {}).get("read_bytes", 0)) <= 0:
        raise RuntimeError(f"no physical SSD reads in {path}")
    if metrics.get("initial_forward_skipped", 0) != 0:
        raise RuntimeError(f"sequential baseline skipped initial forward in {path}")
    if metrics["recovery_rounds"] != metrics["hole_count"]:
        raise RuntimeError(f"sequential recovery was not one round/hole in {path}")
    if (
        metrics.get("profile_timings", {})
        .get("ranged_forward_ms", {})
        .get("count", 0)
        > 0
    ):
        raise RuntimeError(f"ranged forward appeared in sequential baseline {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "Benchmark/results/parallel_two_request/configs/"
            "ssd_failure_recovery_sequential_baseline.json"
        ),
    )
    args = parser.parse_args()
    baseline, config, base_digest = load_baseline_config(args.config)
    workload = config["workload"]
    server = config["server"]
    lmcache = config["lmcache"]

    cache_dir = Path(lmcache["cache_dir"]).resolve()
    if cache_dir.parent != Path("/data03/lmcache-ssd-failure-bench").resolve():
        raise ValueError(f"refusing to clear unexpected cache directory {cache_dir}")
    shutil.rmtree(cache_dir, ignore_errors=True)
    cache_dir.mkdir(parents=True)
    fault_spec = Path(lmcache["fault_spec"])
    fault_spec.parent.mkdir(parents=True, exist_ok=True)
    write_fault_spec(fault_spec, {"enabled": False})

    experiment_root = Path(
        config.get("experiment_root", "Benchmark/results")
    )
    staging = experiment_root / ".sequential_baseline_staging"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    scenario_dirs = {
        scenario: staging / scenario for scenario in config["scenarios"]
    }
    for path in scenario_dirs.values():
        path.mkdir(parents=True)
    server_log = staging / "server.log"
    datasets = {
        name: load_requests(Path(path), int(workload["requests_per_pass"]))
        for name, path in config["datasets"].items()
    }
    outputs: dict[str, list[Path]] = {scenario: [] for scenario in scenario_dirs}
    command = server_command(config)
    environment = build_server_environment(Path(lmcache["config"]))
    environment.update({str(k): str(v) for k, v in config["environment"].items()})
    port = int(server["port"])
    api_url = f"http://127.0.0.1:{port}/v1/completions"
    health_url = f"http://127.0.0.1:{port}/health"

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
                wait_for_server(health_url, process, float(server["ready_timeout_seconds"]))
                log_file.flush()
                if "Using O_DIRECT for disk I/O: True" not in server_log.read_text(errors="replace"):
                    raise RuntimeError("LMCache did not enable O_DIRECT")
                for scenario, scenario_config in config["scenarios"].items():
                    run_sequential_preflight(
                        request=datasets["leval"][0],
                        scenario=scenario,
                        fault_pattern=scenario_config["fault_pattern"],
                        api_url=api_url,
                        model=config["model"],
                        fault_spec_path=fault_spec,
                        server_log=server_log,
                        output_dir=scenario_dirs[scenario],
                        quiesce_seconds=float(workload["quiesce_seconds"]),
                    )
                for repeat, dataset, scenario in build_schedule(int(workload["repeats"])):
                    result = run_profile_once(
                        dataset_name=dataset,
                        requests=datasets[dataset],
                        mode="two_stage",
                        repeat=repeat,
                        api_url=api_url,
                        model=config["model"],
                        concurrency=int(workload["concurrency"]),
                        temperature=float(workload["temperature"]),
                        fault_spec_path=fault_spec,
                        server_pid=process.pid,
                        server_log=server_log,
                        output_dir=scenario_dirs[scenario],
                        quiesce_seconds=float(workload["quiesce_seconds"]),
                        fault_pattern=config["scenarios"][scenario]["fault_pattern"],
                        scenario=scenario,
                    )
                    validate_sequential_result(result)
                    outputs[scenario].append(result)
                    print(f"completed {scenario}/{result.stem}", flush=True)
            finally:
                write_fault_spec(fault_spec, {"enabled": False})
                stop_process_group(process)

        finished_at = datetime.now(timezone.utc).isoformat()
        destinations = {}
        for scenario, paths in outputs.items():
            output_dir = scenario_dirs[scenario]
            canonical = (
                Path(config["scenarios"][scenario]["result_root"])
                / baseline["result_directory"]
            )
            for path in paths:
                payload = json.loads(path.read_text())
                payload["server_log"] = str(
                    canonical / "logs" / Path(payload["server_log"]).name
                )
                path.write_text(json.dumps(payload, indent=2, sort_keys=True))
            summary = summarize_paths(paths)
            for run in summary.get("runs", []):
                run["path"] = str(canonical / "results" / Path(run["path"]).name)
            (output_dir / "summary.json").write_text(
                json.dumps(summary, indent=2, sort_keys=True)
            )
            (output_dir / "summary.md").write_text(format_markdown(summary) + "\n")
            shutil.copy2(server_log, output_dir / "server.log")
            manifest = {
                "scenario": scenario,
                "mode": "two_stage",
                "execution": "sequential",
                "skip_failed_sync_forward": False,
                "baseline_config": str(args.config),
                "base_experiment_config": baseline["base_experiment_config"],
                "base_config_sha256": base_digest,
                "server_command": command,
                "server_start_count": 1,
                "finished_at": finished_at,
                "result_files": [str(path.relative_to(output_dir)) for path in paths],
            }
            (output_dir / "manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True)
            )
            destinations[output_dir] = canonical
        atomic_publish(staging, destinations)
        succeeded = True
    finally:
        if not succeeded:
            shutil.rmtree(staging, ignore_errors=True)


if __name__ == "__main__":
    main()
