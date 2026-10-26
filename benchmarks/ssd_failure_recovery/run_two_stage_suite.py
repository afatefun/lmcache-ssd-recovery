#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run profiled one-hole and RAID0 two-stage recovery with one server."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from run_matrix import (
    SERVER_ENV_OVERRIDES,
    build_server_environment,
    default_server_command,
    run_preflight,
    run_profile_once,
    stop_process_group,
    validate_result,
    wait_for_server,
)
from run_profile import load_requests, write_fault_spec
from summarize_results import format_markdown, summarize_paths


SCENARIOS = {
    "one-hole": {
        "fault_pattern": "middle",
        "output_dir": Path("Benchmark/results/one-hole_recover_qwen3_8b"),
    },
    "raid0": {
        "fault_pattern": "raid0_even",
        "output_dir": Path("Benchmark/results/raid0_recover_qwen3_8b"),
    },
}


def build_suite_schedule(repeats: int) -> list[tuple[int, str, str]]:
    schedule: list[tuple[int, str, str]] = []
    scenario_names = tuple(SCENARIOS)
    for repeat in range(repeats):
        dataset_order = ("leval", "loogle") if repeat % 2 == 0 else ("loogle", "leval")
        scenario_order = (
            scenario_names if repeat % 2 == 0 else tuple(reversed(scenario_names))
        )
        for dataset_name in dataset_order:
            for scenario in scenario_order:
                schedule.append((repeat, dataset_name, scenario))
    return schedule


def _atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
        temporary = Path(temp.name)
    try:
        shutil.copy2(source, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _validate_direct_profile(path: Path) -> None:
    payload = json.loads(path.read_text())
    metrics = payload["recovery_metrics"]
    modes = metrics.get("disk_io_modes") or {}
    proc_read_bytes = int((payload.get("proc_io_delta") or {}).get("read_bytes", 0))
    if metrics.get("disk_read_errors", 0):
        raise RuntimeError(f"direct I/O errors were recorded in {path}")
    if metrics.get("disk_successful_reads", 0) <= 0 or modes.get("odirect", 0) <= 0:
        raise RuntimeError(f"no successful O_DIRECT reads were recorded in {path}")
    if modes.get("buffered", 0):
        raise RuntimeError(f"buffered reads were recorded in direct mode: {path}")
    if proc_read_bytes <= 0:
        raise RuntimeError(f"no physical process read bytes were recorded in {path}")
    if not metrics.get("profile_steps"):
        raise RuntimeError(f"no recovery profile steps were recorded in {path}")
    if metrics.get("profile_missing_worker_steps"):
        raise RuntimeError(f"missing TP worker timings in {path}")


def _promote_scenario(staging: Path, canonical: Path) -> None:
    (canonical / "results").mkdir(parents=True, exist_ok=True)
    (canonical / "logs").mkdir(parents=True, exist_ok=True)
    for pattern in ("*-two_stage-r*.json", "*-two_stage-r*.log"):
        target_dir = canonical / ("results" if pattern.endswith("json") else "logs")
        for path in target_dir.glob(pattern):
            path.unlink()
    for legacy in canonical.glob("*two_stage*"):
        if legacy.is_file():
            legacy.unlink()
    for directory in ("results", "logs"):
        for source in (staging / directory).iterdir():
            _atomic_copy(source, canonical / directory / source.name)
    for name in (
        "summary.json",
        "summary.md",
        "manifest.json",
        "preflight.json",
        "server.log",
    ):
        source = staging / name
        if source.exists():
            _atomic_copy(source, canonical / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--leval-dataset", required=True, type=Path)
    parser.add_argument("--loogle-dataset", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--lmcache-config", required=True, type=Path)
    parser.add_argument(
        "--fault-spec-path",
        type=Path,
        default=Path("/data03/lmcache-ssd-failure-bench/control/fault_spec.json"),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("/data03/lmcache-ssd-failure-bench/cache"),
    )
    parser.add_argument("--server-command", default=None)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--server-ready-timeout", type=float, default=900.0)
    parser.add_argument("--quiesce-seconds", type=float, default=3.0)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--limit", type=int, default=6)
    args = parser.parse_args()

    cache_dir = args.cache_dir.resolve()
    expected_parent = Path("/data03/lmcache-ssd-failure-bench").resolve()
    if cache_dir.parent != expected_parent:
        raise ValueError(f"refusing to clear unexpected cache directory {cache_dir}")
    shutil.rmtree(cache_dir, ignore_errors=True)
    cache_dir.mkdir(parents=True)
    args.fault_spec_path.parent.mkdir(parents=True, exist_ok=True)

    output_root = Path("Benchmark/results")
    staging_root = output_root / ".two_stage_odirect_staging"
    shutil.rmtree(staging_root, ignore_errors=True)
    staging_root.mkdir(parents=True)
    staging_dirs = {name: staging_root / name for name in SCENARIOS}
    for path in staging_dirs.values():
        path.mkdir(parents=True)

    server_log = staging_root / "server.log"
    command = args.server_command or default_server_command(args.model, args.port)
    api_url = f"http://127.0.0.1:{args.port}/v1/completions"
    health_url = f"http://127.0.0.1:{args.port}/health"
    datasets = {
        "leval": load_requests(args.leval_dataset, args.limit),
        "loogle": load_requests(args.loogle_dataset, args.limit),
    }
    environment = build_server_environment(args.lmcache_config)
    write_fault_spec(args.fault_spec_path, {"enabled": False})
    result_paths: dict[str, list[Path]] = {name: [] for name in SCENARIOS}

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
            wait_for_server(health_url, process, args.server_ready_timeout)
            log_file.flush()
            if "Using O_DIRECT for disk I/O: True" not in server_log.read_text(
                errors="replace"
            ):
                raise RuntimeError("LMCache did not start with O_DIRECT enabled")

            for scenario, config in SCENARIOS.items():
                run_preflight(
                    request=datasets["leval"][0],
                    api_url=api_url,
                    model=args.model,
                    fault_spec_path=args.fault_spec_path,
                    server_log=server_log,
                    output_dir=staging_dirs[scenario],
                    quiesce_seconds=args.quiesce_seconds,
                    fault_pattern=str(config["fault_pattern"]),
                    scenario=scenario,
                )

            for repeat, dataset_name, scenario in build_suite_schedule(args.repeats):
                config = SCENARIOS[scenario]
                result = run_profile_once(
                    dataset_name=dataset_name,
                    requests=datasets[dataset_name],
                    mode="two_stage",
                    repeat=repeat,
                    api_url=api_url,
                    model=args.model,
                    concurrency=args.concurrency,
                    temperature=0.0,
                    fault_spec_path=args.fault_spec_path,
                    server_pid=process.pid,
                    server_log=server_log,
                    output_dir=staging_dirs[scenario],
                    quiesce_seconds=args.quiesce_seconds,
                    fault_pattern=str(config["fault_pattern"]),
                    scenario=scenario,
                )
                validate_result(result)
                _validate_direct_profile(result)
                result_paths[scenario].append(result)
                print(f"completed {scenario}/{result.stem}", flush=True)
        finally:
            write_fault_spec(args.fault_spec_path, {"enabled": False})
            stop_process_group(process)

    finished_at = datetime.now(timezone.utc).isoformat()
    for scenario, paths in result_paths.items():
        summary = summarize_paths(paths)
        staging = staging_dirs[scenario]
        (staging / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True)
        )
        (staging / "summary.md").write_text(format_markdown(summary) + "\n")
        (staging / "manifest.json").write_text(
            json.dumps(
                {
                    "scenario": scenario,
                    "mode": "two_stage",
                    "model": args.model,
                    "tensor_parallel_size": 2,
                    "concurrency": args.concurrency,
                    "repeats": args.repeats,
                    "io_mode": "odirect",
                    "cache_dir": str(cache_dir),
                    "lmcache_config": str(args.lmcache_config),
                    "server_start_count": 1,
                    "server_environment": SERVER_ENV_OVERRIDES,
                    "finished_at": finished_at,
                    "result_files": [str(path.name) for path in paths],
                },
                indent=2,
                sort_keys=True,
            )
        )
        shutil.copy2(server_log, staging / "server.log")

    for scenario, config in SCENARIOS.items():
        _promote_scenario(staging_dirs[scenario], Path(config["output_dir"]))
    shutil.rmtree(staging_root)


if __name__ == "__main__":
    main()
