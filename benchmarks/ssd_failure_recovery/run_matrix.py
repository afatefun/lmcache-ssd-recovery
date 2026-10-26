#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the LEval/LooGLE RAID0 recovery matrix with one vLLM service."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from log_metrics import parse_log_metrics
from run_profile import (
    MODE_SEMANTICS,
    BenchRequest,
    extra_body_for_mode,
    fault_spec_for_mode,
    load_requests,
    read_proc_io_tree,
    run_pass,
    write_fault_spec,
)
from summarize_results import format_markdown, summarize_paths


MODES = ("full_recompute", "two_stage", "normal")
DEFAULT_OUTPUT_DIR = Path("Benchmark/results/raid0_recover_qwen3_8b")
SERVER_ENV_OVERRIDES = {
    # FlashInfer 0.6.18 fails to identify Blackwell sm120 during JIT setup.
    # vLLM's PyTorch sampler supports the same deterministic benchmark setup.
    "VLLM_USE_FLASHINFER_SAMPLER": "0",
    # LMCache's builtin token hash must be identical in the scheduler and TP
    # workers or freshly stored disk chunks cannot be found on the next request.
    "PYTHONHASHSEED": "0",
    # Emit benchmark-only scheduler/worker recovery timing records.
    "KV_HOLE_PROFILE": "1",
}


def build_run_schedule(repeats: int) -> list[tuple[int, str, str]]:
    schedule: list[tuple[int, str, str]] = []
    for repeat in range(repeats):
        offset = repeat % len(MODES)
        mode_order = MODES[offset:] + MODES[:offset]
        dataset_order = ("leval", "loogle") if repeat % 2 == 0 else ("loogle", "leval")
        for dataset_name in dataset_order:
            for mode in mode_order:
                schedule.append((repeat, dataset_name, mode))
    return schedule


def default_server_command(model: str, port: int) -> str:
    kv_config = json.dumps(
        {
            "kv_connector": "LMCacheConnectorV1",
            "kv_role": "kv_both",
            "kv_load_failure_policy": "recompute",
        },
        separators=(",", ":"),
    )
    values = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model,
        "--port",
        str(port),
        "--tensor-parallel-size",
        "2",
        "--max-model-len",
        "40000",
        "--gpu-memory-utilization",
        "0.9",
        "--enforce-eager",
        "--no-async-scheduling",
        "--no-enable-prefix-caching",
        "--kv-transfer-config",
        kv_config,
    ]
    return shlex.join(values)


def build_server_environment(lmcache_config: Path) -> dict[str, str]:
    environment = os.environ.copy()
    environment["LMCACHE_CONFIG_FILE"] = str(lmcache_config.resolve())
    environment.update(SERVER_ENV_OVERRIDES)
    return environment


def wait_for_server(
    health_url: str, process: subprocess.Popen[Any], timeout_s: float
) -> None:
    deadline = time.monotonic() + timeout_s
    last_error = ""
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"vLLM server exited with code {process.returncode}")
        try:
            with urllib.request.urlopen(health_url, timeout=2) as response:
                if response.status == 200:
                    return
        except (OSError, urllib.error.URLError) as exc:
            last_error = str(exc)
        time.sleep(2)
    raise TimeoutError(f"server was not ready after {timeout_s}s: {last_error}")


def stop_process_group(process: subprocess.Popen[Any]) -> None:
    # preexec_fn=os.setsid makes the shell PID the process-group ID. The shell
    # may exit before its API/worker descendants, so never return solely based
    # on process.poll(); signal the original group ID directly.
    process_group_id = process.pid
    try:
        os.killpg(process_group_id, signal.SIGTERM)
    except ProcessLookupError:
        return

    if process.poll() is None:
        try:
            process.wait(timeout=45)
        except subprocess.TimeoutExpired:
            pass

    try:
        os.killpg(process_group_id, 0)
    except ProcessLookupError:
        return
    os.killpg(process_group_id, signal.SIGKILL)
    if process.poll() is None:
        process.wait(timeout=15)


def prefixed_requests(requests: list[BenchRequest], prefix: str) -> list[BenchRequest]:
    return [
        replace(request, request_id=f"{prefix}-{request.request_id}")
        for request in requests
    ]


def read_log_slice(path: Path, start: int, end: int | None = None) -> str:
    with path.open("rb") as log_file:
        log_file.seek(start)
        data = log_file.read() if end is None else log_file.read(end - start)
    return data.decode("utf-8", errors="replace")


def io_delta(before: dict[str, int], after: dict[str, int]) -> dict[str, int]:
    if not before or not after:
        return {}
    return {
        "read_bytes": after.get("read_bytes", 0) - before.get("read_bytes", 0),
        "cancelled_write_bytes": after.get("cancelled_write_bytes", 0)
        - before.get("cancelled_write_bytes", 0),
    }


def quiesce(seconds: float) -> None:
    time.sleep(seconds)


def run_profile_once(
    *,
    dataset_name: str,
    requests: list[BenchRequest],
    mode: str,
    repeat: int,
    api_url: str,
    model: str,
    concurrency: int,
    temperature: float,
    fault_spec_path: Path,
    server_pid: int,
    server_log: Path,
    output_dir: Path,
    quiesce_seconds: float,
    fault_pattern: str = "raid0_even",
    scenario: str = "raid0",
) -> Path:
    run_id = f"{dataset_name}-{mode}-r{repeat + 1}"
    body = extra_body_for_mode(mode)

    write_fault_spec(fault_spec_path, {"enabled": False})
    warmup = prefixed_requests(requests, f"warmup-{run_id}")
    warmup_results = asyncio.run(
        run_pass(warmup, api_url, model, concurrency, temperature, body)
    )
    if not all(result.success for result in warmup_results):
        raise RuntimeError(f"warmup failed for {run_id}")
    quiesce(quiesce_seconds)

    start_offset = server_log.stat().st_size
    fault_spec = fault_spec_for_mode(mode, fault_pattern, seed=0, rate=0.0)
    write_fault_spec(fault_spec_path, fault_spec)
    measured = prefixed_requests(requests, run_id)
    io_before = read_proc_io_tree(server_pid)
    started_at = datetime.now(timezone.utc).isoformat()
    measured_start = time.perf_counter()
    results = asyncio.run(
        run_pass(measured, api_url, model, concurrency, temperature, body)
    )
    measured_seconds = time.perf_counter() - measured_start
    finished_at = datetime.now(timezone.utc).isoformat()
    io_after = read_proc_io_tree(server_pid)
    write_fault_spec(fault_spec_path, {"enabled": False})
    quiesce(quiesce_seconds)
    end_offset = server_log.stat().st_size

    log_text = read_log_slice(server_log, start_offset, end_offset)
    log_path = output_dir / "logs" / f"{run_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(log_text)
    prompt_tokens = {request.request_id: request.prompt_tokens for request in measured}
    recovery_metrics = parse_log_metrics(log_text, prompt_tokens)

    output = output_dir / "results" / f"{run_id}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": run_id,
        "mode": mode,
        "mode_semantics": MODE_SEMANTICS[mode],
        "dataset": dataset_name,
        "scenario": scenario,
        "repeat": repeat + 1,
        "model": model,
        "concurrency": concurrency,
        "temperature": temperature,
        "fault_pattern": "none" if mode == "normal" else fault_pattern,
        "fault_spec": fault_spec,
        "request_kv_hole_recovery": mode == "two_stage",
        "started_at": started_at,
        "finished_at": finished_at,
        "measured_seconds": measured_seconds,
        "requests": [asdict(result) for result in results],
        "proc_io_before": io_before,
        "proc_io_after": io_after,
        "proc_io_delta": io_delta(io_before, io_after),
        "recovery_metrics": recovery_metrics,
        "server_log": str(log_path),
    }
    output.write_text(json.dumps(payload, indent=2, sort_keys=True))
    if not all(result.success for result in results):
        raise RuntimeError(f"measured requests failed for {run_id}")
    return output


def run_preflight(
    *,
    request: BenchRequest,
    api_url: str,
    model: str,
    fault_spec_path: Path,
    server_log: Path,
    output_dir: Path,
    quiesce_seconds: float,
    fault_pattern: str = "raid0_even",
    scenario: str = "raid0",
) -> None:
    write_fault_spec(fault_spec_path, {"enabled": False})
    warmup = prefixed_requests([request], "preflight-warmup")
    warmup_result = asyncio.run(
        run_pass(warmup, api_url, model, 1, 0.0, extra_body_for_mode("normal"))
    )
    if not warmup_result[0].success:
        raise RuntimeError("preflight warmup failed")
    quiesce(quiesce_seconds)

    start_offset = server_log.stat().st_size
    write_fault_spec(
        fault_spec_path,
        fault_spec_for_mode("two_stage", fault_pattern, seed=0, rate=0.0),
    )
    measured = prefixed_requests([request], "preflight-two-stage")
    result = asyncio.run(
        run_pass(
            measured,
            api_url,
            model,
            1,
            0.0,
            extra_body_for_mode("two_stage"),
        )
    )
    write_fault_spec(fault_spec_path, {"enabled": False})
    quiesce(quiesce_seconds)
    text = read_log_slice(server_log, start_offset)
    metrics = parse_log_metrics(
        text, {measured[0].request_id: measured[0].prompt_tokens}
    )
    preflight_log = output_dir / "logs" / "preflight.log"
    preflight_log.parent.mkdir(parents=True, exist_ok=True)
    preflight_log.write_text(text)
    (output_dir / "preflight.json").write_text(
        json.dumps(
            {
                "scenario": scenario,
                "fault_pattern": fault_pattern,
                "request": asdict(result[0]),
                "recovery_metrics": metrics,
            },
            indent=2,
            sort_keys=True,
        )
    )
    if (
        not result[0].success
        or metrics["disk_injected_failures"] == 0
        or metrics["hole_count"] == 0
        or metrics["recovery_rounds"] == 0
    ):
        raise RuntimeError("two-stage preflight did not exercise recovery")


def validate_result(path: Path, tensor_parallel_size: int = 2) -> None:
    payload = json.loads(path.read_text())
    metrics = payload["recovery_metrics"]
    mode = payload["mode"]
    scenario = payload.get("scenario", "raid0")
    prompt_tokens = [
        int(request.get("prompt_tokens") or 0) for request in payload["requests"]
    ]
    full_chunks = [tokens // 256 for tokens in prompt_tokens]
    if mode == "normal":
        if metrics["disk_injected_failures"] or metrics["hole_count"]:
            raise RuntimeError(f"normal mode unexpectedly recovered a hole: {path}")
    elif mode == "full_recompute":
        if metrics["disk_injected_failures"] == 0 or metrics["hole_count"]:
            raise RuntimeError(f"full_recompute semantics were not observed: {path}")
    else:
        if scenario == "one-hole":
            expected_holes = sum(chunks >= 3 for chunks in full_chunks)
            expected_skipped_tokens = sum(
                max(0, chunks * 256 - 512) for chunks in full_chunks
            )
        else:
            expected_holes = sum(max(0, (chunks - 1) // 2) for chunks in full_chunks)
            expected_skipped_tokens = expected_holes * 256
        if (
            metrics["disk_injected_failures"] == 0
            or metrics["hole_count"] != expected_holes
            or metrics["skipped_suffix_tokens"] != expected_skipped_tokens
        ):
            raise RuntimeError(f"two_stage recovery was not observed: {path}")

    if mode != "normal":
        if scenario == "one-hole":
            failures_per_rank = sum(chunks >= 2 for chunks in full_chunks)
        elif mode == "full_recompute":
            # Prefix-only retrieval keeps the final full chunk out of the
            # externally loaded prefix.
            failures_per_rank = sum(
                max(0, (chunks - 1) // 2) for chunks in full_chunks
            )
        else:
            # Non-contiguous retrieval also reads a final failed chunk. It is
            # counted as an injected tail miss, but not as a recoverable hole.
            failures_per_rank = sum(chunks // 2 for chunks in full_chunks)
        expected = failures_per_rank * tensor_parallel_size
        if metrics["disk_injected_failures"] != expected:
            raise RuntimeError(
                f"expected {expected} injected failures, got "
                f"{metrics['disk_injected_failures']} in {path}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--leval-dataset", required=True, type=Path)
    parser.add_argument("--loogle-dataset", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--lmcache-config", required=True, type=Path)
    parser.add_argument(
        "--fault-spec-path",
        type=Path,
        default=Path("/tmp/lmcache-ssd-failure-bench/fault_spec.json"),
    )
    parser.add_argument("--server-command", default=None)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--server-ready-timeout", type=float, default=900.0)
    parser.add_argument("--quiesce-seconds", type=float, default=2.0)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--limit", type=int, default=6)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    server_log = args.output_dir / "server.log"
    command = args.server_command or default_server_command(args.model, args.port)
    api_url = f"http://127.0.0.1:{args.port}/v1/completions"
    health_url = f"http://127.0.0.1:{args.port}/health"
    datasets = {
        "leval": load_requests(args.leval_dataset, args.limit),
        "loogle": load_requests(args.loogle_dataset, args.limit),
    }
    environment = build_server_environment(args.lmcache_config)
    write_fault_spec(args.fault_spec_path, {"enabled": False})

    result_paths: list[Path] = []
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
            run_preflight(
                request=datasets["leval"][0],
                api_url=api_url,
                model=args.model,
                fault_spec_path=args.fault_spec_path,
                server_log=server_log,
                output_dir=args.output_dir,
                quiesce_seconds=args.quiesce_seconds,
            )
            for repeat, dataset_name, mode in build_run_schedule(args.repeats):
                result = run_profile_once(
                    dataset_name=dataset_name,
                    requests=datasets[dataset_name],
                    mode=mode,
                    repeat=repeat,
                    api_url=api_url,
                    model=args.model,
                    concurrency=args.concurrency,
                    temperature=args.temperature,
                    fault_spec_path=args.fault_spec_path,
                    server_pid=process.pid,
                    server_log=server_log,
                    output_dir=args.output_dir,
                    quiesce_seconds=args.quiesce_seconds,
                )
                validate_result(result)
                result_paths.append(result)
                print(f"completed {result.stem}", flush=True)
        finally:
            write_fault_spec(args.fault_spec_path, {"enabled": False})
            stop_process_group(process)

    summary = summarize_paths(result_paths)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True)
    )
    markdown = format_markdown(summary)
    (args.output_dir / "summary.md").write_text(markdown + "\n")
    manifest = {
        "server_start_count": 1,
        "server_command": command,
        "server_environment": SERVER_ENV_OVERRIDES,
        "repeats": args.repeats,
        "result_files": [str(path) for path in result_paths],
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True)
    )
    print(markdown)


if __name__ == "__main__":
    main()
