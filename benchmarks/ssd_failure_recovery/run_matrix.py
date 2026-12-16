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

try:
    import aiohttp  # type: ignore
except Exception:  # pragma: no cover - benchmark runtime dependency.
    aiohttp = None


MODES = ("full_recompute", "two_stage", "normal")
DEFAULT_OUTPUT_DIR = Path(
    "Benchmark/results/parallel_two_request/raid0_recover_qwen3_8b"
)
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


def default_server_command(
    model: str, port: int, ranged_forward_impl: str = "generic"
) -> str:
    kv_config = json.dumps(
        {
            "kv_connector": "LMCacheConnectorV1",
            "kv_role": "kv_both",
            "kv_load_failure_policy": "recompute",
            "kv_connector_extra_config": {
                "kv_hole_recovery_execution": "batched_segment",
                "kv_hole_recovery_group_size": 4,
                "kv_hole_recovery_ranged_forward_impl": ranged_forward_impl,
                "skip_failed_sync_forward": True,
            },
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
        "--max-num-batched-tokens",
        "8192",
        "--gpu-memory-utilization",
        "0.9",
        "--enforce-eager",
        "--no-async-scheduling",
        "--no-enable-prefix-caching",
        "--kv-transfer-config",
        kv_config,
    ]
    return shlex.join(values)


def build_server_environment(
    lmcache_config: Path, *, profile_decode: bool = False
) -> dict[str, str]:
    environment = os.environ.copy()
    environment["LMCACHE_CONFIG_FILE"] = str(lmcache_config.resolve())
    environment.update(SERVER_ENV_OVERRIDES)
    if profile_decode:
        environment["KV_HOLE_PROFILE_DECODE"] = "1"
    else:
        environment.pop("KV_HOLE_PROFILE_DECODE", None)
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
    concurrency: int = 1,
) -> None:
    preflight_requests = [request]
    for peer_index in range(1, concurrency):
        preflight_requests.append(
            replace(request, request_id=f"{request.request_id}-peer{peer_index}")
        )
    write_fault_spec(fault_spec_path, {"enabled": False})
    warmup = prefixed_requests(preflight_requests, "preflight-warmup")
    warmup_result = asyncio.run(
        run_pass(
            warmup,
            api_url,
            model,
            concurrency,
            0.0,
            extra_body_for_mode("normal"),
        )
    )
    if not all(value.success for value in warmup_result):
        raise RuntimeError("preflight warmup failed")
    quiesce(quiesce_seconds)

    start_offset = server_log.stat().st_size
    write_fault_spec(
        fault_spec_path,
        fault_spec_for_mode("two_stage", fault_pattern, seed=0, rate=0.0),
    )
    measured = prefixed_requests(preflight_requests, "preflight-two-stage")
    result = asyncio.run(
        run_pass(
            measured,
            api_url,
            model,
            concurrency,
            0.0,
            extra_body_for_mode("two_stage"),
        )
    )
    write_fault_spec(fault_spec_path, {"enabled": False})
    quiesce(quiesce_seconds)
    text = read_log_slice(server_log, start_offset)
    metrics = parse_log_metrics(
        text, {value.request_id: value.prompt_tokens for value in measured}
    )
    preflight_log = output_dir / "logs" / "preflight.log"
    preflight_log.parent.mkdir(parents=True, exist_ok=True)
    preflight_log.write_text(text)
    (output_dir / "preflight.json").write_text(
        json.dumps(
            {
                "scenario": scenario,
                "fault_pattern": fault_pattern,
                "requests": [asdict(value) for value in result],
                "recovery_metrics": metrics,
            },
            indent=2,
            sort_keys=True,
        )
    )
    if (
        not all(value.success for value in result)
        or metrics["disk_injected_failures"] == 0
        or metrics["hole_count"] == 0
        or any(
            metrics.get("recovery_rounds_by_request", {}).get(value.request_id, 0) < 1
            for value in measured
        )
        or not 0 < metrics.get("initial_forward_skipped", 0) <= len(measured)
        or metrics.get("ranged_profile_mismatches")
    ):
        raise RuntimeError("two-stage preflight did not exercise recovery")


async def send_batched_completion_probe(
    *,
    prompts: list[str],
    request_id: str,
    api_url: str,
    model: str,
    max_tokens: int,
    extra_body: dict[str, Any],
) -> dict[str, Any]:
    """Send one OpenAI request that expands into multiple engine requests."""
    if aiohttp is None:
        raise RuntimeError("aiohttp is required for service preflight")
    headers = {"Content-Type": "application/json", "x-request-id": request_id}
    if api_key := os.environ.get("OPENAI_API_KEY"):
        headers["Authorization"] = f"Bearer {api_key}"
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompts,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
        **extra_body,
    }
    outputs = ["" for _ in prompts]
    output_token_ids: list[list[int]] = [[] for _ in prompts]
    first_token_s: list[float | None] = [None for _ in prompts]
    started = time.perf_counter()
    timeout = aiohttp.ClientTimeout(total=6 * 60 * 60)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.post(api_url, json=payload, headers=headers) as response:
            if response.status != 200:
                text = await response.text()
                raise RuntimeError(f"batched preflight HTTP {response.status}: {text}")
            buffer = ""
            async for raw in response.content.iter_any():
                buffer += raw.decode("utf-8", errors="ignore")
                while "\n\n" in buffer:
                    message, buffer = buffer.split("\n\n", 1)
                    message = message.strip()
                    if not message.startswith("data: "):
                        continue
                    data = message.removeprefix("data: ").strip()
                    if data == "[DONE]":
                        continue
                    chunk = json.loads(data)
                    for choice in chunk.get("choices") or ():
                        index = int(choice["index"])
                        text = choice.get("text") or ""
                        if text and first_token_s[index] is None:
                            first_token_s[index] = time.perf_counter() - started
                        outputs[index] += text
                        output_token_ids[index].extend(choice.get("token_ids") or ())
    return {
        "request_id": request_id,
        "success": all(value is not None for value in first_token_s),
        "first_token_s": first_token_s,
        "latency_s": time.perf_counter() - started,
        "outputs": outputs,
        "output_token_ids": output_token_ids,
    }


def run_pipelined_recovery_preflight(
    *,
    request: BenchRequest,
    api_url: str,
    model: str,
    fault_spec_path: Path,
    server_log: Path,
    output_dir: Path,
    quiesce_seconds: float,
    fault_pattern: str,
    scenario: str,
) -> None:
    """Compare one pipelined request exactly with full recomputation."""
    stable_repeat_count = 8192 if scenario == "raid0" else 1024
    prompt = request.prompt + "\n\n" + " A" * stable_repeat_count

    def probe(name: str, mode: str) -> dict[str, Any]:
        return asyncio.run(
            send_batched_completion_probe(
                prompts=[prompt],
                request_id=name,
                api_url=api_url,
                model=model,
                max_tokens=request.max_tokens,
                extra_body=extra_body_for_mode(mode),
            )
        )

    write_fault_spec(fault_spec_path, {"enabled": False})
    warmup = probe(f"pipeline-warmup-{scenario}", "normal")
    if not warmup["success"]:
        raise RuntimeError(f"{scenario} pipeline warmup failed")
    quiesce(quiesce_seconds)

    fault = fault_spec_for_mode("two_stage", fault_pattern, seed=0, rate=0.0)
    write_fault_spec(fault_spec_path, fault)
    full_recompute = probe(f"pipeline-full-recompute-{scenario}", "full_recompute")
    if not full_recompute["success"]:
        raise RuntimeError(f"{scenario} pipeline full-recompute probe failed")
    quiesce(quiesce_seconds)

    start_offset = server_log.stat().st_size
    request_id = f"pipeline-two-stage-{scenario}"
    two_stage = probe(request_id, "two_stage")
    write_fault_spec(fault_spec_path, {"enabled": False})
    quiesce(quiesce_seconds)
    if not two_stage["success"]:
        raise RuntimeError(f"{scenario} pipeline recovery probe failed")
    if any(
        len(value) != request.max_tokens
        for value in (
            full_recompute["output_token_ids"][0],
            two_stage["output_token_ids"][0],
        )
    ):
        raise RuntimeError(f"{scenario} pipeline preflight returned incomplete tokens")
    if two_stage["output_token_ids"] != full_recompute["output_token_ids"]:
        raise RuntimeError(
            f"{scenario} pipelined recovery token IDs differ from full recompute"
        )

    text = read_log_slice(server_log, start_offset)
    canonical_id = f"{request_id}-0"
    metrics = parse_log_metrics(
        text, {canonical_id: request.prompt_tokens + stable_repeat_count}
    )
    log_path = output_dir / "logs" / "preflight.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(text)
    (output_dir / "preflight.json").write_text(
        json.dumps(
            {
                "scenario": scenario,
                "fault_pattern": fault_pattern,
                "warmup": warmup,
                "full_recompute": full_recompute,
                "two_stage": two_stage,
                "token_ids_match_full_recompute": True,
                "recovery_metrics": metrics,
            },
            indent=2,
            sort_keys=True,
        )
    )
    if (
        metrics["disk_injected_failures"] == 0
        or metrics["hole_count"] == 0
        or not metrics.get("pipeline_profiles")
        or metrics.get("initial_forward_skipped", 0) != 1
    ):
        raise RuntimeError(f"{scenario} pipeline preflight did not exercise recovery")


def run_batched_ranged_preflight(
    *,
    request: BenchRequest,
    api_url: str,
    model: str,
    fault_spec_path: Path,
    server_log: Path,
    output_dir: Path,
    quiesce_seconds: float,
    fault_pattern: str,
    scenario: str,
    max_num_batched_tokens: int = 8192,
) -> None:
    """Exercise multi-request packing and sliced fairness in a live service."""
    # Open-ended benchmark questions can have near-tied greedy logits: two
    # identical requests in the same full-recompute batch have been observed
    # to diverge after a few dozen tokens. Keep the real long context (and its
    # cache/fault shape), but end it with an unambiguous repeated completion
    # pattern so 128-token exact matching is a meaningful correctness oracle.
    stable_repeat_count = 8192 if scenario == "raid0" else 1024
    stable_prompt = request.prompt + "\n\n" + " A" * stable_repeat_count
    prompts = [stable_prompt, stable_prompt]

    async def run_probe(name: str, mode: str) -> dict[str, Any]:
        return await send_batched_completion_probe(
            prompts=prompts,
            request_id=name,
            api_url=api_url,
            model=model,
            max_tokens=request.max_tokens,
            extra_body=extra_body_for_mode(mode),
        )

    write_fault_spec(fault_spec_path, {"enabled": False})
    warmup = asyncio.run(run_probe(f"batched-warmup-{scenario}", "normal"))
    if not warmup["success"]:
        raise RuntimeError(f"{scenario} batched warmup failed")
    quiesce(quiesce_seconds)

    fault = fault_spec_for_mode("two_stage", fault_pattern, seed=0, rate=0.0)
    write_fault_spec(fault_spec_path, fault)
    full_recompute = asyncio.run(
        run_probe(f"batched-full-recompute-{scenario}", "full_recompute")
    )
    if not full_recompute["success"]:
        raise RuntimeError(f"{scenario} batched full-recompute probe failed")
    if any(
        len(value) != request.max_tokens for value in full_recompute["output_token_ids"]
    ):
        raise RuntimeError(f"{scenario} full-recompute returned incomplete token IDs")
    if len({tuple(value) for value in full_recompute["output_token_ids"]}) != 1:
        raise RuntimeError(
            f"{scenario} full-recompute reference is not deterministic across "
            "identical batched prompts"
        )
    quiesce(quiesce_seconds)

    start_offset = server_log.stat().st_size
    two_stage_base_id = f"batched-two-stage-{scenario}"
    two_stage = asyncio.run(run_probe(two_stage_base_id, "two_stage"))
    write_fault_spec(fault_spec_path, {"enabled": False})
    quiesce(quiesce_seconds)
    if not two_stage["success"]:
        raise RuntimeError(f"{scenario} batched two-stage probe failed")
    if any(len(value) != request.max_tokens for value in two_stage["output_token_ids"]):
        raise RuntimeError(f"{scenario} two-stage returned incomplete token IDs")
    if two_stage["output_token_ids"] != full_recompute["output_token_ids"]:
        mismatch_details = []
        for index, (expected, actual) in enumerate(
            zip(full_recompute["outputs"], two_stage["outputs"], strict=True)
        ):
            first_difference = next(
                (
                    offset
                    for offset, (left, right) in enumerate(
                        zip(expected, actual, strict=False)
                    )
                    if left != right
                ),
                min(len(expected), len(actual)),
            )
            mismatch_details.append(
                {
                    "choice_index": index,
                    "first_character_difference": first_difference,
                    "full_recompute_length": len(expected),
                    "two_stage_length": len(actual),
                    "full_recompute_token_ids": full_recompute["output_token_ids"][
                        index
                    ],
                    "two_stage_token_ids": two_stage["output_token_ids"][index],
                    "full_recompute_context": expected[
                        max(0, first_difference - 40) : first_difference + 80
                    ],
                    "two_stage_context": actual[
                        max(0, first_difference - 40) : first_difference + 80
                    ],
                }
            )
        mismatch_path = output_dir / "batched-preflight-output-mismatch.json"
        mismatch_path.write_text(
            json.dumps(
                {
                    "scenario": scenario,
                    "full_recompute": full_recompute,
                    "two_stage": two_stage,
                    "mismatches": mismatch_details,
                },
                indent=2,
                sort_keys=True,
            )
        )
        raise RuntimeError(
            f"{scenario} batched two-stage output differs from full recompute; "
            f"details: {mismatch_path}; mismatches={mismatch_details}"
        )

    expected_ids = [f"{two_stage_base_id}-{index}" for index in range(len(prompts))]
    text = read_log_slice(server_log, start_offset)
    metrics = parse_log_metrics(
        text,
        {
            request_id: request.prompt_tokens + stable_repeat_count
            for request_id in expected_ids
        },
    )
    slices_by_request = metrics.get("ranged_slices_by_request") or {}
    for request_id in expected_ids:
        slices = slices_by_request.get(request_id) or []
        if not slices:
            raise RuntimeError(f"missing batched ranged slice for {request_id}")
        plan = (metrics.get("hole_recovery_plans") or {}).get(request_id)
        if plan is None:
            raise RuntimeError(f"missing batched recovery plan for {request_id}")
        expected_tokens = sum(end - start for start, end in plan["holes"])
        if (
            metrics.get("ranged_tokens_by_request", {}).get(request_id)
            != expected_tokens
        ):
            raise RuntimeError(f"batched ranged token mismatch for {request_id}")

    common_steps = set.intersection(
        *(
            {int(value["step_id"]) for value in slices_by_request[request_id]}
            for request_id in expected_ids
        )
    )
    multi_request_same_step = bool(common_steps)
    if (
        multi_request_same_step
        and scenario == "one-hole"
        and any(len(slices_by_request[request_id]) != 1 for request_id in expected_ids)
    ):
        raise RuntimeError("one-hole batched preflight did not finish in one step")
    total_hole_tokens = sum(
        metrics["ranged_tokens_by_request"][request_id] for request_id in expected_ids
    )
    if total_hole_tokens > max_num_batched_tokens and any(
        len(slices_by_request[request_id]) < 2 for request_id in expected_ids
    ):
        raise RuntimeError(f"{scenario} did not fairly slice both large recoveries")
    if any(
        step.get("ranged_token_count", 0) > max_num_batched_tokens
        for step in metrics.get("profile_steps", [])
    ):
        raise RuntimeError(f"{scenario} batched ranged step exceeds token budget")
    if metrics.get("ranged_profile_mismatches"):
        raise RuntimeError(f"{scenario} batched TP ranged profile mismatch")

    log_path = output_dir / "logs" / "batched-preflight.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(text)
    (output_dir / "batched-preflight.json").write_text(
        json.dumps(
            {
                "scenario": scenario,
                "warmup": warmup,
                "full_recompute": full_recompute,
                "two_stage": two_stage,
                "multi_request_same_step": multi_request_same_step,
                "recovery_metrics": metrics,
            },
            indent=2,
            sort_keys=True,
        )
    )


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
            failures_per_rank = sum(max(0, (chunks - 1) // 2) for chunks in full_chunks)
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
    parser.add_argument(
        "--profile-decode",
        action="store_true",
        help=(
            "opt in to per-decode-step EngineCore and CUDA timing; disabled "
            "by default because CUDA events and logging add measurement overhead"
        ),
    )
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
    environment = build_server_environment(
        args.lmcache_config, profile_decode=args.profile_decode
    )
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
