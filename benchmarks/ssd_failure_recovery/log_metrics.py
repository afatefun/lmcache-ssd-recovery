#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Parse structured and recovery logs emitted during one benchmark pass."""

from __future__ import annotations

import ast
import json
import math
import re
from typing import Any


SSD_READ_RE = re.compile(
    r"SSD_BENCH_READ status=(\w+) bytes=(\d+) seconds=([0-9.]+)"
    r"(?: io_mode=(\w+) tp_rank=(-?\d+))?"
)
RETRIEVE_RE = re.compile(
    r"KV_BENCH_RETRIEVE req_id=(\S+) retrieved_tokens=(\d+) "
    r"required_tokens=(\d+) total_tokens=(\d+) gpu_load_bytes=(\d+) "
    r"retrieve_seconds=([0-9.]+) gpu_load_seconds=([0-9.]+)"
    r"(?: tp_rank=(-?\d+))?"
)
PLAN_RE = re.compile(
    r"Registered KV hole recovery plan for request (\S+): holes=(\[.*?\]), "
    r"loaded_ranges=(\[.*?\]), recoverable_end=(\d+)"
)
ADVANCE_RE = re.compile(
    r"Advanced request (\S+) across loaded KV suffix to (\d+) tokens"
)
ENGINE_PROFILE_RE = re.compile(
    r"KV_HOLE_PROFILE_ENGINE step_id=(\d+) phase=(\w+) "
    r"schedule_us=([0-9.]+) model_execute_wait_ms=([0-9.]+) "
    r"output_update_us=([0-9.]+) round_wall_ms=([0-9.]+) "
    r"recovery_control_us=([0-9.]+) total_tokens=(\d+) "
    r"request_ids=(\S*) recovery=(\{.*\})"
)
WORKER_PROFILE_RE = re.compile(
    r"KV_HOLE_PROFILE_WORKER step_id=(\d+) tp_rank=(\d+) phase=(\w+) "
    r"prepare_input_cpu_us=([0-9.]+) prepare_input_gpu_ms=([0-9.]+) "
    r"forward_cuda_ms=([0-9.]+) total_tokens=(\d+) "
    r"request_ids=(\S*) scheduled=(\S*)"
)


def _range_tokens(ranges: list[tuple[int, int]]) -> int:
    return sum(end - start for start, end in ranges)


def _percentile(values: list[float], pct: int) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = pct / 100 * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def _timing_stats(values: list[float]) -> dict[str, float | int]:
    return {
        "count": len(values),
        "sum": sum(values),
        "p50": _percentile(values, 50),
        "p95": _percentile(values, 95),
        "p99": _percentile(values, 99),
        "max": max(values) if values else math.nan,
    }


def _canonical_request_id(request_id: str, known_ids: set[str]) -> str:
    stripped = request_id.removeprefix("cmpl-")
    matches = [
        candidate
        for candidate in known_ids
        if stripped == candidate or stripped.startswith(candidate + "-")
    ]
    return max(matches, key=len) if matches else request_id


def parse_log_metrics(
    text: str,
    request_prompt_tokens: dict[str, int] | None = None,
) -> dict[str, Any]:
    request_prompt_tokens = request_prompt_tokens or {}
    known_request_ids = set(request_prompt_tokens)

    disk_success_count = 0
    disk_failure_count = 0
    disk_error_count = 0
    disk_read_bytes = 0
    disk_read_seconds = 0.0
    disk_io_modes: dict[str, int] = {}
    for status, raw_bytes, raw_seconds, io_mode, _tp_rank in SSD_READ_RE.findall(text):
        if io_mode:
            disk_io_modes[io_mode] = disk_io_modes.get(io_mode, 0) + 1
        if status == "success":
            disk_success_count += 1
            disk_read_bytes += int(raw_bytes)
            disk_read_seconds += float(raw_seconds)
        elif status == "injected_failure":
            disk_failure_count += 1
        elif status == "error":
            disk_error_count += 1

    gpu_load_bytes = 0
    gpu_load_seconds = 0.0
    retrieve_seconds = 0.0
    retrieved_tokens_by_request: dict[str, int] = {}
    retrieve_by_request_rank: dict[tuple[str, int], tuple[float, float]] = {}
    retrieve_events = 0
    for match in RETRIEVE_RE.finditer(text):
        (
            request_id,
            retrieved_tokens,
            _required_tokens,
            _total_tokens,
            raw_gpu_bytes,
            raw_retrieve_seconds,
            raw_gpu_seconds,
            raw_tp_rank,
        ) = match.groups()
        request_id = _canonical_request_id(request_id, known_request_ids)
        tp_rank = int(raw_tp_rank) if raw_tp_rank is not None else -1
        retrieve_events += 1
        gpu_load_bytes += int(raw_gpu_bytes)
        retrieve_seconds += float(raw_retrieve_seconds)
        gpu_load_seconds += float(raw_gpu_seconds)
        retrieved_tokens_by_request[request_id] = max(
            retrieved_tokens_by_request.get(request_id, 0), int(retrieved_tokens)
        )
        retrieve_by_request_rank[(request_id, tp_rank)] = (
            float(raw_retrieve_seconds) * 1000,
            float(raw_gpu_seconds) * 1000,
        )

    retrieve_critical_ms: list[float] = []
    gpu_load_critical_ms: list[float] = []
    for request_id in {key[0] for key in retrieve_by_request_rank}:
        rank_values = [
            value
            for (candidate, _rank), value in retrieve_by_request_rank.items()
            if candidate == request_id
        ]
        retrieve_critical_ms.append(max(value[0] for value in rank_values))
        gpu_load_critical_ms.append(max(value[1] for value in rank_values))

    plans: dict[str, dict[str, Any]] = {}
    for match in PLAN_RE.finditer(text):
        request_id, raw_holes, raw_loaded, raw_recoverable_end = match.groups()
        request_id = _canonical_request_id(request_id, known_request_ids)
        holes = [tuple(value) for value in ast.literal_eval(raw_holes)]
        loaded_ranges = [tuple(value) for value in ast.literal_eval(raw_loaded)]
        plans[request_id] = {
            "holes": holes,
            "loaded_ranges": loaded_ranges,
            "recoverable_end": int(raw_recoverable_end),
        }

    recovery_rounds_by_request: dict[str, int] = {}
    for request_id, _end in ADVANCE_RE.findall(text):
        request_id = _canonical_request_id(request_id, known_request_ids)
        recovery_rounds_by_request[request_id] = (
            recovery_rounds_by_request.get(request_id, 0) + 1
        )

    engine_steps: dict[int, dict[str, Any]] = {}
    for match in ENGINE_PROFILE_RE.finditer(text):
        (
            raw_step_id,
            phase,
            schedule_us,
            model_execute_wait_ms,
            output_update_us,
            round_wall_ms,
            recovery_control_us,
            total_tokens,
            request_ids,
            recovery,
        ) = match.groups()
        step_id = int(raw_step_id)
        engine_steps[step_id] = {
            "step_id": step_id,
            "phase": phase,
            "schedule_us": float(schedule_us),
            "model_execute_wait_ms": float(model_execute_wait_ms),
            "output_update_us": float(output_update_us),
            "round_wall_ms": float(round_wall_ms),
            "recovery_control_us": float(recovery_control_us),
            "total_tokens": int(total_tokens),
            "request_ids": request_ids.split(",") if request_ids else [],
            "recovery": json.loads(recovery),
        }

    worker_steps: dict[int, dict[int, dict[str, Any]]] = {}
    for match in WORKER_PROFILE_RE.finditer(text):
        (
            raw_step_id,
            raw_rank,
            phase,
            prepare_input_cpu_us,
            prepare_input_gpu_ms,
            forward_cuda_ms,
            total_tokens,
            request_ids,
            scheduled,
        ) = match.groups()
        step_id = int(raw_step_id)
        rank = int(raw_rank)
        worker_steps.setdefault(step_id, {})[rank] = {
            "phase": phase,
            "prepare_input_cpu_us": float(prepare_input_cpu_us),
            "prepare_input_gpu_ms": float(prepare_input_gpu_ms),
            "forward_cuda_ms": float(forward_cuda_ms),
            "total_tokens": int(total_tokens),
            "request_ids": request_ids.split(",") if request_ids else [],
            "scheduled": scheduled,
        }

    profile_steps: list[dict[str, Any]] = []
    for step_id, engine in sorted(engine_steps.items()):
        ranks = worker_steps.get(step_id, {})
        step = dict(engine)
        step["worker_ranks"] = sorted(ranks)
        for metric in (
            "prepare_input_cpu_us",
            "prepare_input_gpu_ms",
            "forward_cuda_ms",
        ):
            step[metric] = max(
                (rank_values[metric] for rank_values in ranks.values()),
                default=math.nan,
            )
        profile_steps.append(step)

    profile_metric_names = (
        "schedule_us",
        "model_execute_wait_ms",
        "output_update_us",
        "round_wall_ms",
        "recovery_control_us",
        "prepare_input_cpu_us",
        "prepare_input_gpu_ms",
        "forward_cuda_ms",
    )
    profile_timings = {
        metric: _timing_stats(
            [
                float(step[metric])
                for step in profile_steps
                if not math.isnan(float(step[metric]))
            ]
        )
        for metric in profile_metric_names
    }
    profile_timings_by_phase = {
        phase: {
            metric: _timing_stats(
                [
                    float(step[metric])
                    for step in profile_steps
                    if step["phase"] == phase
                    and not math.isnan(float(step[metric]))
                ]
            )
            for metric in profile_metric_names
        }
        for phase in sorted({step["phase"] for step in profile_steps})
    }

    hole_tokens = sum(_range_tokens(plan["holes"]) for plan in plans.values())
    skipped_suffix_tokens = sum(
        _range_tokens(plan["loaded_ranges"]) for plan in plans.values()
    )
    recompute_tokens = 0
    expected_cached_tokens = 0
    for request_id, prompt_tokens in request_prompt_tokens.items():
        expected_cached_tokens += prompt_tokens // 256 * 256
        plan = plans.get(request_id)
        if plan is not None:
            recompute_tokens += _range_tokens(plan["holes"])
            recompute_tokens += max(0, prompt_tokens - plan["recoverable_end"])
        else:
            recompute_tokens += max(
                0, prompt_tokens - retrieved_tokens_by_request.get(request_id, 0)
            )

    return {
        "disk_successful_reads": disk_success_count,
        "disk_injected_failures": disk_failure_count,
        "disk_read_errors": disk_error_count,
        "disk_io_modes": disk_io_modes,
        "logical_disk_read_bytes": disk_read_bytes,
        "logical_disk_read_seconds": disk_read_seconds,
        "effective_disk_read_bytes_per_s": (
            disk_read_bytes / disk_read_seconds if disk_read_seconds > 0 else 0.0
        ),
        "retrieve_events": retrieve_events,
        "kv_retrieve_critical_ms": _timing_stats(retrieve_critical_ms),
        "kv_retrieve_critical_ms_values": retrieve_critical_ms,
        "gpu_kv_load_critical_ms": _timing_stats(gpu_load_critical_ms),
        "gpu_kv_load_critical_ms_values": gpu_load_critical_ms,
        "retrieve_seconds_sum": retrieve_seconds,
        "gpu_load_bytes": gpu_load_bytes,
        "gpu_load_seconds": gpu_load_seconds,
        "gpu_load_bytes_per_s": (
            gpu_load_bytes / gpu_load_seconds if gpu_load_seconds > 0 else 0.0
        ),
        "retrieved_tokens_by_request": retrieved_tokens_by_request,
        "hole_recovery_plans": plans,
        "hole_count": sum(len(plan["holes"]) for plan in plans.values()),
        "hole_tokens": hole_tokens,
        "skipped_suffix_tokens": skipped_suffix_tokens,
        "recompute_tokens": recompute_tokens,
        "recovery_rounds": sum(recovery_rounds_by_request.values()),
        "recovery_rounds_by_request": recovery_rounds_by_request,
        "expected_cached_tokens": expected_cached_tokens,
        "suffix_reuse_ratio": (
            skipped_suffix_tokens / expected_cached_tokens
            if expected_cached_tokens > 0
            else 0.0
        ),
        "profile_steps": profile_steps,
        "profile_timings": profile_timings,
        "profile_timings_by_phase": profile_timings_by_phase,
        "profile_missing_worker_steps": [
            step["step_id"] for step in profile_steps if len(step["worker_ranks"]) < 2
        ],
    }
