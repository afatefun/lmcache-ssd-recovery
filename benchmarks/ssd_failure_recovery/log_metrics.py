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
LOAD_STATUS_RE = re.compile(
    r"KV_HOLE_LOAD_STATUS step_id=(\d+) tp_rank=(\d+) "
    r"load_status_check_us=([0-9.]+) failed=(True|False)"
)
INITIAL_FORWARD_SKIPPED_RE = re.compile(
    r"KV_HOLE_RECOVERY initial_forward_skipped step_id=(\d+)"
)
RANGED_PROFILE_RE = re.compile(
    r"KV_HOLE_RANGED_PROFILE step_id=(\d+) tp_rank=(\d+) "
    r"request_id=(\S+) execution_id=(\d+) ranged_hole_count=(\d+) "
    r"ranged_token_count=(\d+) ranged_group_count=(\d+) "
    r"group_start_index=(\d+) group_end_index=(\d+) "
    r"total_group_count=(\d+) is_final_slice=(True|False) ranges=(\S+) "
    r"ranged_qkv_ms=([0-9.]+) ranged_kv_scatter_ms=([0-9.]+) "
    r"ranged_attention_ms=([0-9.]+) ranged_output_mlp_ms=([0-9.]+) "
    r"ranged_forward_ms=([0-9.]+) ranged_recovery_rounds=(\d+)"
    r"(?: ranged_forward_impl=(\w+) ranged_breakdown_available=(0|1))?"
)
PIPELINE_COMPLETE_RE = re.compile(
    r"KV_HOLE_PIPELINE recovery_complete request_id=(\S+) execution_id=(\d+) "
    r"holes=(\[.*?\]) loaded_ranges=(\[.*?\]) recoverable_end=(\d+) "
    r"recomputed_tokens=(\d+) group_count=(\d+)"
)
PIPELINE_PROFILE_RE = re.compile(
    r"KV_HOLE_PIPELINE_PROFILE step_id=(\d+) tp_rank=(\d+) "
    r"request_id=(\S+) execution_id=(\d+) pipeline_group_count=(\d+) "
    r"pipeline_group_tokens=(\d+) pipeline_wait_for_read_ms=([0-9.]+) "
    r"pipeline_wait_for_copy_ms=([0-9.]+) "
    r"pipeline_read_forward_overlap_ms=([0-9.]+) "
    r"pipeline_copy_forward_overlap_ms=([0-9.]+) "
    r"pipeline_startup_ms=([0-9.]+) "
    r"pipeline_ssd_read_start_ns=(\d+) pipeline_ssd_read_end_ns=(\d+) "
    r"pipeline_gpu_copy_start_ns=(\d+) pipeline_gpu_copy_end_ns=(\d+) "
    r"pipeline_forward_start_ns=(\d+) pipeline_forward_end_ns=(\d+) "
    r"pipeline_drain_ms=([0-9.]+)"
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
    pipeline_completions: dict[str, dict[str, Any]] = {}
    for match in PIPELINE_COMPLETE_RE.finditer(text):
        (
            request_id,
            execution_id,
            raw_holes,
            raw_loaded,
            raw_recoverable_end,
            recomputed_tokens,
            group_count,
        ) = match.groups()
        request_id = _canonical_request_id(request_id, known_request_ids)
        completion = {
            "execution_id": int(execution_id),
            "holes": [tuple(value) for value in ast.literal_eval(raw_holes)],
            "loaded_ranges": [
                tuple(value) for value in ast.literal_eval(raw_loaded)
            ],
            "recoverable_end": int(raw_recoverable_end),
            "recomputed_tokens": int(recomputed_tokens),
            "group_count": int(group_count),
        }
        pipeline_completions[request_id] = completion
        plans[request_id] = {
            "holes": completion["holes"],
            "loaded_ranges": completion["loaded_ranges"],
            "recoverable_end": completion["recoverable_end"],
        }

    pipeline_profiles: list[dict[str, Any]] = []
    for match in PIPELINE_PROFILE_RE.finditer(text):
        values = match.groups()
        pipeline_profiles.append(
            {
                "step_id": int(values[0]),
                "tp_rank": int(values[1]),
                "request_id": _canonical_request_id(values[2], known_request_ids),
                "execution_id": int(values[3]),
                "pipeline_group_count": int(values[4]),
                "pipeline_group_tokens": int(values[5]),
                "pipeline_wait_for_read_ms": float(values[6]),
                "pipeline_wait_for_copy_ms": float(values[7]),
                "pipeline_read_forward_overlap_ms": float(values[8]),
                "pipeline_copy_forward_overlap_ms": float(values[9]),
                "pipeline_startup_ms": float(values[10]),
                "pipeline_ssd_read_start_ns": int(values[11]),
                "pipeline_ssd_read_end_ns": int(values[12]),
                "pipeline_gpu_copy_start_ns": int(values[13]),
                "pipeline_gpu_copy_end_ns": int(values[14]),
                "pipeline_forward_start_ns": int(values[15]),
                "pipeline_forward_end_ns": int(values[16]),
                "pipeline_drain_ms": float(values[17]),
            }
        )
    pipeline_timing_names = (
        "pipeline_wait_for_read_ms",
        "pipeline_wait_for_copy_ms",
        "pipeline_read_forward_overlap_ms",
        "pipeline_copy_forward_overlap_ms",
        "pipeline_startup_ms",
        "pipeline_drain_ms",
    )
    pipeline_profile_timings = {
        name: _timing_stats([float(value[name]) for value in pipeline_profiles])
        for name in pipeline_timing_names
    }

    recovery_rounds_by_request: dict[str, int] = {}
    for request_id in pipeline_completions:
        # The scheduler transaction is atomic even when the worker executes
        # several internal range groups.
        recovery_rounds_by_request[request_id] = 1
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

    load_status_steps: dict[int, dict[int, float]] = {}
    for raw_step_id, raw_rank, raw_us, _failed in LOAD_STATUS_RE.findall(text):
        load_status_steps.setdefault(int(raw_step_id), {})[int(raw_rank)] = float(
            raw_us
        )
    initial_forward_skipped_steps = {
        int(step_id) for step_id in INITIAL_FORWARD_SKIPPED_RE.findall(text)
    }

    ranged_steps: dict[int, dict[int, dict[str, dict[str, Any]]]] = {}
    for match in RANGED_PROFILE_RE.finditer(text):
        (
            raw_step_id,
            raw_rank,
            request_id,
            raw_execution_id,
            raw_hole_count,
            raw_token_count,
            raw_group_count,
            raw_group_start,
            raw_group_end,
            raw_total_groups,
            raw_is_final,
            raw_ranges,
            raw_qkv_ms,
            raw_scatter_ms,
            raw_attention_ms,
            raw_output_mlp_ms,
            raw_forward_ms,
            raw_rounds,
            raw_forward_impl,
            raw_breakdown_available,
        ) = match.groups()
        step_id = int(raw_step_id)
        rank = int(raw_rank)
        request_id = _canonical_request_id(request_id, known_request_ids)
        ranged_steps.setdefault(step_id, {}).setdefault(rank, {})[request_id] = {
            "request_id": request_id,
            "execution_id": int(raw_execution_id),
            "ranged_hole_count": int(raw_hole_count),
            "ranged_token_count": int(raw_token_count),
            "ranged_group_count": int(raw_group_count),
            "group_start_index": int(raw_group_start),
            "group_end_index": int(raw_group_end),
            "total_group_count": int(raw_total_groups),
            "is_final_slice": raw_is_final == "True",
            "ranges": [
                tuple(map(int, value.split(":"))) for value in raw_ranges.split(",")
            ],
            "ranged_qkv_ms": float(raw_qkv_ms),
            "ranged_kv_scatter_ms": float(raw_scatter_ms),
            "ranged_attention_ms": float(raw_attention_ms),
            "ranged_output_mlp_ms": float(raw_output_mlp_ms),
            "ranged_forward_ms": float(raw_forward_ms),
            "ranged_recovery_rounds": int(raw_rounds),
            "ranged_forward_impl": raw_forward_impl or "model",
            "ranged_breakdown_available": (
                raw_breakdown_available != "0"
                if raw_breakdown_available is not None
                else True
            ),
        }

    ranged_tokens_by_request: dict[str, int] = {}
    ranged_holes_by_request: dict[str, int] = {}
    ranged_slices_by_request: dict[str, list[dict[str, Any]]] = {}
    ranged_profile_mismatches: list[dict[str, Any]] = []
    for step_id, ranks in ranged_steps.items():
        request_ids = {
            request_id for requests in ranks.values() for request_id in requests
        }
        for request_id in request_ids:
            rank_values = [
                requests[request_id]
                for requests in ranks.values()
                if request_id in requests
            ]
            signatures = {
                (
                    value["execution_id"],
                    value["ranged_hole_count"],
                    value["ranged_token_count"],
                    value["ranged_group_count"],
                    value["group_start_index"],
                    value["group_end_index"],
                    value["total_group_count"],
                    value["is_final_slice"],
                    tuple(value["ranges"]),
                    value["ranged_forward_impl"],
                )
                for value in rank_values
            }
            if len(rank_values) != len(ranks) or len(signatures) != 1:
                ranged_profile_mismatches.append(
                    {
                        "step_id": step_id,
                        "request_id": request_id,
                        "worker_ranks": sorted(ranks),
                    }
                )
            representative = rank_values[0]
            recovery_rounds_by_request[request_id] = (
                recovery_rounds_by_request.get(request_id, 0)
                + representative["ranged_recovery_rounds"]
            )
            ranged_tokens_by_request[request_id] = (
                ranged_tokens_by_request.get(request_id, 0)
                + representative["ranged_token_count"]
            )
            ranged_holes_by_request[request_id] = (
                ranged_holes_by_request.get(request_id, 0)
                + representative["ranged_hole_count"]
            )
            ranged_slices_by_request.setdefault(request_id, []).append(
                {
                    "step_id": step_id,
                    "execution_id": representative["execution_id"],
                    "group_start_index": representative["group_start_index"],
                    "group_end_index": representative["group_end_index"],
                    "total_group_count": representative["total_group_count"],
                    "is_final_slice": representative["is_final_slice"],
                    "ranges": representative["ranges"],
                }
            )
    for slices in ranged_slices_by_request.values():
        slices.sort(key=lambda value: (value["group_start_index"], value["step_id"]))

    profile_steps: list[dict[str, Any]] = []
    for step_id, engine in sorted(engine_steps.items()):
        ranks = worker_steps.get(step_id, {})
        step = dict(engine)
        step["worker_ranks"] = sorted(
            set(ranks)
            | set(load_status_steps.get(step_id, {}))
            | set(ranged_steps.get(step_id, {}))
        )
        for metric in (
            "prepare_input_cpu_us",
            "prepare_input_gpu_ms",
            "forward_cuda_ms",
        ):
            step[metric] = max(
                (rank_values[metric] for rank_values in ranks.values()),
                default=math.nan,
            )
        ranged_ranks = ranged_steps.get(step_id, {})
        ranged_rank_events = [
            value for requests in ranged_ranks.values() for value in requests.values()
        ]
        for metric in (
            "ranged_qkv_ms",
            "ranged_kv_scatter_ms",
            "ranged_attention_ms",
            "ranged_output_mlp_ms",
            "ranged_forward_ms",
        ):
            step[metric] = max(
                (
                    rank_values[metric]
                    for rank_values in ranged_rank_events
                    if metric == "ranged_forward_ms"
                    or rank_values["ranged_breakdown_available"]
                ),
                default=math.nan,
            )
        step["ranged_forward_impls"] = sorted(
            {value["ranged_forward_impl"] for value in ranged_rank_events}
        )
        step["load_status_check_us"] = max(
            load_status_steps.get(step_id, {}).values(), default=math.nan
        )
        if ranged_ranks:
            representative_rank = ranged_ranks[min(ranged_ranks)]
            for metric in (
                "ranged_hole_count",
                "ranged_token_count",
                "ranged_group_count",
                "ranged_recovery_rounds",
            ):
                step[metric] = sum(
                    value[metric] for value in representative_rank.values()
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
        "load_status_check_us",
        "ranged_qkv_ms",
        "ranged_kv_scatter_ms",
        "ranged_attention_ms",
        "ranged_output_mlp_ms",
        "ranged_forward_ms",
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
                    if step["phase"] == phase and not math.isnan(float(step[metric]))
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
        "pipelined_recovery_completions": pipeline_completions,
        "pipeline_profiles": pipeline_profiles,
        "pipeline_profile_timings": pipeline_profile_timings,
        "hole_count": sum(len(plan["holes"]) for plan in plans.values()),
        "hole_tokens": hole_tokens,
        "skipped_suffix_tokens": skipped_suffix_tokens,
        "recompute_tokens": recompute_tokens,
        "recovery_rounds": sum(recovery_rounds_by_request.values()),
        "recovery_rounds_by_request": recovery_rounds_by_request,
        "ranged_tokens_by_request": ranged_tokens_by_request,
        "ranged_holes_by_request": ranged_holes_by_request,
        "ranged_slices_by_request": ranged_slices_by_request,
        "ranged_profile_mismatches": ranged_profile_mismatches,
        "initial_forward_skipped": len(initial_forward_skipped_steps),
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
