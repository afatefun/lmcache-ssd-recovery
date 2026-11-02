#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Summarize SSD failure recovery benchmark result JSON files."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

PERCENTILES = (50, 90, 95, 99)


def percentile(values: list[float], pct: int) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def _load(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return json.load(f)


def timing_stats(values: list[float]) -> dict[str, float | int]:
    return {
        "count": len(values),
        "sum": sum(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "max": max(values) if values else math.nan,
    }


def summarize_paths(paths: list[Path]) -> dict[str, Any]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    io_groups: dict[tuple[str, str], dict[str, float]] = defaultdict(
        lambda: {"read_bytes": 0.0, "seconds": 0.0}
    )
    recovery_groups: dict[tuple[str, str], dict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )
    profile_groups: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    phase_profile_groups: dict[tuple[str, str], dict[str, dict[str, list[float]]]] = (
        defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    )
    run_meta: list[dict[str, Any]] = []
    for path in paths:
        payload = _load(path)
        mode = str(payload.get("mode", "unknown"))
        run_meta.append(
            {
                "path": str(path),
                "mode": mode,
                "started_at": payload.get("started_at"),
                "finished_at": payload.get("finished_at"),
            }
        )
        payload_requests = payload.get("requests", [])
        payload_dataset = str(
            (payload_requests[0].get("dataset") if payload_requests else None)
            or payload.get("dataset")
            or "unknown"
        )
        delta = payload.get("proc_io_delta") or {}
        key = (mode, payload_dataset)
        io_groups[key]["read_bytes"] += float(delta.get("read_bytes") or 0)
        io_groups[key]["seconds"] += float(payload.get("measured_seconds") or 0)
        recovery = payload.get("recovery_metrics") or {}
        for metric in (
            "disk_successful_reads",
            "disk_injected_failures",
            "logical_disk_read_bytes",
            "logical_disk_read_seconds",
            "retrieve_seconds_sum",
            "gpu_load_bytes",
            "gpu_load_seconds",
            "hole_count",
            "hole_tokens",
            "skipped_suffix_tokens",
            "recompute_tokens",
            "recovery_rounds",
            "initial_forward_skipped",
            "expected_cached_tokens",
        ):
            recovery_groups[key][metric] += float(recovery.get(metric) or 0)
        profile_groups[key]["kv_retrieve_critical_ms"].extend(
            float(value) for value in recovery.get("kv_retrieve_critical_ms_values", [])
        )
        profile_groups[key]["gpu_kv_load_critical_ms"].extend(
            float(value) for value in recovery.get("gpu_kv_load_critical_ms_values", [])
        )
        for step in recovery.get("profile_steps", []):
            phase = str(step.get("phase") or "unknown")
            for metric in (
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
                "ranged_hole_count",
                "ranged_token_count",
                "ranged_group_count",
                "ranged_recovery_rounds",
            ):
                value = step.get(metric)
                if value is None or math.isnan(float(value)):
                    continue
                profile_groups[key][metric].append(float(value))
                phase_profile_groups[key][phase][metric].append(float(value))
        for request in payload_requests:
            dataset = str(request.get("dataset") or payload.get("dataset") or "unknown")
            groups[(mode, dataset)].append(request)

    summaries = []
    for (mode, dataset), requests in sorted(groups.items()):
        successful = [r for r in requests if r.get("success")]
        ttfts = [float(r["ttft_s"]) for r in successful if r.get("ttft_s") is not None]
        e2es = [
            float(r["latency_s"]) for r in successful if r.get("latency_s") is not None
        ]
        output_tokens = sum(int(r.get("output_tokens") or 0) for r in successful)
        total_latency = sum(e2es)
        io = io_groups.get((mode, dataset), {})
        recovery = recovery_groups.get((mode, dataset), {})
        profile = profile_groups.get((mode, dataset), {})
        phase_profiles = phase_profile_groups.get((mode, dataset), {})
        read_bytes = float(io.get("read_bytes") or 0)
        measured_seconds = float(io.get("seconds") or 0)
        row: dict[str, Any] = {
            "mode": mode,
            "dataset": dataset,
            "requests": len(requests),
            "successes": len(successful),
            "errors": len(requests) - len(successful),
            "output_tokens": output_tokens,
            "output_tokens_per_s": (
                output_tokens / measured_seconds if measured_seconds > 0 else math.nan
            ),
            "mean_request_output_tokens_per_s": (
                output_tokens / total_latency if total_latency > 0 else math.nan
            ),
            "goodput_requests_per_s": (
                len(successful) / measured_seconds if measured_seconds > 0 else math.nan
            ),
            "measured_seconds": measured_seconds,
            "ssd_read_gb": read_bytes / (1024**3),
            "ssd_read_gb_per_s": (
                read_bytes / (1024**3) / measured_seconds
                if measured_seconds > 0
                else math.nan
            ),
            "logical_kv_read_gb": recovery.get("logical_disk_read_bytes", 0.0)
            / (1024**3),
            "effective_kv_read_gb_per_s": (
                recovery.get("logical_disk_read_bytes", 0.0)
                / (1024**3)
                / recovery.get("logical_disk_read_seconds", 0.0)
                if recovery.get("logical_disk_read_seconds", 0.0) > 0
                else math.nan
            ),
            "gpu_kv_load_gb": recovery.get("gpu_load_bytes", 0.0) / (1024**3),
            "gpu_kv_load_gb_per_s": (
                recovery.get("gpu_load_bytes", 0.0)
                / (1024**3)
                / recovery.get("gpu_load_seconds", 0.0)
                if recovery.get("gpu_load_seconds", 0.0) > 0
                else math.nan
            ),
            "disk_successful_reads": int(recovery.get("disk_successful_reads", 0.0)),
            "disk_injected_failures": int(recovery.get("disk_injected_failures", 0.0)),
            "hole_count": int(recovery.get("hole_count", 0.0)),
            "hole_tokens": int(recovery.get("hole_tokens", 0.0)),
            "recompute_tokens": int(recovery.get("recompute_tokens", 0.0)),
            "skipped_suffix_tokens": int(recovery.get("skipped_suffix_tokens", 0.0)),
            "recovery_rounds": int(recovery.get("recovery_rounds", 0.0)),
            "initial_forward_skipped": int(
                recovery.get("initial_forward_skipped", 0.0)
            ),
            "suffix_reuse_ratio": (
                recovery.get("skipped_suffix_tokens", 0.0)
                / recovery.get("expected_cached_tokens", 0.0)
                if recovery.get("expected_cached_tokens", 0.0) > 0
                else 0.0
            ),
            "profile_timings": {
                metric: timing_stats(values) for metric, values in profile.items()
            },
            "profile_timings_by_phase": {
                phase: {
                    metric: timing_stats(values) for metric, values in metrics.items()
                }
                for phase, metrics in phase_profiles.items()
            },
        }
        for pct in PERCENTILES:
            row[f"ttft_p{pct}_s"] = percentile(ttfts, pct)
            row[f"e2e_p{pct}_s"] = percentile(e2es, pct)
        summaries.append(row)

    by_dataset = defaultdict(dict)
    for row in summaries:
        by_dataset[row["dataset"]][row["mode"]] = row
    comparisons = []
    for dataset, modes in sorted(by_dataset.items()):
        normal = modes.get("normal")
        if not normal:
            continue
        for mode in ("full_recompute", "two_stage"):
            row = modes.get(mode)
            if not row:
                continue
            comparisons.append(
                {
                    "dataset": dataset,
                    "mode": mode,
                    "ttft_p95_slowdown": _ratio(
                        row.get("ttft_p95_s"), normal.get("ttft_p95_s")
                    ),
                    "e2e_p95_slowdown": _ratio(
                        row.get("e2e_p95_s"), normal.get("e2e_p95_s")
                    ),
                }
            )

    return {"runs": run_meta, "summaries": summaries, "comparisons": comparisons}


def _ratio(value: Any, base: Any) -> float:
    try:
        value = float(value)
        base = float(base)
    except (TypeError, ValueError):
        return math.nan
    if base <= 0 or math.isnan(value) or math.isnan(base):
        return math.nan
    return value / base


def format_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "| mode | dataset | requests | success | "
        "TTFT p50/p95/p99 (s) | E2E p50/p95/p99 (s) | "
        "output tok/s | goodput req/s | KV read GB/s | GPU load GB/s | "
        "recompute/skipped tok | holes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["summaries"]:
        lines.append(
            (
                "| {mode} | {dataset} | {requests} | {successes} | "
                "{ttft50:.4f}/{ttft95:.4f}/{ttft99:.4f} | "
                "{e2e50:.4f}/{e2e95:.4f}/{e2e99:.4f} | "
                "{tokps:.2f} | {goodput:.4f} | {kvread:.3f} | {gpuload:.3f} | "
                "{recompute}/{skipped} | {holes} |"
            ).format(
                mode=row["mode"],
                dataset=row["dataset"],
                requests=row["requests"],
                successes=row["successes"],
                ttft50=row["ttft_p50_s"],
                ttft95=row["ttft_p95_s"],
                ttft99=row["ttft_p99_s"],
                e2e50=row["e2e_p50_s"],
                e2e95=row["e2e_p95_s"],
                e2e99=row["e2e_p99_s"],
                tokps=row["output_tokens_per_s"],
                goodput=row["goodput_requests_per_s"],
                kvread=row.get("effective_kv_read_gb_per_s", math.nan),
                gpuload=row.get("gpu_kv_load_gb_per_s", math.nan),
                recompute=row.get("recompute_tokens", 0),
                skipped=row.get("skipped_suffix_tokens", 0),
                holes=row.get("hole_count", 0),
            )
        )
    if summary["comparisons"]:
        lines.extend(
            [
                "",
                "| mode | dataset | TTFT p95 slowdown | E2E p95 slowdown |",
                "|---|---:|---:|---:|",
            ]
        )
        for row in summary["comparisons"]:
            lines.append(
                "| {mode} | {dataset} | {ttft:.3f}x | {e2e:.3f}x |".format(
                    mode=row["mode"],
                    dataset=row["dataset"],
                    ttft=row["ttft_p95_slowdown"],
                    e2e=row["e2e_p95_slowdown"],
                )
            )
    if summary["summaries"]:
        lines.extend(
            [
                "",
                "| mode | dataset | phase | steps | retrieve p50/p95/p99 ms | "
                "GPU load p50/p95/p99 ms | schedule p50/p95/p99 us | "
                "recovery ctl sum us | prepare CPU p50/p95/p99 us | "
                "prepare GPU p50/p95/p99 ms | forward p50/p95/p99 ms | "
                "model wait p50/p95/p99 ms | output update p50/p95/p99 us | "
                "round p50/p95/p99 ms |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in summary["summaries"]:
            all_timings = row.get("profile_timings", {})
            retrieve = all_timings.get("kv_retrieve_critical_ms", {})
            gpu_load = all_timings.get("gpu_kv_load_critical_ms", {})
            for phase, timings in sorted(
                row.get("profile_timings_by_phase", {}).items()
            ):
                schedule = timings.get("schedule_us", {})
                recovery = timings.get("recovery_control_us", {})
                prepare_cpu = timings.get("prepare_input_cpu_us", {})
                prepare_gpu = timings.get("prepare_input_gpu_ms", {})
                forward = timings.get("forward_cuda_ms", {})
                model_wait = timings.get("model_execute_wait_ms", {})
                update = timings.get("output_update_us", {})
                round_wall = timings.get("round_wall_ms", {})

                def triple(metric: dict[str, Any]) -> str:
                    return "{:.3f}/{:.3f}/{:.3f}".format(
                        metric.get("p50", math.nan),
                        metric.get("p95", math.nan),
                        metric.get("p99", math.nan),
                    )

                lines.append(
                    "| {mode} | {dataset} | {phase} | {steps} | {retrieve} | "
                    "{gpu_load} | {schedule} | {recovery_sum:.3f} | "
                    "{prepare_cpu} | {prepare_gpu} | {forward} | {model_wait} | "
                    "{update} | {round_wall} |".format(
                        mode=row["mode"],
                        dataset=row["dataset"],
                        phase=phase,
                        steps=int(round_wall.get("count", 0)),
                        retrieve=triple(retrieve),
                        gpu_load=triple(gpu_load),
                        schedule=triple(schedule),
                        recovery_sum=recovery.get("sum", math.nan),
                        prepare_cpu=triple(prepare_cpu),
                        prepare_gpu=triple(prepare_gpu),
                        forward=triple(forward),
                        model_wait=triple(model_wait),
                        update=triple(update),
                        round_wall=triple(round_wall),
                    )
                )
        lines.extend(
            [
                "",
                "| mode | dataset | initial forward skipped | "
                "load status p50/p95/p99 us | "
                "ranged QKV p50/p95/p99 ms | scatter p50/p95/p99 ms | "
                "attention p50/p95/p99 ms | output+MLP p50/p95/p99 ms | "
                "ranged forward p50/p95/p99 ms |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in summary["summaries"]:
            timings = row.get("profile_timings", {})

            def ranged_triple(name: str, timings=timings) -> str:
                metric = timings.get(name, {})
                return "{:.3f}/{:.3f}/{:.3f}".format(
                    metric.get("p50", math.nan),
                    metric.get("p95", math.nan),
                    metric.get("p99", math.nan),
                )

            lines.append(
                "| {mode} | {dataset} | {skipped} | {status} | {qkv} | "
                "{scatter} | {attention} | {output_mlp} | {forward} |".format(
                    mode=row["mode"],
                    dataset=row["dataset"],
                    skipped=row.get("initial_forward_skipped", 0),
                    status=ranged_triple("load_status_check_us"),
                    qkv=ranged_triple("ranged_qkv_ms"),
                    scatter=ranged_triple("ranged_kv_scatter_ms"),
                    attention=ranged_triple("ranged_attention_ms"),
                    output_mlp=ranged_triple("ranged_output_mlp_ms"),
                    forward=ranged_triple("ranged_forward_ms"),
                )
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, default=None)
    args = parser.parse_args()

    summary = summarize_paths(args.results)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2, sort_keys=True))
    markdown = format_markdown(summary)
    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(markdown + "\n")
    print(markdown)


if __name__ == "__main__":
    main()
