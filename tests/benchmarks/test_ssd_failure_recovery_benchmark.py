# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

# Third Party
import pytest
import torch

# First Party
from lmcache.utils import CacheEngineKey
from lmcache.v1.config import is_kv_hole_recovery_enabled
from lmcache.v1.storage_backend.local_disk_backend import LocalDiskBackend

BENCH_DIR = Path(__file__).resolve().parents[2] / "benchmarks" / "ssd_failure_recovery"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_prepare_dataset_converts_leval_style_jsonl(tmp_path: Path) -> None:
    prepare_dataset = _load_module("prepare_dataset", BENCH_DIR / "prepare_dataset.py")
    source = tmp_path / "leval_task.jsonl"
    source.write_text(
        json.dumps(
            {
                "context": "A long document.",
                "question": "What happened?",
                "task": "qa",
            }
        )
        + "\n"
    )
    output = tmp_path / "prepared.jsonl"

    rows = prepare_dataset.convert_dataset(
        [source], output, "leval", max_tokens=32, model=None, limit=None, seed=0
    )

    assert len(rows) == 1
    assert rows[0]["dataset"] == "leval"
    assert rows[0]["max_tokens"] == 32
    assert "A long document" in rows[0]["prompt"]
    assert output.exists()


def test_summarize_results_reports_mode_comparisons(tmp_path: Path) -> None:
    summarize_results = _load_module(
        "summarize_results", BENCH_DIR / "summarize_results.py"
    )
    normal = tmp_path / "normal.json"
    two_stage = tmp_path / "two_stage.json"
    normal.write_text(
        json.dumps(
            {
                "mode": "normal",
                "measured_seconds": 1.0,
                "requests": [
                    {
                        "dataset": "leval",
                        "success": True,
                        "ttft_s": 1.0,
                        "latency_s": 2.0,
                        "output_tokens": 4,
                    }
                ],
            }
        )
    )
    two_stage.write_text(
        json.dumps(
            {
                "mode": "two_stage",
                "measured_seconds": 2.0,
                "requests": [
                    {
                        "dataset": "leval",
                        "success": True,
                        "ttft_s": 1.5,
                        "latency_s": 3.0,
                        "output_tokens": 4,
                    }
                ],
            }
        )
    )

    summary = summarize_results.summarize_paths([normal, two_stage])

    assert len(summary["summaries"]) == 2
    assert summary["comparisons"][0]["mode"] == "two_stage"
    assert summary["comparisons"][0]["ttft_p95_slowdown"] == 1.5
    rows = {row["mode"]: row for row in summary["summaries"]}
    assert rows["normal"]["output_tokens_per_s"] == 4.0
    assert rows["two_stage"]["output_tokens_per_s"] == 2.0
    assert rows["normal"]["goodput_requests_per_s"] == 1.0


def test_run_profile_dry_run_writes_fault_spec_and_results(tmp_path: Path) -> None:
    dataset = tmp_path / "requests.jsonl"
    output = tmp_path / "result.json"
    fault_spec = tmp_path / "fault.json"
    dataset.write_text(
        json.dumps(
            {
                "request_id": "r0",
                "prompt": "hello",
                "max_tokens": 1,
                "dataset": "loogle",
                "task": "qa",
                "prompt_tokens": 1,
            }
        )
        + "\n"
    )

    subprocess.run(
        [
            sys.executable,
            str(BENCH_DIR / "run_profile.py"),
            "--dataset",
            str(dataset),
            "--output",
            str(output),
            "--mode",
            "two_stage",
            "--model",
            "dummy-model",
            "--fault-spec-path",
            str(fault_spec),
            "--fault-pattern",
            "multiple",
            "--dry-run",
        ],
        check=True,
    )

    payload = json.loads(output.read_text())
    spec = json.loads(fault_spec.read_text())
    assert payload["mode"] == "two_stage"
    assert payload["requests"][0]["success"] is True
    assert spec["enabled"] is True
    assert spec["fail_chunk_indices"] == [1, 3]


def test_run_profile_full_recompute_is_lmcache_prefix_only_mode(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "requests.jsonl"
    output = tmp_path / "result.json"
    fault_spec = tmp_path / "fault.json"
    dataset.write_text(
        json.dumps(
            {
                "request_id": "r0",
                "prompt": "hello",
                "max_tokens": 1,
                "dataset": "leval",
                "task": "qa",
                "prompt_tokens": 1,
            }
        )
        + "\n"
    )

    subprocess.run(
        [
            sys.executable,
            str(BENCH_DIR / "run_profile.py"),
            "--dataset",
            str(dataset),
            "--output",
            str(output),
            "--mode",
            "full_recompute",
            "--model",
            "dummy-model",
            "--fault-spec-path",
            str(fault_spec),
            "--fault-pattern",
            "middle",
            "--dry-run",
        ],
        check=True,
    )

    payload = json.loads(output.read_text())
    spec = json.loads(fault_spec.read_text())
    assert payload["mode"] == "full_recompute"
    assert payload["requires_lmcache_connector"] is True
    assert "contiguous prefix" in payload["mode_semantics"]
    assert "suffix chunks after the hole are not reused" in payload["mode_semantics"]
    assert spec == {"enabled": True, "fail_chunk_indices": [1], "seed": 0}


def test_local_disk_fault_spec_matches_chunk_hash() -> None:
    backend = object.__new__(LocalDiskBackend)
    backend._fault_spec_path = None
    backend._fault_spec_mtime = None
    backend._fault_spec = {
        "enabled": True,
        "fail_chunk_hashes": ["1234"],
    }
    backend._fault_read_counter = 0
    backend._fault_key_ordinals = {}
    key = CacheEngineKey(
        model_name="test_model",
        world_size=1,
        worker_id=0,
        chunk_hash=1234,
        dtype=torch.bfloat16,
    )

    assert backend._should_inject_read_failure(key) is True


def test_local_disk_fault_spec_matches_request_chunk_index() -> None:
    backend = object.__new__(LocalDiskBackend)
    backend._fault_spec_path = None
    backend._fault_spec_mtime = None
    backend._fault_spec = {
        "enabled": True,
        "fail_chunk_indices": [1],
    }
    backend._fault_read_counter = 0
    backend._fault_key_ordinals = {}
    key0 = CacheEngineKey(
        model_name="test_model",
        world_size=1,
        worker_id=0,
        chunk_hash=1234,
        dtype=torch.bfloat16,
    )
    key1 = CacheEngineKey(
        model_name="test_model",
        world_size=1,
        worker_id=0,
        chunk_hash=5678,
        dtype=torch.bfloat16,
    )
    backend._fault_key_request_indices = {
        key0.to_string(): 0,
        key1.to_string(): 1,
    }
    backend._fault_key_request_lengths = {
        key0.to_string(): 2,
        key1.to_string(): 2,
    }

    assert backend._should_inject_read_failure(key0) is False
    assert backend._should_inject_read_failure(key1) is True


def test_fault_chunk_registration_is_isolated_between_requests() -> None:
    backend = object.__new__(LocalDiskBackend)
    backend._fault_spec_path = None
    backend._fault_spec_mtime = None
    backend._fault_spec = {
        "enabled": True,
        "fail_chunk_indices": [1],
    }
    backend._fault_read_counter = 0
    backend._fault_key_ordinals = {}
    backend._fault_key_request_indices = {}
    backend._fault_key_request_lengths = {}
    backend._fault_lock = None

    def make_key(chunk_hash: int) -> CacheEngineKey:
        return CacheEngineKey(
            model_name="test_model",
            world_size=1,
            worker_id=0,
            chunk_hash=chunk_hash,
            dtype=torch.bfloat16,
        )

    request_a = [make_key(1000), make_key(1001), make_key(1002)]
    request_b = [make_key(2000), make_key(2001), make_key(2002)]
    backend.register_fault_request_chunks(
        [(key, index, len(request_a)) for index, key in enumerate(request_a)]
    )
    backend.register_fault_request_chunks(
        [(key, index, len(request_b)) for index, key in enumerate(request_b)]
    )

    assert [backend._should_inject_read_failure(key) for key in request_a] == [
        False,
        True,
        False,
    ]
    assert [backend._should_inject_read_failure(key) for key in request_b] == [
        False,
        True,
        False,
    ]


def test_local_disk_fault_spec_disabled() -> None:
    backend = object.__new__(LocalDiskBackend)
    backend._fault_spec_path = None
    backend._fault_spec_mtime = None
    backend._fault_spec = {"enabled": False, "fail_rate": 1.0}
    backend._fault_read_counter = 0
    backend._fault_key_ordinals = {}
    backend._fault_key_request_indices = {}
    backend._fault_key_request_lengths = {}
    key = CacheEngineKey(
        model_name="test_model",
        world_size=1,
        worker_id=0,
        chunk_hash=5678,
        dtype=torch.bfloat16,
    )

    assert backend._should_inject_read_failure(key) is False


def test_local_disk_fault_spec_matches_raid0_even_chunks() -> None:
    backend = object.__new__(LocalDiskBackend)
    backend._fault_spec_path = None
    backend._fault_spec_mtime = None
    backend._fault_spec = {
        "enabled": True,
        "fail_chunk_index_modulo": 2,
        "fail_chunk_index_remainder": 1,
    }
    backend._fault_read_counter = 0
    backend._fault_key_ordinals = {}
    backend._fault_key_request_indices = {}
    backend._fault_key_request_lengths = {}
    backend._fault_lock = None
    keys = [
        CacheEngineKey(
            model_name="test_model",
            world_size=1,
            worker_id=0,
            chunk_hash=1000 + index,
            dtype=torch.bfloat16,
        )
        for index in range(7)
    ]
    backend.register_fault_request_chunks(
        [(key, index, len(keys)) for index, key in enumerate(keys)]
    )

    assert [backend._should_inject_read_failure(key) for key in keys] == [
        False,
        True,
        False,
        True,
        False,
        True,
        False,
    ]


def test_request_recovery_override_is_capability_gated() -> None:
    enabled = type("Config", (), {"enable_kv_hole_recovery": True})()
    disabled = type("Config", (), {"enable_kv_hole_recovery": False})()

    assert is_kv_hole_recovery_enabled(enabled) is True
    assert (
        is_kv_hole_recovery_enabled(enabled, {"lmcache.enable_kv_hole_recovery": False})
        is False
    )
    assert (
        is_kv_hole_recovery_enabled(enabled, {"lmcache.enable_kv_hole_recovery": True})
        is True
    )
    assert (
        is_kv_hole_recovery_enabled(disabled, {"lmcache.enable_kv_hole_recovery": True})
        is False
    )


def test_recovery_override_does_not_change_cache_key() -> None:
    prefix_only = CacheEngineKey(
        model_name="test_model",
        world_size=2,
        worker_id=0,
        chunk_hash=1234,
        dtype=torch.bfloat16,
        request_configs={"lmcache.enable_kv_hole_recovery": False},
    )
    two_stage = CacheEngineKey(
        model_name="test_model",
        world_size=2,
        worker_id=0,
        chunk_hash=1234,
        dtype=torch.bfloat16,
        request_configs={"lmcache.enable_kv_hole_recovery": True},
    )

    assert prefix_only == two_stage
    assert hash(prefix_only) == hash(two_stage)
    assert prefix_only.to_string() == two_stage.to_string()


def test_log_metrics_separate_disk_reads_from_suffix_reuse() -> None:
    log_metrics = _load_module("log_metrics", BENCH_DIR / "log_metrics.py")
    text = "\n".join(
        [
            "SSD_BENCH_READ status=success bytes=100 seconds=0.25 key=a",
            "SSD_BENCH_READ status=success bytes=100 seconds=0.25 key=b",
            "SSD_BENCH_READ status=injected_failure bytes=0 seconds=0 key=c",
            "KV_BENCH_RETRIEVE req_id=run-r0 retrieved_tokens=6 "
            "required_tokens=10 total_tokens=10 gpu_load_bytes=120 "
            "retrieve_seconds=1.0 gpu_load_seconds=0.5",
            "Registered KV hole recovery plan for request run-r0: "
            "holes=[(2, 4), (6, 8)], loaded_ranges=[(4, 6), (8, 10)], "
            "recoverable_end=10",
            "Advanced request run-r0 across loaded KV suffix to 6 tokens",
        ]
    )

    metrics = log_metrics.parse_log_metrics(text, {"run-r0": 10})

    assert metrics["logical_disk_read_bytes"] == 200
    assert metrics["gpu_load_bytes"] == 120
    assert metrics["disk_injected_failures"] == 1
    assert metrics["hole_count"] == 2
    assert metrics["hole_tokens"] == 4
    assert metrics["skipped_suffix_tokens"] == 4
    assert metrics["recompute_tokens"] == 4
    assert metrics["recovery_rounds"] == 1


def test_log_metrics_joins_profile_steps_and_normalizes_request_ids() -> None:
    log_metrics = _load_module("log_metrics_profile", BENCH_DIR / "log_metrics.py")
    request_id = "leval-two_stage-r1-request-0"
    internal_id = f"cmpl-{request_id}-0-deadbeef"
    recovery = json.dumps(
        {
            internal_id: {
                "computed_before": 256,
                "computed_start": 256,
                "computed_end": 512,
                "hole_start": 256,
                "hole_end": 512,
                "advanced_suffix_tokens": 0,
                "scheduled_tokens": 256,
            }
        },
        separators=(",", ":"),
        sort_keys=True,
    )
    text = "\n".join(
        [
            "SSD_BENCH_READ status=success bytes=4096 seconds=0.001 "
            "io_mode=odirect tp_rank=0 key=a",
            f"KV_BENCH_RETRIEVE req_id={internal_id} retrieved_tokens=768 "
            "required_tokens=1024 total_tokens=1024 gpu_load_bytes=8192 "
            "retrieve_seconds=0.010 gpu_load_seconds=0.004 tp_rank=0",
            f"KV_BENCH_RETRIEVE req_id={internal_id} retrieved_tokens=768 "
            "required_tokens=1024 total_tokens=1024 gpu_load_bytes=8192 "
            "retrieve_seconds=0.012 gpu_load_seconds=0.003 tp_rank=1",
            f"Registered KV hole recovery plan for request {internal_id}: "
            "holes=[(256, 512)], loaded_ranges=[(512, 1024)], "
            "recoverable_end=1024",
            "KV_HOLE_PROFILE_WORKER step_id=7 tp_rank=0 phase=hole_recompute "
            "prepare_input_cpu_us=10 prepare_input_gpu_ms=2 "
            "forward_cuda_ms=5 total_tokens=256 request_ids=x scheduled=x:256",
            "KV_HOLE_PROFILE_WORKER step_id=7 tp_rank=1 phase=hole_recompute "
            "prepare_input_cpu_us=12 prepare_input_gpu_ms=3 "
            "forward_cuda_ms=6 total_tokens=256 request_ids=x scheduled=x:256",
            "KV_HOLE_LOAD_STATUS step_id=6 tp_rank=0 "
            "load_status_check_us=7 failed=True",
            "KV_HOLE_LOAD_STATUS step_id=6 tp_rank=1 "
            "load_status_check_us=9 failed=True",
            "KV_HOLE_RECOVERY initial_forward_skipped step_id=6",
            "KV_HOLE_RECOVERY initial_forward_skipped step_id=6",
            f"KV_HOLE_RANGED_PROFILE step_id=7 tp_rank=0 request_id={internal_id} "
            "execution_id=2 ranged_hole_count=1 ranged_token_count=256 "
            "ranged_group_count=1 group_start_index=0 group_end_index=1 "
            "total_group_count=1 is_final_slice=True ranges=256:512 "
            "ranged_qkv_ms=1 ranged_kv_scatter_ms=2 "
            "ranged_attention_ms=3 ranged_output_mlp_ms=4 "
            "ranged_forward_ms=11 ranged_recovery_rounds=1",
            f"KV_HOLE_RANGED_PROFILE step_id=7 tp_rank=1 request_id={internal_id} "
            "execution_id=2 ranged_hole_count=1 ranged_token_count=256 "
            "ranged_group_count=1 group_start_index=0 group_end_index=1 "
            "total_group_count=1 is_final_slice=True ranges=256:512 "
            "ranged_qkv_ms=1.5 ranged_kv_scatter_ms=2.5 "
            "ranged_attention_ms=3.5 ranged_output_mlp_ms=4.5 "
            "ranged_forward_ms=12 ranged_recovery_rounds=1",
            "KV_HOLE_PROFILE_ENGINE step_id=6 phase=initial_kv_load "
            "schedule_us=10 model_execute_wait_ms=7 output_update_us=2 "
            "round_wall_ms=20 recovery_control_us=0 total_tokens=0 "
            f"request_ids={internal_id} recovery={{}}",
            "KV_HOLE_PROFILE_ENGINE step_id=7 phase=hole_recompute "
            "schedule_us=20 model_execute_wait_ms=8 output_update_us=30 "
            "round_wall_ms=9 recovery_control_us=4 total_tokens=256 "
            f"request_ids={internal_id} recovery={recovery}",
        ]
    )

    metrics = log_metrics.parse_log_metrics(text, {request_id: 1100})

    assert request_id in metrics["hole_recovery_plans"]
    assert metrics["recompute_tokens"] == 332
    assert metrics["disk_io_modes"] == {"odirect": 1}
    assert metrics["kv_retrieve_critical_ms"]["p50"] == 12
    assert metrics["gpu_kv_load_critical_ms"]["p50"] == 4
    assert metrics["profile_steps"][0]["worker_ranks"] == [0, 1]
    assert metrics["profile_steps"][0]["load_status_check_us"] == 9
    assert metrics["profile_steps"][1]["forward_cuda_ms"] == 6
    assert metrics["profile_steps"][1]["ranged_forward_ms"] == 12
    assert metrics["profile_steps"][1]["ranged_token_count"] == 256
    assert metrics["recovery_rounds"] == 1
    assert metrics["initial_forward_skipped"] == 1
    assert metrics["profile_missing_worker_steps"] == []


def test_log_metrics_aggregates_opt_in_decode_steps() -> None:
    log_metrics = _load_module("log_metrics_decode", BENCH_DIR / "log_metrics.py")
    text = "\n".join(
        [
            "KV_HOLE_PROFILE_ENGINE step_id=20 phase=decode "
            "schedule_us=15 model_execute_wait_ms=9 output_update_us=4 "
            "round_wall_ms=10 recovery_control_us=0 total_tokens=2 "
            "request_ids=req-a,req-b recovery={}",
            "KV_HOLE_PROFILE_WORKER step_id=20 tp_rank=0 phase=decode "
            "prepare_input_cpu_us=11 prepare_input_gpu_ms=1.5 "
            "forward_cuda_ms=6 total_tokens=2 request_ids=req-a,req-b "
            "scheduled=req-a:1,req-b:1",
            "KV_HOLE_PROFILE_WORKER step_id=20 tp_rank=1 phase=decode "
            "prepare_input_cpu_us=13 prepare_input_gpu_ms=2.5 "
            "forward_cuda_ms=7 total_tokens=2 request_ids=req-a,req-b "
            "scheduled=req-a:1,req-b:1",
        ]
    )

    metrics = log_metrics.parse_log_metrics(text)

    step = metrics["profile_steps"][0]
    assert step["phase"] == "decode"
    assert step["worker_ranks"] == [0, 1]
    assert step["prepare_input_cpu_us"] == 13
    assert step["prepare_input_gpu_ms"] == 2.5
    assert step["forward_cuda_ms"] == 7
    assert metrics["profile_timings_by_phase"]["decode"]["round_wall_ms"]["p50"] == 10
    assert metrics["profile_missing_worker_steps"] == []


def test_log_metrics_aggregates_multiple_ranged_requests_per_step() -> None:
    log_metrics = _load_module("log_metrics_multi", BENCH_DIR / "log_metrics.py")
    request_ids = ["run-r0", "run-r1"]
    lines = [
        f"Registered KV hole recovery plan for request {request_id}: "
        "holes=[(256, 512)], loaded_ranges=[(512, 768)], recoverable_end=768"
        for request_id in request_ids
    ]
    for rank in (0, 1):
        for index, request_id in enumerate(request_ids):
            lines.append(
                "KV_HOLE_RANGED_PROFILE step_id=9 "
                f"tp_rank={rank} request_id={request_id} execution_id={20 + index} "
                "ranged_hole_count=1 ranged_token_count=256 "
                "ranged_group_count=1 group_start_index=0 group_end_index=1 "
                "total_group_count=1 is_final_slice=True ranges=256:512 "
                "ranged_qkv_ms=1 "
                "ranged_kv_scatter_ms=2 ranged_attention_ms=3 "
                "ranged_output_mlp_ms=4 ranged_forward_ms=10 "
                "ranged_recovery_rounds=1"
            )
    lines.append(
        "KV_HOLE_PROFILE_ENGINE step_id=9 phase=hole_recompute "
        "schedule_us=20 model_execute_wait_ms=8 output_update_us=30 "
        "round_wall_ms=12 recovery_control_us=4 total_tokens=512 "
        "request_ids=run-r0,run-r1 recovery={}"
    )

    metrics = log_metrics.parse_log_metrics(
        "\n".join(lines), {request_id: 800 for request_id in request_ids}
    )

    assert metrics["recovery_rounds_by_request"] == {"run-r0": 1, "run-r1": 1}
    assert metrics["ranged_tokens_by_request"] == {"run-r0": 256, "run-r1": 256}
    assert metrics["ranged_holes_by_request"] == {"run-r0": 1, "run-r1": 1}
    assert metrics["ranged_slices_by_request"]["run-r0"] == [
        {
            "step_id": 9,
            "execution_id": 20,
            "group_start_index": 0,
            "group_end_index": 1,
            "total_group_count": 1,
            "is_final_slice": True,
            "ranges": [(256, 512)],
        }
    ]
    assert metrics["profile_steps"][0]["ranged_token_count"] == 512
    assert metrics["profile_steps"][0]["ranged_hole_count"] == 2
    assert metrics["profile_steps"][0]["ranged_forward_ms"] == 10
    assert metrics["ranged_profile_mismatches"] == []


def test_log_metrics_keeps_generic_forward_without_fake_component_timings() -> None:
    log_metrics = _load_module("log_metrics_generic", BENCH_DIR / "log_metrics.py")
    request_id = "run-generic"
    text = "\n".join(
        [
            f"Registered KV hole recovery plan for request {request_id}: "
            "holes=[(256, 512)], loaded_ranges=[(512, 768)], "
            "recoverable_end=768",
            "KV_HOLE_RANGED_PROFILE step_id=11 tp_rank=0 "
            f"request_id={request_id} execution_id=30 "
            "ranged_hole_count=1 ranged_token_count=256 "
            "ranged_group_count=1 group_start_index=0 group_end_index=1 "
            "total_group_count=1 is_final_slice=True ranges=256:512 "
            "ranged_qkv_ms=0 ranged_kv_scatter_ms=0 "
            "ranged_attention_ms=0 ranged_output_mlp_ms=0 "
            "ranged_forward_ms=9 ranged_recovery_rounds=1 "
            "ranged_forward_impl=generic ranged_breakdown_available=0",
            "KV_HOLE_PROFILE_ENGINE step_id=11 phase=hole_recompute "
            "schedule_us=1 model_execute_wait_ms=10 output_update_us=1 "
            "round_wall_ms=12 recovery_control_us=0 total_tokens=256 "
            f"request_ids={request_id} recovery={{}}",
        ]
    )

    metrics = log_metrics.parse_log_metrics(text, {request_id: 800})

    step = metrics["profile_steps"][0]
    assert step["ranged_forward_impls"] == ["generic"]
    assert step["ranged_forward_ms"] == 9
    assert math.isnan(step["ranged_qkv_ms"])
    assert metrics["profile_timings"]["ranged_qkv_ms"]["count"] == 0
    assert metrics["profile_timings"]["ranged_forward_ms"]["p50"] == 9


def test_log_metrics_parses_pipelined_recovery_timeline() -> None:
    log_metrics = _load_module("log_metrics_pipeline", BENCH_DIR / "log_metrics.py")
    text = "\n".join(
        [
            "KV_HOLE_PIPELINE recovery_complete request_id=run-r0 "
            "execution_id=3 holes=[(256, 512), (768, 1024)] "
            "loaded_ranges=[(512, 768), (1024, 1280)] "
            "recoverable_end=1280 recomputed_tokens=512 group_count=1 "
            "timestamp=1.0",
            "KV_HOLE_PIPELINE_PROFILE step_id=9 tp_rank=0 request_id=run-r0 "
            "execution_id=3 pipeline_group_count=1 pipeline_group_tokens=512 "
            "pipeline_wait_for_read_ms=2.0 pipeline_wait_for_copy_ms=3.0 "
            "pipeline_read_forward_overlap_ms=4.0 "
            "pipeline_copy_forward_overlap_ms=5.0 pipeline_startup_ms=6.0 "
            "pipeline_ssd_read_start_ns=10 pipeline_ssd_read_end_ns=20 "
            "pipeline_gpu_copy_start_ns=12 pipeline_gpu_copy_end_ns=21 "
            "pipeline_forward_start_ns=14 pipeline_forward_end_ns=19 "
            "pipeline_drain_ms=11.0",
        ]
    )

    metrics = log_metrics.parse_log_metrics(text, {"run-r0": 1280})

    assert metrics["hole_count"] == 2
    assert metrics["hole_tokens"] == 512
    assert metrics["skipped_suffix_tokens"] == 512
    assert metrics["pipelined_recovery_completions"]["run-r0"][
        "recomputed_tokens"
    ] == 512
    assert metrics["pipeline_profile_timings"][
        "pipeline_read_forward_overlap_ms"
    ]["sum"] == 4.0


def test_odirect_unaligned_read_fails_without_buffered_fallback() -> None:
    backend = object.__new__(LocalDiskBackend)
    backend.use_odirect = True
    backend.os_disk_bs = 4096
    backend._fault_spec_path = None
    backend._fault_spec_mtime = None
    backend._fault_spec = {"enabled": False}
    backend._fault_read_counter = 0
    backend._fault_key_ordinals = {}
    backend._fault_key_request_indices = {}
    backend._fault_key_request_lengths = {}
    backend._fault_lock = MagicMock()
    key = CacheEngineKey(
        model_name="model",
        world_size=1,
        worker_id=0,
        chunk_hash=123,
        dtype=torch.bfloat16,
    )

    with (
        patch("builtins.open") as buffered_open,
        pytest.raises(RuntimeError, match="not aligned"),
    ):
        backend.read_file(key, bytearray(1024), "/tmp/cache")

    buffered_open.assert_not_called()


def test_two_stage_suite_schedule_has_twelve_profile_passes() -> None:
    sys.path.insert(0, str(BENCH_DIR))
    try:
        suite = _load_module(
            "run_two_stage_suite_schedule", BENCH_DIR / "run_two_stage_suite.py"
        )
    finally:
        sys.path.remove(str(BENCH_DIR))

    schedule = suite.build_suite_schedule(3)

    assert len(schedule) == 12


def test_two_stage_suite_validates_decode_profile(tmp_path: Path) -> None:
    sys.path.insert(0, str(BENCH_DIR))
    try:
        suite = _load_module(
            "run_two_stage_suite_decode", BENCH_DIR / "run_two_stage_suite.py"
        )
    finally:
        sys.path.remove(str(BENCH_DIR))

    result = tmp_path / "result.json"
    result.write_text(
        json.dumps(
            {
                "recovery_metrics": {
                    "profile_timings_by_phase": {
                        "decode": {
                            "round_wall_ms": {"count": 3},
                            "forward_cuda_ms": {"count": 3},
                        }
                    },
                    "profile_missing_worker_steps": [],
                }
            }
        )
    )
    suite.validate_decode_profile(result)

    payload = json.loads(result.read_text())
    payload["recovery_metrics"]["profile_timings_by_phase"]["decode"][
        "forward_cuda_ms"
    ]["count"] = 2
    result.write_text(json.dumps(payload))
    with pytest.raises(RuntimeError, match="count mismatch"):
        suite.validate_decode_profile(result)


def test_consistent_matrix_schedule_has_36_profile_passes() -> None:
    sys.path.insert(0, str(BENCH_DIR))
    try:
        matrix = _load_module(
            "run_consistent_matrix", BENCH_DIR / "run_consistent_matrix.py"
        )
    finally:
        sys.path.remove(str(BENCH_DIR))
    config = matrix.load_config(
        Path(__file__).resolve().parents[3]
        / "Benchmark"
            / "results"
            / "parallel_two_request"
            / "configs"
            / "ssd_failure_recovery_matrix.json"
    )
    schedule = matrix.build_schedule(config)
    assert len(schedule) == 36
    assert {(dataset, scenario, mode) for _, dataset, scenario, mode in schedule} == {
        (dataset, scenario, mode)
        for dataset in ("leval", "loogle")
        for scenario in ("one-hole", "raid0")
        for mode in ("normal", "full_recompute", "two_stage")
    }
    assert {(dataset, scenario) for _repeat, dataset, scenario, _mode in schedule} == {
        (dataset, scenario)
        for dataset in ("leval", "loogle")
        for scenario in ("one-hole", "raid0")
    }


def test_sequential_baseline_schedule_has_twelve_profile_passes() -> None:
    sys.path.insert(0, str(BENCH_DIR))
    try:
        baseline = _load_module(
            "run_sequential_baseline", BENCH_DIR / "run_sequential_baseline.py"
        )
    finally:
        sys.path.remove(str(BENCH_DIR))
    schedule = baseline.build_schedule(3)
    assert len(schedule) == 12
    assert {(dataset, scenario) for _repeat, dataset, scenario in schedule} == {
        (dataset, scenario)
        for dataset in ("leval", "loogle")
        for scenario in ("one-hole", "raid0")
    }


def test_matrix_schedule_has_six_groups_per_repeat_and_rotates() -> None:
    sys.path.insert(0, str(BENCH_DIR))
    try:
        run_matrix = _load_module("run_matrix", BENCH_DIR / "run_matrix.py")
    finally:
        sys.path.remove(str(BENCH_DIR))

    schedule = run_matrix.build_run_schedule(3)

    assert len(schedule) == 18
    assert schedule[:3] == [
        (0, "leval", "full_recompute"),
        (0, "leval", "two_stage"),
        (0, "leval", "normal"),
    ]
    assert schedule[6:9] == [
        (1, "loogle", "two_stage"),
        (1, "loogle", "normal"),
        (1, "loogle", "full_recompute"),
    ]
    assert {(dataset, mode) for _repeat, dataset, mode in schedule} == {
        (dataset, mode)
        for dataset in ("leval", "loogle")
        for mode in ("normal", "full_recompute", "two_stage")
    }


def test_matrix_disables_flashinfer_sampler_for_blackwell(tmp_path: Path) -> None:
    sys.path.insert(0, str(BENCH_DIR))
    try:
        run_matrix = _load_module("run_matrix_environment", BENCH_DIR / "run_matrix.py")
    finally:
        sys.path.remove(str(BENCH_DIR))

    config = tmp_path / "lmcache.yaml"
    environment = run_matrix.build_server_environment(config)

    assert environment["LMCACHE_CONFIG_FILE"] == str(config.resolve())
    assert environment["VLLM_USE_FLASHINFER_SAMPLER"] == "0"
    assert environment["PYTHONHASHSEED"] == "0"
    assert "KV_HOLE_PROFILE_DECODE" not in environment

    decode_environment = run_matrix.build_server_environment(
        config, profile_decode=True
    )
    assert decode_environment["KV_HOLE_PROFILE_DECODE"] == "1"


def test_server_command_selects_ranged_forward_implementation() -> None:
    sys.path.insert(0, str(BENCH_DIR))
    try:
        run_matrix = _load_module("run_matrix_impl", BENCH_DIR / "run_matrix.py")
    finally:
        sys.path.remove(str(BENCH_DIR))

    generic = run_matrix.default_server_command("model", 8000, "generic")
    native = run_matrix.default_server_command("model", 8000, "model")

    assert 'kv_hole_recovery_ranged_forward_impl":"generic"' in generic
    assert 'kv_hole_recovery_ranged_forward_impl":"model"' in native


def test_matrix_validation_derives_raid0_counts_from_prompts(tmp_path: Path) -> None:
    sys.path.insert(0, str(BENCH_DIR))
    try:
        run_matrix = _load_module("run_matrix_validation", BENCH_DIR / "run_matrix.py")
    finally:
        sys.path.remove(str(BENCH_DIR))
    result = tmp_path / "result.json"
    payload = {
        "mode": "two_stage",
        "dataset": "custom",
        "requests": [{"prompt_tokens": 8015, "success": True}],
        "recovery_metrics": {
            "disk_injected_failures": 30,
            "hole_count": 15,
            "skipped_suffix_tokens": 3840,
        },
    }
    result.write_text(json.dumps(payload))

    run_matrix.validate_result(result)

    payload["recovery_metrics"]["disk_injected_failures"] = 29
    result.write_text(json.dumps(payload))
    with pytest.raises(RuntimeError, match="expected 30 injected failures"):
        run_matrix.validate_result(result)


def test_matrix_validation_excludes_final_full_chunk_from_faults(
    tmp_path: Path,
) -> None:
    sys.path.insert(0, str(BENCH_DIR))
    try:
        run_matrix = _load_module(
            "run_matrix_even_chunk_validation", BENCH_DIR / "run_matrix.py"
        )
    finally:
        sys.path.remove(str(BENCH_DIR))
    result = tmp_path / "result.json"
    result.write_text(
        json.dumps(
            {
                "mode": "full_recompute",
                "dataset": "custom",
                "requests": [{"prompt_tokens": 15993, "success": True}],
                "recovery_metrics": {
                    "disk_injected_failures": 60,
                    "hole_count": 0,
                    "skipped_suffix_tokens": 0,
                },
            }
        )
    )

    run_matrix.validate_result(result)


def test_matrix_validation_counts_two_stage_tail_miss(tmp_path: Path) -> None:
    sys.path.insert(0, str(BENCH_DIR))
    try:
        run_matrix = _load_module(
            "run_matrix_tail_miss_validation", BENCH_DIR / "run_matrix.py"
        )
    finally:
        sys.path.remove(str(BENCH_DIR))
    result = tmp_path / "result.json"
    result.write_text(
        json.dumps(
            {
                "mode": "two_stage",
                "dataset": "custom",
                "requests": [{"prompt_tokens": 15993, "success": True}],
                "recovery_metrics": {
                    "disk_injected_failures": 62,
                    "hole_count": 30,
                    "skipped_suffix_tokens": 7680,
                },
            }
        )
    )

    run_matrix.validate_result(result)


def test_matrix_preflight_runs_warmup_and_two_stage_probe(tmp_path: Path) -> None:
    sys.path.insert(0, str(BENCH_DIR))
    try:
        run_matrix = _load_module("run_matrix_preflight", BENCH_DIR / "run_matrix.py")
    finally:
        sys.path.remove(str(BENCH_DIR))
    request = run_matrix.BenchRequest(
        request_id="r0",
        prompt="hello",
        max_tokens=1,
        dataset="leval",
        task="qa",
        prompt_tokens=8015,
    )
    result = sys.modules["run_profile"].BenchResult(
        request_id="r0",
        dataset="leval",
        task="qa",
        prompt_tokens=8015,
        output_tokens=1,
        ttft_s=0.1,
        latency_s=0.2,
        success=True,
    )
    server_log = tmp_path / "server.log"
    server_log.write_text("")
    metrics = {
        "disk_injected_failures": 30,
        "hole_count": 15,
        "recovery_rounds": 1,
        "recovery_rounds_by_request": {"preflight-two-stage-r0": 1},
        "initial_forward_skipped": 1,
        "ranged_profile_mismatches": [],
    }

    with (
        patch.object(run_matrix, "run_pass", return_value=[result]) as run_pass,
        patch.object(run_matrix, "parse_log_metrics", return_value=metrics),
        patch.object(run_matrix, "quiesce"),
    ):
        run_matrix.run_preflight(
            request=request,
            api_url="http://test/v1/completions",
            model="model",
            fault_spec_path=tmp_path / "fault.json",
            server_log=server_log,
            output_dir=tmp_path,
            quiesce_seconds=0,
        )

    assert run_pass.call_count == 2
    warmup_body = run_pass.call_args_list[0].args[-1]
    probe_body = run_pass.call_args_list[1].args[-1]
    assert warmup_body["kv_transfer_params"]["lmcache.enable_kv_hole_recovery"] is False
    assert probe_body["kv_transfer_params"]["lmcache.enable_kv_hole_recovery"] is True


def test_batched_preflight_records_multi_request_recovery(
    tmp_path: Path,
) -> None:
    sys.path.insert(0, str(BENCH_DIR))
    try:
        run_matrix = _load_module(
            "run_matrix_batched_preflight", BENCH_DIR / "run_matrix.py"
        )
    finally:
        sys.path.remove(str(BENCH_DIR))
    request = run_matrix.BenchRequest(
        request_id="r0",
        prompt="hello",
        max_tokens=1,
        dataset="leval",
        task="qa",
        prompt_tokens=800,
    )
    probe_result = {
        "request_id": "probe",
        "success": True,
        "first_token_s": [0.1, 0.1],
        "latency_s": 0.2,
        "outputs": ["same", "same"],
        "output_token_ids": [[1], [1]],
    }
    request_ids = [
        "batched-two-stage-one-hole-0",
        "batched-two-stage-one-hole-1",
    ]
    metrics = {
        "hole_recovery_plans": {
            request_id: {"holes": [[256, 512]]} for request_id in request_ids
        },
        "ranged_tokens_by_request": {request_id: 256 for request_id in request_ids},
        "ranged_slices_by_request": {
            request_id: [
                {
                    "step_id": 9,
                    "execution_id": index + 1,
                    "group_start_index": 0,
                    "group_end_index": 1,
                    "total_group_count": 1,
                    "is_final_slice": True,
                    "ranges": [[256, 512]],
                }
            ]
            for index, request_id in enumerate(request_ids)
        },
        "profile_steps": [{"step_id": 9, "ranged_token_count": 512}],
        "ranged_profile_mismatches": [],
    }
    server_log = tmp_path / "server.log"
    server_log.write_text("")

    with (
        patch.object(
            run_matrix,
            "send_batched_completion_probe",
            new=AsyncMock(return_value=probe_result),
        ),
        patch.object(run_matrix, "parse_log_metrics", return_value=metrics),
        patch.object(run_matrix, "quiesce"),
    ):
        run_matrix.run_batched_ranged_preflight(
            request=request,
            api_url="http://test/v1/completions",
            model="model",
            fault_spec_path=tmp_path / "fault.json",
            server_log=server_log,
            output_dir=tmp_path,
            quiesce_seconds=0,
            fault_pattern="middle",
            scenario="one-hole",
        )

    assert (tmp_path / "batched-preflight.json").exists()


def test_consistent_validator_accepts_multi_request_sliced_recovery(
    tmp_path: Path,
) -> None:
    sys.path.insert(0, str(BENCH_DIR))
    try:
        runner = _load_module(
            "run_consistent_matrix_validator",
            BENCH_DIR / "run_consistent_matrix.py",
        )
    finally:
        sys.path.remove(str(BENCH_DIR))

    result = tmp_path / "result.json"
    result.write_text(
        json.dumps(
            {
                "mode": "two_stage",
                "requests": [
                    {"request_id": "r0", "success": True},
                    {"request_id": "r1", "success": True},
                ],
                "proc_io_delta": {"read_bytes": 4096},
                "recovery_metrics": {
                    "disk_read_errors": 0,
                    "disk_successful_reads": 4,
                    "disk_io_modes": {"odirect": 4},
                    "initial_forward_skipped": 2,
                    "hole_recovery_plans": {
                        "r0": {"holes": [[256, 512], [768, 1024]]},
                        "r1": {"holes": [[256, 512]]},
                    },
                    "recovery_rounds_by_request": {"r0": 2, "r1": 1},
                    "ranged_tokens_by_request": {"r0": 512, "r1": 256},
                    "ranged_holes_by_request": {"r0": 2, "r1": 1},
                    "ranged_slices_by_request": {
                        "r0": [
                            {
                                "step_id": 10,
                                "execution_id": 1,
                                "group_start_index": 0,
                                "group_end_index": 1,
                                "total_group_count": 2,
                                "is_final_slice": False,
                                "ranges": [[256, 512]],
                            },
                            {
                                "step_id": 11,
                                "execution_id": 3,
                                "group_start_index": 1,
                                "group_end_index": 2,
                                "total_group_count": 2,
                                "is_final_slice": True,
                                "ranges": [[768, 1024]],
                            },
                        ],
                        "r1": [
                            {
                                "step_id": 10,
                                "execution_id": 2,
                                "group_start_index": 0,
                                "group_end_index": 1,
                                "total_group_count": 1,
                                "is_final_slice": True,
                                "ranges": [[256, 512]],
                            }
                        ],
                    },
                    "profile_timings": {"ranged_forward_ms": {"count": 2}},
                    "profile_steps": [
                        {"ranged_token_count": 512},
                        {"ranged_token_count": 256},
                    ],
                    "ranged_profile_mismatches": [],
                    "profile_missing_worker_steps": [],
                },
            }
        )
    )

    runner.validate_direct_result(result, max_num_batched_tokens=512)

    payload = json.loads(result.read_text())
    payload["recovery_metrics"]["profile_steps"][0]["ranged_token_count"] = 513
    result.write_text(json.dumps(payload))
    with pytest.raises(RuntimeError, match="exceeds token budget"):
        runner.validate_direct_result(result, max_num_batched_tokens=512)

    runner._validate_ranged_slices(
        "large-hole",
        [[256, 1024]],
        [
            {
                "step_id": 20,
                "execution_id": 4,
                "group_start_index": 0,
                "group_end_index": 1,
                "total_group_count": 2,
                "is_final_slice": False,
                "ranges": [[256, 512]],
            },
            {
                "step_id": 21,
                "execution_id": 5,
                "group_start_index": 1,
                "group_end_index": 2,
                "total_group_count": 2,
                "is_final_slice": True,
                "ranges": [[512, 1024]],
            },
        ],
        result,
    )
