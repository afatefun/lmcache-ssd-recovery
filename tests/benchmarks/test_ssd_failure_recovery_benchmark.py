# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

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
    assert metrics["profile_steps"][0]["forward_cuda_ms"] == 6
    assert metrics["profile_missing_worker_steps"] == []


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
        "recovery_rounds": 15,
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
