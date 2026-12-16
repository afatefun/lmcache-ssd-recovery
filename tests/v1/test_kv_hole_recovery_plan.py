# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from lmcache.integration.vllm.vllm_v1_adapter import LMCacheConnectorV1Impl


def _adapter(block_size: int = 2):
    adapter = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    adapter.config = SimpleNamespace(
        enable_kv_hole_recovery=True,
        enable_async_loading=False,
    )
    adapter.use_layerwise = False
    adapter._block_size = block_size
    return adapter


def test_build_hole_recovery_plan_for_middle_hole_and_suffix():
    adapter = _adapter()
    expected = torch.tensor([True, True, True, True, True, True])
    retrieved = torch.tensor([True, True, False, False, True, True])

    plan = adapter._build_hole_recovery_plan("req", expected, retrieved)

    assert plan is not None
    assert plan.request_id == "req"
    assert plan.recoverable_end == 6
    assert plan.holes == [(2, 4)]
    assert plan.loaded_ranges == [(4, 6)]


def test_build_hole_recovery_plan_ignores_tail_miss():
    adapter = _adapter()
    expected = torch.tensor([True, True, True, True, True, True])
    retrieved = torch.tensor([True, True, True, True, False, False])

    plan = adapter._build_hole_recovery_plan("req", expected, retrieved)

    assert plan is None


def test_build_hole_recovery_plan_requires_block_alignment():
    adapter = _adapter(block_size=4)
    expected = torch.tensor([True, True, True, True, True, True])
    retrieved = torch.tensor([True, True, False, False, True, True])

    plan = adapter._build_hole_recovery_plan("req", expected, retrieved)

    assert plan is None


def test_build_hole_recovery_plan_for_alternating_holes():
    adapter = _adapter(block_size=2)
    expected = torch.ones(10, dtype=torch.bool)
    retrieved = torch.tensor(
        [True, True, False, False, True, True, False, False, True, True]
    )

    plan = adapter._build_hole_recovery_plan("req", expected, retrieved)

    assert plan is not None
    assert plan.recoverable_end == 10
    assert plan.holes == [(2, 4), (6, 8)]
    assert plan.loaded_ranges == [(4, 6), (8, 10)]


def test_build_range_load_report_preserves_all_segments():
    adapter = _adapter(block_size=2)
    expected = torch.tensor(
        [False, False, True, True, True, True, True, True, True, True]
    )
    retrieved = torch.tensor(
        [False, False, True, True, False, False, True, True, False, False]
    )

    report = adapter._build_range_load_report("req", expected, retrieved)

    assert report is not None
    assert report.expected_range == (2, 10)
    assert report.loaded_ranges == [(2, 4), (6, 8)]
    assert report.failed_ranges == [(4, 6), (8, 10)]
    assert report.recoverable_end == 8


def test_build_hole_recovery_plan_excludes_alternating_tail_miss():
    adapter = _adapter(block_size=2)
    expected = torch.ones(8, dtype=torch.bool)
    retrieved = torch.tensor([True, True, False, False, True, True, False, False])

    plan = adapter._build_hole_recovery_plan("req", expected, retrieved)

    assert plan is not None
    assert plan.recoverable_end == 6
    assert plan.holes == [(2, 4)]
    assert plan.loaded_ranges == [(4, 6)]


def test_request_override_disables_hole_recovery_plan():
    adapter = _adapter()
    expected = torch.ones(6, dtype=torch.bool)
    retrieved = torch.tensor([True, True, False, False, True, True])

    plan = adapter._build_hole_recovery_plan(
        "req",
        expected,
        retrieved,
        {"lmcache.enable_kv_hole_recovery": False},
    )

    assert plan is None


def test_store_repaired_kv_uses_pipeline_keys_and_exact_hole_ranges():
    adapter = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    engine = MagicMock()
    adapter._manager = SimpleNamespace(lmcache_engine=engine)
    adapter.store_repaired_kv("req", "pipe", 7, [(256, 512)])

    engine.store_repaired_pipeline_ranges.assert_called_once()
    call = engine.store_repaired_pipeline_ranges.call_args.kwargs
    assert call["ranges"] == [(256, 512)]
    assert call["request_id"] == "req"
    assert call["pipeline_id"] == "pipe"
    assert call["execution_id"] == 7


def test_store_repaired_kv_ignores_empty_ranges():
    adapter = LMCacheConnectorV1Impl.__new__(LMCacheConnectorV1Impl)
    engine = MagicMock()
    adapter._manager = SimpleNamespace(lmcache_engine=engine)

    adapter.store_repaired_kv("req", "pipe", 7, [])

    engine.store_repaired_pipeline_ranges.assert_not_called()
