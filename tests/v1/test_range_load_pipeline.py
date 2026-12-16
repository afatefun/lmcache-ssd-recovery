# SPDX-License-Identifier: Apache-2.0

from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from lmcache.utils import CacheEngineKey
from lmcache.v1.cache_engine import LMCacheEngine
from lmcache.v1.memory_management import MemoryFormat
from lmcache.v1.range_load_pipeline import (
    KVRangeLoadPipeline,
    RangeChunk,
    RangeChunkState,
)


class _Memory:
    def __init__(self) -> None:
        self.released = 0

    def ref_count_down(self) -> None:
        self.released += 1


class _Event:
    def __init__(self) -> None:
        self.done = False

    def record(self, _stream=None) -> None:
        self.done = True

    def synchronize(self) -> None:
        self.done = True

    def query(self) -> bool:
        return self.done


class _Connector:
    load_stream = object()

    def __init__(self) -> None:
        self.loads = []

    def batched_to_gpu(self, objs, starts, ends, **_kwargs) -> None:
        self.loads.append((list(objs), list(starts), list(ends)))


def _done(value):
    future = Future()
    future.set_result(value)
    return future


def test_initial_failure_does_not_wait_for_delayed_suffix(monkeypatch):
    monkeypatch.setattr("torch.cuda.Event", _Event)
    suffix = Future()
    prefix_obj = _Memory()
    suffix_obj = _Memory()
    pipeline = KVRangeLoadPipeline(
        request_id="req",
        pipeline_id="pipe",
        chunks=[
            RangeChunk(SimpleNamespace(), 0, 256),
            RangeChunk(SimpleNamespace(), 256, 512),
            RangeChunk(SimpleNamespace(), 512, 768),
        ],
        futures=[_done(prefix_obj), _done(None), suffix],
        gpu_connector=_Connector(),
        transfer_kwargs={},
    )

    assert pipeline.wait_initial_decision() == 1
    assert pipeline.poll_read(2) == RangeChunkState.READING
    suffix.set_result(suffix_obj)
    assert pipeline.wait_read(2) == RangeChunkState.CPU_READY
    pipeline.close()
    assert prefix_obj.released == suffix_obj.released == 1


def test_copy_completion_guards_gpu_ready_and_releases_once(monkeypatch):
    monkeypatch.setattr("torch.cuda.Event", _Event)
    obj0, obj1 = _Memory(), _Memory()
    connector = _Connector()
    pipeline = KVRangeLoadPipeline(
        request_id="req",
        pipeline_id="pipe",
        chunks=[
            RangeChunk(SimpleNamespace(), 0, 256),
            RangeChunk(SimpleNamespace(), 256, 512),
        ],
        futures=[_done(obj0), _done(obj1)],
        gpu_connector=connector,
        transfer_kwargs={},
    )

    pipeline.submit_all_cpu_ready()
    assert pipeline.wait_copy(0) == RangeChunkState.GPU_READY
    assert pipeline.wait_copy(1) == RangeChunkState.GPU_READY
    assert len(connector.loads) == 1
    pipeline.close()
    pipeline.close()
    assert obj0.released == obj1.released == 1


def test_global_failure_discards_cpu_ready_chunk_without_copy(monkeypatch):
    monkeypatch.setattr("torch.cuda.Event", _Event)
    obj = _Memory()
    connector = _Connector()
    pipeline = KVRangeLoadPipeline(
        request_id="req",
        pipeline_id="pipe",
        chunks=[RangeChunk(SimpleNamespace(), 0, 256)],
        futures=[_done(obj)],
        gpu_connector=connector,
        transfer_kwargs={},
    )

    assert pipeline.poll_read(0) == RangeChunkState.CPU_READY
    assert pipeline.mark_recompute_required_nowait(0)
    assert pipeline.poll_read(0) == RangeChunkState.RECOMPUTE_REQUIRED
    assert connector.loads == []
    pipeline.close()
    assert obj.released == 1


def test_repaired_pipeline_store_reuses_original_keys_and_transfer_mapping():
    keys = [
        CacheEngineKey("model", 1, 0, index, torch.bfloat16)
        for index in range(3)
    ]
    pipeline = SimpleNamespace(
        pipeline_id="pipe",
        chunks=tuple(
            RangeChunk(key=key, start=index * 256, end=(index + 1) * 256)
            for index, key in enumerate(keys)
        ),
        transfer_kwargs={"slot_mapping": torch.arange(768)},
    )
    memory_objs = [MagicMock(), MagicMock()]
    storage = MagicMock()
    storage.allocate.side_effect = memory_objs
    connector = MagicMock()
    engine = LMCacheEngine.__new__(LMCacheEngine)
    engine._range_load_pipelines = {"req": pipeline}
    engine.storage_manager = storage
    engine.gpu_connector = connector
    engine.metadata = MagicMock()
    engine.metadata.get_shapes.return_value = [torch.Size([1])]
    engine.metadata.get_dtypes.return_value = [torch.bfloat16]
    engine.config = MagicMock()
    engine.config.get_extra_config_value.return_value = False
    engine.fmt = MemoryFormat.KV_2LTD

    engine.store_repaired_pipeline_ranges(
        "req", "pipe", 9, [(256, 512), (512, 768)]
    )

    connector.batched_from_gpu.assert_called_once()
    args = connector.batched_from_gpu.call_args
    assert args.args[:3] == (memory_objs, [256, 512], [512, 768])
    assert torch.equal(args.kwargs["slot_mapping"], torch.arange(768))
    repair_args = storage.batched_repair.call_args.args
    assert repair_args[0] == keys[1:]
    assert repair_args[1] == memory_objs
    assert [item["token_start"] for item in repair_args[2]] == [256, 512]


def test_pipeline_freezes_reusable_slot_mapping():
    mapping = torch.arange(16)
    pipeline = KVRangeLoadPipeline(
        request_id="req",
        pipeline_id="pipe",
        chunks=[],
        futures=[],
        gpu_connector=MagicMock(),
        transfer_kwargs={"slot_mapping": mapping, "kvcaches": "stable-ref"},
    )

    mapping.fill_(-1)

    assert torch.equal(pipeline.transfer_kwargs["slot_mapping"], torch.arange(16))
    assert pipeline.transfer_kwargs["kvcaches"] == "stable-ref"
