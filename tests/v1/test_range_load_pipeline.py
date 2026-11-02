# SPDX-License-Identifier: Apache-2.0

from concurrent.futures import Future
from types import SimpleNamespace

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
