# SPDX-License-Identifier: Apache-2.0
"""Streaming SSD-to-GPU state for non-contiguous KV recovery."""

from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Optional, Sequence
import threading
import time

import torch

from lmcache.utils import CacheEngineKey
from lmcache.v1.memory_management import MemoryObj


class RangeChunkState(StrEnum):
    READING = "reading"
    CPU_READY = "cpu_ready"
    GPU_COPYING = "gpu_copying"
    GPU_READY = "gpu_ready"
    READ_FAILED = "read_failed"
    RECOMPUTE_REQUIRED = "recompute_required"
    CONSUMED = "consumed"


@dataclass(frozen=True)
class RangeChunk:
    key: CacheEngineKey
    start: int
    end: int


class KVRangeLoadPipeline:
    """Own read futures and GPU-copy events for one request.

    CUDA copies are submitted by the model-runner thread. SSD futures are
    independent and continue progressing while a generic ranged forward runs.
    """

    def __init__(
        self,
        request_id: str,
        pipeline_id: str,
        chunks: Sequence[RangeChunk],
        futures: Sequence[Future[Optional[MemoryObj]]],
        gpu_connector: Any,
        transfer_kwargs: dict[str, Any],
    ) -> None:
        if len(chunks) != len(futures):
            raise ValueError("chunk/future count mismatch")
        self.request_id = request_id
        self.pipeline_id = pipeline_id
        self.chunks = tuple(chunks)
        self._futures = tuple(futures)
        self._gpu_connector = gpu_connector
        # vLLM's slot mapping is a view into a reusable model-runner staging
        # tensor.  A range pipeline outlives the initial load step, so keeping
        # that view would make later CPU->GPU loads and repair GPU->CPU stores
        # address whichever request most recently reused the staging buffer.
        # KV-cache tensors themselves are intentionally retained by reference.
        self._transfer_kwargs = dict(transfer_kwargs)
        slot_mapping = self._transfer_kwargs.get("slot_mapping")
        if isinstance(slot_mapping, torch.Tensor):
            self._transfer_kwargs["slot_mapping"] = slot_mapping.detach().clone()
        self._memory_objs: list[Optional[MemoryObj]] = [None] * len(chunks)
        self._states = [RangeChunkState.READING] * len(chunks)
        self._copy_events: list[Optional[torch.cuda.Event]] = [None] * len(chunks)
        now = time.perf_counter_ns()
        self.created_ns = now
        self.initial_decision_ns = 0
        self.read_started_ns = [now] * len(chunks)
        self.read_finished_ns = [0] * len(chunks)
        self.copy_started_ns = [0] * len(chunks)
        self.copy_finished_ns = [0] * len(chunks)
        self.forward_intervals_ns: list[tuple[int, int]] = []
        self._closed = False
        self._lock = threading.Lock()

    @property
    def expected_range(self) -> tuple[int, int]:
        if not self.chunks:
            return (0, 0)
        return (self.chunks[0].start, self.chunks[-1].end)

    @property
    def transfer_kwargs(self) -> dict[str, Any]:
        """Return the original GPU transfer arguments for this request."""
        return self._transfer_kwargs

    def __len__(self) -> int:
        return len(self.chunks)

    def _resolve(self, index: int, wait: bool) -> RangeChunkState:
        with self._lock:
            state = self._states[index]
        if state != RangeChunkState.READING:
            return state
        future = self._futures[index]
        if not wait and not future.done():
            return state
        try:
            memory_obj = future.result() if wait else future.result(timeout=0)
        except Exception:
            memory_obj = None
        with self._lock:
            if self._states[index] != RangeChunkState.READING:
                return self._states[index]
            self.read_finished_ns[index] = time.perf_counter_ns()
            self._memory_objs[index] = memory_obj
            self._states[index] = (
                RangeChunkState.CPU_READY
                if memory_obj is not None
                else RangeChunkState.READ_FAILED
            )
            return self._states[index]

    def poll_read(self, index: int) -> RangeChunkState:
        return self._resolve(index, wait=False)

    def wait_read(self, index: int) -> RangeChunkState:
        return self._resolve(index, wait=True)

    def wait_initial_decision(self) -> int | None:
        """Return the first ordered failed chunk, or None for a full hit."""
        for index in range(len(self.chunks)):
            if self.wait_read(index) == RangeChunkState.READ_FAILED:
                self.initial_decision_ns = time.perf_counter_ns()
                return index
        self.initial_decision_ns = time.perf_counter_ns()
        return None

    def submit_copy(self, indices: Sequence[int]) -> Optional[torch.cuda.Event]:
        ready = [
            index
            for index in indices
            if self.poll_read(index) == RangeChunkState.CPU_READY
        ]
        if not ready:
            return None
        memory_objs = [self._memory_objs[index] for index in ready]
        assert all(obj is not None for obj in memory_objs)
        starts = [self.chunks[index].start for index in ready]
        ends = [self.chunks[index].end for index in ready]
        started = time.perf_counter_ns()
        load_stream = getattr(self._gpu_connector, "load_stream", None)
        to_gpu = getattr(self._gpu_connector, "to_gpu", None)
        if load_stream is not None and callable(to_gpu):
            # The normal batched API synchronizes the load stream before it
            # returns.  The pipeline intentionally exposes the asynchronous
            # boundary and lets the consumer wait on this event only when the
            # corresponding KV becomes an attention dependency.
            with torch.cuda.stream(load_stream):
                for memory_obj, start, end in zip(
                    memory_objs, starts, ends, strict=True
                ):
                    to_gpu(memory_obj, start, end, **self._transfer_kwargs)
        else:
            # Mock/non-CUDA connectors retain the ordinary interface. Real
            # pipelined CUDA connectors are required to expose load_stream and
            # to_gpu, so this fallback cannot silently remove GPU overlap.
            self._gpu_connector.batched_to_gpu(
                memory_objs, starts, ends, **self._transfer_kwargs
            )
        event = torch.cuda.Event()
        if load_stream is None:
            event.record()
        else:
            event.record(load_stream)
        with self._lock:
            for index in ready:
                self._states[index] = RangeChunkState.GPU_COPYING
                self._copy_events[index] = event
                self.copy_started_ns[index] = started
        return event

    def submit_all_cpu_ready(self, start: int = 0, limit: int | None = None) -> None:
        end = len(self.chunks) if limit is None else min(len(self.chunks), limit)
        self.submit_copy(range(start, end))

    def poll_copy_completions(self) -> None:
        """Timestamp copy completion when first observed without blocking."""
        observed_ns = time.perf_counter_ns()
        with self._lock:
            events = {
                event
                for index, event in enumerate(self._copy_events)
                if event is not None
                and self._states[index] == RangeChunkState.GPU_COPYING
            }
        for event in events:
            query = getattr(event, "query", None)
            if not callable(query) or not query():
                continue
            with self._lock:
                for index, candidate in enumerate(self._copy_events):
                    if (
                        candidate is event
                        and self._states[index] == RangeChunkState.GPU_COPYING
                    ):
                        self._states[index] = RangeChunkState.GPU_READY
                        self.copy_finished_ns[index] = observed_ns

    def wait_copy(self, index: int) -> RangeChunkState:
        self.poll_copy_completions()
        state = self.wait_read(index)
        if state == RangeChunkState.CPU_READY:
            self.submit_copy((index,))
            state = RangeChunkState.GPU_COPYING
        if state == RangeChunkState.GPU_COPYING:
            event = self._copy_events[index]
            assert event is not None
            event.synchronize()
            finished = time.perf_counter_ns()
            with self._lock:
                # A shared batched event may complete several chunks.
                for pos, candidate in enumerate(self._copy_events):
                    if candidate is event and self._states[pos] == state:
                        self._states[pos] = RangeChunkState.GPU_READY
                        self.copy_finished_ns[pos] = finished
            state = self._states[index]
        return state

    def mark_recompute_required(self, index: int) -> None:
        # If this rank read successfully while another TP rank failed, wait for
        # its speculative copy before the ranged forward overwrites the slots.
        state = self.poll_read(index)
        if state in (RangeChunkState.CPU_READY, RangeChunkState.GPU_COPYING):
            self.wait_copy(index)
        with self._lock:
            self._states[index] = RangeChunkState.RECOMPUTE_REQUIRED

    def mark_recompute_required_nowait(self, index: int) -> bool:
        """Mark a globally failed chunk without introducing an I/O wait.

        A TP peer can report a failed RAID stripe while this rank has a
        successful CPU object.  The mixed scheduler must not turn that case
        into a blocking CPU->GPU copy.  It is safe to discard CPU_READY data;
        an already submitted GPU copy, however, must finish before recovery
        may overwrite the same slots and is therefore reported as not ready.
        """
        state = self.poll_read(index)
        self.poll_copy_completions()
        with self._lock:
            state = self._states[index]
            if state == RangeChunkState.GPU_COPYING:
                return False
            self._states[index] = RangeChunkState.RECOMPUTE_REQUIRED
            return True

    def mark_consumed(self, indices: Sequence[int]) -> None:
        with self._lock:
            for index in indices:
                self._states[index] = RangeChunkState.CONSUMED

    def record_forward(self, start_ns: int, end_ns: int) -> None:
        self.forward_intervals_ns.append((start_ns, end_ns))

    def profile(self) -> dict[str, float]:
        def merged(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
            result: list[tuple[int, int]] = []
            for start, end in sorted(intervals):
                if not start or not end or end <= start:
                    continue
                if result and start <= result[-1][1]:
                    result[-1] = (result[-1][0], max(result[-1][1], end))
                else:
                    result.append((start, end))
            return result

        forwards = merged(self.forward_intervals_ns)
        reads = merged(
            [
                (start, end)
                for start, end in zip(
                    self.read_started_ns, self.read_finished_ns, strict=True
                )
            ]
        )
        copies = merged(
            [
                (start, end)
                for start, end in zip(
                    self.copy_started_ns, self.copy_finished_ns, strict=True
                )
            ]
        )

        def overlap(lhs, rhs) -> int:
            return sum(
                max(0, min(a_end, b_end) - max(a_start, b_start))
                for a_start, a_end in lhs
                for b_start, b_end in rhs
            )

        read_overlap = overlap(forwards, reads)
        copy_overlap = overlap(forwards, copies)
        return {
            "pipeline_read_forward_overlap_ms": read_overlap / 1e6,
            "pipeline_copy_forward_overlap_ms": copy_overlap / 1e6,
            "pipeline_startup_ms": (
                (self.initial_decision_ns - self.created_ns) / 1e6
                if self.initial_decision_ns
                else 0.0
            ),
            "pipeline_ssd_read_start_ns": min(self.read_started_ns, default=0),
            "pipeline_ssd_read_end_ns": max(self.read_finished_ns, default=0),
            "pipeline_gpu_copy_start_ns": min(
                (value for value in self.copy_started_ns if value), default=0
            ),
            "pipeline_gpu_copy_end_ns": max(self.copy_finished_ns, default=0),
            "pipeline_forward_start_ns": min(
                (start for start, _end in forwards), default=0
            ),
            "pipeline_forward_end_ns": max(
                (end for _start, end in forwards), default=0
            ),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for index, future in enumerate(self._futures):
            if not future.done():
                future.cancel()
            if not future.cancelled():
                self._resolve(index, wait=True)
            event = self._copy_events[index]
            if event is not None:
                event.synchronize()
                if not self.copy_finished_ns[index]:
                    self.copy_finished_ns[index] = time.perf_counter_ns()
            obj = self._memory_objs[index]
            if obj is not None:
                obj.ref_count_down()
                self._memory_objs[index] = None
