# SPDX-License-Identifier: Apache-2.0
"""Behavioral tests for token-striped LocalDiskBackend storage."""

from pathlib import Path
from unittest.mock import patch
import asyncio
import errno
import threading
import time

import pytest
import torch

from lmcache.utils import CacheEngineKey
from lmcache.v1.config import LMCacheEngineConfig
from lmcache.v1.memory_management import MemoryFormat
from lmcache.v1.storage_backend.local_cpu_backend import LocalCPUBackend
from lmcache.v1.storage_backend.local_disk_backend import LocalDiskBackend
from lmcache.v1.storage_backend.raid0_stripes import stripe_ranges


def _key(index: int) -> CacheEngineKey:
    return CacheEngineKey("raid0-test", 1, 0, index, torch.bfloat16)


def _backend(paths: list[Path], stripe: int, memory_allocator):
    config = LMCacheEngineConfig.from_defaults(
        chunk_size=256,
        local_disk=",".join(str(path) for path in paths),
        max_local_disk_size=1.0,
        extra_config={
            "local_disk_raid0_enabled": True,
            "local_disk_raid0_stripe_tokens": stripe,
        },
    )
    cpu = LocalCPUBackend(config, memory_allocator=memory_allocator)
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    backend = LocalDiskBackend(config, loop, cpu, dst_device="cpu")
    return backend, cpu, loop, thread


def _close(backend, cpu, loop, thread):
    backend.close()
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=5)
    loop.close()
    cpu.memory_allocator.close()


def test_stripe_512_continues_across_chunks() -> None:
    assert stripe_ranges(0, 256, 512, (0, 1)) == ((0, 256, 0),)
    assert stripe_ranges(256, 256, 512, (0, 1)) == ((0, 256, 0),)
    assert stripe_ranges(512, 256, 512, (0, 1)) == ((0, 256, 1),)


def _data(cpu: LocalCPUBackend):
    obj = cpu.allocate(
        torch.Size((2, 2, 256, 2, 4)), torch.bfloat16, MemoryFormat.KV_2LTD
    )
    assert obj is not None and obj.tensor is not None
    obj.tensor.copy_(torch.arange(obj.tensor.numel()).reshape(obj.tensor.shape))
    return obj


@pytest.mark.parametrize("stripe", [16, 32, 64, 128, 256, 512])
def test_layout_and_roundtrip(tmp_path: Path, memory_allocator, stripe: int) -> None:
    paths = [tmp_path / "a", tmp_path / "b"]
    backend, cpu, loop, thread = _backend(paths, stripe, memory_allocator)
    key = _key(stripe)
    source = _data(cpu)
    expected = source.tensor.clone()
    backend.register_stripe_positions([(key, 256, 512)])
    backend.disk_worker.insert_put_task(key)
    backend.async_save_bytes_to_disk(key, source)
    fragments = backend.dict[key].stripe_fragments
    assert fragments is not None
    expected_ranges = stripe_ranges(256, 256, stripe, (0, 1))
    assert [(f.start, f.end, f.member) for f in fragments] == list(expected_ranges)
    assert all(Path(fragment.path).is_file() for fragment in fragments)
    restored = backend.get_blocking(key)
    assert restored is not None and restored.tensor is not None
    assert torch.equal(restored.tensor, expected)
    restored.ref_count_down()
    backend.remove(key)
    assert all(not Path(fragment.path).exists() for fragment in fragments)
    _close(backend, cpu, loop, thread)


def test_partial_loss_and_two_to_one_degrade(tmp_path: Path, memory_allocator) -> None:
    paths = [tmp_path / "a", tmp_path / "b"]
    backend, cpu, loop, thread = _backend(paths, 16, memory_allocator)
    key = _key(999)
    source = _data(cpu)
    expected = source.tensor.clone()
    backend.register_stripe_positions([(key, 0, 256)])
    backend.disk_worker.insert_put_task(key)
    backend.async_save_bytes_to_disk(key, source)
    backend._fault_spec = {"enabled": True, "failed_member_indices": [1]}
    ranges, futures = backend.submit_stripe_get_tasks([(key, 0, 256)])
    assert [start for _key, start, _end in ranges] == list(range(0, 256, 16))
    assert sum(future.result() is None for future in futures) == 8
    for future in futures:
        obj = future.result()
        if obj is not None:
            obj.ref_count_down()
    assert backend._raid0_active_members() == (0,)
    for _key_value, start, end in ranges:
        if (start // 16) % 2 == 0:
            continue
        part = cpu.allocate(
            torch.Size((2, 2, 16, 2, 4)), torch.bfloat16, MemoryFormat.KV_2LTD
        )
        assert part is not None and part.tensor is not None
        part.tensor.copy_(expected[:, :, start:end, :, :])
        backend.disk_worker.insert_put_task((key, start))
        backend._raid0_repair_fragment(
            key, part, {"token_start": start, "token_end": end}
        )
    restored = backend.get_blocking(key)
    assert restored is not None and restored.tensor is not None
    assert torch.equal(restored.tensor, expected)
    restored.ref_count_down()
    assert all(f.member == 0 for f in backend.dict[key].stripe_fragments)
    _close(backend, cpu, loop, thread)


def test_three_to_two_new_placement(tmp_path: Path, memory_allocator) -> None:
    paths = [tmp_path / "a", tmp_path / "b", tmp_path / "c"]
    backend, cpu, loop, thread = _backend(paths, 128, memory_allocator)
    first = _key(2001)
    backend.register_stripe_positions([(first, 0, 256)])
    backend.disk_worker.insert_put_task(first)
    backend.async_save_bytes_to_disk(first, _data(cpu))
    old_members = tuple(f.member for f in backend.dict[first].stripe_fragments)
    assert old_members == (0, 1)
    backend._fault_spec = {"enabled": True, "failed_member_indices": [1]}
    assert backend._raid0_active_members() == (0, 2)

    second = _key(2002)
    backend.register_stripe_positions([(second, 256, 512)])
    backend.disk_worker.insert_put_task(second)
    backend.async_save_bytes_to_disk(second, _data(cpu))
    assert tuple(f.member for f in backend.dict[second].stripe_fragments) == (0, 2)
    assert all(Path(f.path).is_file() for f in backend.dict[second].stripe_fragments)
    assert backend.get_blocking(first) is None
    restored = backend.get_blocking(second)
    assert restored is not None
    restored.ref_count_down()
    _close(backend, cpu, loop, thread)


def test_device_io_error_degrades_member(tmp_path: Path, memory_allocator) -> None:
    paths = [tmp_path / "a", tmp_path / "b"]
    backend, cpu, loop, thread = _backend(paths, 128, memory_allocator)
    key = _key(3001)
    backend.register_stripe_positions([(key, 0, 256)])
    backend.disk_worker.insert_put_task(key)
    backend.async_save_bytes_to_disk(key, _data(cpu))
    original_read = backend.read_file

    def fail_second_member(read_key, buffer, path):
        if str(paths[1]) in path:
            raise OSError(errno.EIO, "device failed")
        return original_read(read_key, buffer, path)

    with patch.object(backend, "read_file", side_effect=fail_second_member):
        assert backend.get_blocking(key) is None
    assert backend._raid0_active_members() == (0,)
    _close(backend, cpu, loop, thread)


def test_write_io_error_retries_on_surviving_member(
    tmp_path: Path, memory_allocator
) -> None:
    paths = [tmp_path / "a", tmp_path / "b"]
    backend, cpu, loop, thread = _backend(paths, 128, memory_allocator)
    key = _key(3002)
    source = _data(cpu)
    expected = source.tensor.clone()
    backend.register_stripe_positions([(key, 0, 256)])
    backend.disk_worker.insert_put_task(key)
    original_write = backend.write_file

    def fail_second_member(buffer, path):
        if str(paths[1]) in path:
            raise OSError(errno.EIO, "device failed")
        return original_write(buffer, path)

    with patch.object(backend, "write_file", side_effect=fail_second_member):
        backend.async_save_bytes_to_disk(key, source)
    assert backend._raid0_active_members() == (0,)
    assert tuple(f.member for f in backend.dict[key].stripe_fragments) == (0, 0)
    restored = backend.get_blocking(key)
    assert restored is not None and restored.tensor is not None
    assert torch.equal(restored.tensor, expected)
    restored.ref_count_down()
    _close(backend, cpu, loop, thread)


def test_recomputed_terminal_chunks_repair_512_token_stripe(
    tmp_path: Path, memory_allocator
) -> None:
    paths = [tmp_path / "a", tmp_path / "b"]
    backend, cpu, loop, thread = _backend(paths, 512, memory_allocator)
    keys = [_key(3501), _key(3502)]
    expected = {}
    for index, key in enumerate(keys):
        start = 512 + index * 256
        source = _data(cpu)
        expected[key] = source.tensor.clone()
        backend.register_stripe_positions([(key, start, start + 256)])
        backend.disk_worker.insert_put_task(key)
        backend.async_save_bytes_to_disk(key, source)
        assert backend.dict[key].stripe_fragments[0].member == 1

    backend._fault_spec = {"enabled": True, "failed_member_indices": [1]}
    for key in keys:
        recomputed = _data(cpu)
        backend.submit_put_task(key, recomputed)
        recomputed.ref_count_down()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if all(backend.dict[key].stripe_fragments[0].member == 0 for key in keys):
            break
        time.sleep(0.01)
    assert all(backend.dict[key].stripe_fragments[0].member == 0 for key in keys)
    for key in keys:
        restored = backend.get_blocking(key)
        assert restored is not None and restored.tensor is not None
        assert torch.equal(restored.tensor, expected[key])
        restored.ref_count_down()
    _close(backend, cpu, loop, thread)


def test_missing_fragment_preserves_other_stripes(
    tmp_path: Path, memory_allocator
) -> None:
    backend, cpu, loop, thread = _backend(
        [tmp_path / "a", tmp_path / "b"], 128, memory_allocator
    )
    key = _key(4001)
    backend.register_stripe_positions([(key, 0, 256)])
    backend.disk_worker.insert_put_task(key)
    backend.async_save_bytes_to_disk(key, _data(cpu))
    missing, healthy = backend.dict[key].stripe_fragments
    Path(missing.path).unlink()
    ranges, futures = backend.submit_stripe_get_tasks([(key, 0, 256)])
    assert [(start, end) for _key, start, end in ranges] == [
        (0, 128),
        (128, 256),
    ]
    assert futures[0].result() is None
    loaded = futures[1].result()
    assert loaded is not None
    loaded.ref_count_down()
    assert key in backend.dict
    assert Path(healthy.path).is_file()
    _close(backend, cpu, loop, thread)


def test_partial_request_never_schedules_beyond_end(
    tmp_path: Path, memory_allocator
) -> None:
    backend, cpu, loop, thread = _backend(
        [tmp_path / "a", tmp_path / "b"], 32, memory_allocator
    )
    key = _key(5001)
    backend.register_stripe_positions([(key, 0, 256)])
    backend.disk_worker.insert_put_task(key)
    backend.async_save_bytes_to_disk(key, _data(cpu))
    ranges, futures = backend.submit_stripe_get_tasks([(key, 0, 240)])
    assert ranges[-1] == (key, 224, 240)
    assert futures[-1].result() is not None
    for future in futures:
        obj = future.result()
        assert obj is not None
        assert obj.get_num_tokens() == (16 if future is futures[-1] else 32)
        obj.ref_count_down()
    _close(backend, cpu, loop, thread)
