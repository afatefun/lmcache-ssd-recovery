# SPDX-License-Identifier: Apache-2.0
"""Run isolated two-NVMe O_DIRECT smoke checks for LocalDiskBackend RAID0."""

from __future__ import annotations

from pathlib import Path
from threading import Thread
import asyncio
import json
import tempfile

import torch

from lmcache.utils import CacheEngineKey
from lmcache.v1.config import LMCacheEngineConfig
from lmcache.v1.memory_management import MemoryFormat
from lmcache.v1.metadata import LMCacheMetadata
from lmcache.v1.storage_backend.local_cpu_backend import LocalCPUBackend
from lmcache.v1.storage_backend.local_disk_backend import LocalDiskBackend
from lmcache.v1.storage_backend.raid0_stripes import SUPPORTED_STRIPE_TOKENS


def main() -> None:
    roots = (Path("/data02"), Path("/data03"))
    if any(not root.is_dir() for root in roots):
        raise RuntimeError("smoke requires /data02 and /data03")
    if roots[0].stat().st_dev == roots[1].stat().st_dev:
        raise RuntimeError("smoke members must be different physical filesystems")
    parents = tuple(root / "lmcache-ssd-failure-bench" for root in roots)
    if any(not parent.is_dir() for parent in parents):
        raise RuntimeError("isolated smoke parents are missing")
    with (
        tempfile.TemporaryDirectory(prefix="raid0-smoke-", dir=parents[0]) as a,
        tempfile.TemporaryDirectory(prefix="raid0-smoke-", dir=parents[1]) as b,
    ):
        paths = f"{a},{b}"
        metadata = LMCacheMetadata(
            model_name="Qwen3-8B-smoke",
            world_size=1,
            local_world_size=1,
            worker_id=0,
            local_worker_id=0,
            kv_dtype=torch.bfloat16,
            kv_shape=(36, 2, 256, 4, 128),
        )
        base = LMCacheEngineConfig.from_defaults(
            chunk_size=256,
            local_disk=paths,
            max_local_disk_size=1.0,
            max_local_cpu_size=1.0,
            local_cpu=True,
            extra_config={"local_cpu.pinned_align_bytes": 4096},
        )
        cpu = LocalCPUBackend(base, metadata=metadata, dst_device="cpu")
        loop = asyncio.new_event_loop()
        thread = Thread(target=loop.run_forever, daemon=True)
        thread.start()
        results = []
        try:
            for stripe in sorted(SUPPORTED_STRIPE_TOKENS):
                config = LMCacheEngineConfig.from_defaults(
                    chunk_size=256,
                    local_disk=paths,
                    max_local_disk_size=1.0,
                    extra_config={
                        "local_disk_raid0_enabled": True,
                        "local_disk_raid0_stripe_tokens": stripe,
                        "use_odirect": True,
                    },
                )
                backend = LocalDiskBackend(config, loop, cpu, dst_device="cpu")
                try:
                    for chunk_index in range(2):
                        start = chunk_index * 256
                        key = CacheEngineKey(
                            "Qwen3-8B-smoke",
                            1,
                            0,
                            stripe * 100 + chunk_index,
                            torch.bfloat16,
                        )
                        obj = cpu.allocate(
                            torch.Size(metadata.kv_shape),
                            torch.bfloat16,
                            MemoryFormat.KV_2LTD,
                        )
                        assert obj is not None and obj.tensor is not None
                        values = torch.arange(256, dtype=torch.bfloat16).view(
                            1, 1, 256, 1, 1
                        )
                        obj.tensor.copy_(values + start)
                        expected = obj.tensor.clone()
                        backend.register_stripe_positions([(key, start, start + 256)])
                        backend.disk_worker.insert_put_task(key)
                        backend.async_save_bytes_to_disk(key, obj)
                        restored = backend.get_blocking(key)
                        assert restored is not None and restored.tensor is not None
                        assert torch.equal(restored.tensor, expected)
                        restored.ref_count_down()
                    results.append({"stripe_tokens": stripe, "roundtrip": "passed"})
                finally:
                    backend.close()
            print(
                json.dumps(
                    {
                        "status": "passed",
                        "members": [str(root) for root in roots],
                        "results": results,
                    }
                )
            )
        finally:
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=5)
            loop.close()
            cpu.memory_allocator.close()


if __name__ == "__main__":
    main()
