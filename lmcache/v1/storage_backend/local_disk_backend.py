# SPDX-License-Identifier: Apache-2.0
# Standard
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, Callable, List, Optional, Sequence
import asyncio
import errno
import hashlib
import json
import os
import threading
import uuid
import time

# Third Party
import torch

# First Party
from lmcache import torch_dev, torch_device_type
from lmcache.logging import init_logger
from lmcache.observability import LMCStatsMonitor
from lmcache.utils import CacheEngineKey, DiskCacheMetadata, _lmcache_nvtx_annotate
from lmcache.v1.cache_controller.message import OpType
from lmcache.v1.config import LMCacheEngineConfig
from lmcache.v1.memory_management import MemoryFormat, MemoryObj
from lmcache.v1.metadata import LMCacheMetadata
from lmcache.v1.storage_backend.abstract_backend import StorageBackendInterface
from lmcache.v1.storage_backend.batched_message_sender import BatchedMessageSender
from lmcache.v1.storage_backend.cache_policy import get_cache_policy
from lmcache.v1.storage_backend.job_executor.pq_executor import (
    AsyncPQThreadPoolExecutor,
)
from lmcache.v1.storage_backend.local_cpu_backend import LocalCPUBackend
from lmcache.v1.storage_backend.path_sharder import PathSharder
from lmcache.v1.storage_backend.raid0_stripes import (
    SUPPORTED_STRIPE_TOKENS,
    StripeFragment,
    stripe_ranges,
)

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.cache_controller.worker import LMCacheWorker

logger = init_logger(__name__)

_DEFAULT_THREAD_COUNT = 4
_DiskTaskKey = CacheEngineKey | tuple[CacheEngineKey, int]


# TODO(Jiayi): handle cases where cache is repetitvely prefetched.
class LocalDiskWorker:
    def __init__(
        self, loop: asyncio.AbstractEventLoop, max_workers: int = _DEFAULT_THREAD_COUNT
    ) -> None:
        self.put_lock = threading.Lock()
        self.put_tasks: List[_DiskTaskKey] = []

        self.prefetch_lock = threading.Lock()
        self.prefetch_tasks: dict[CacheEngineKey, Future] = {}

        self.executor = AsyncPQThreadPoolExecutor(loop, max_workers=max_workers)
        self.loop = loop
        self._closed = False

    async def submit_task(
        self,
        task_type: str,
        task: Callable,
        *args,
        **kwargs,
    ) -> Any:
        if task_type == "prefetch":
            priority = 0
            # self.insert_prefetch_task(kwargs["key"], None)
        elif task_type == "delete":
            priority = 1
        elif task_type == "put":
            priority = 2
        else:
            raise ValueError(f"Unknown task type: {task_type}")

        return await self.executor.submit_job(
            task,
            *args,
            priority=priority,
            **kwargs,
        )

    def remove_put_task(self, key: _DiskTaskKey):
        with self.put_lock:
            if key in self.put_tasks:
                self.put_tasks.remove(key)
            else:
                logger.warning("Key %s not found in put tasks.", key)

    def try_insert_put_task(self, key: _DiskTaskKey) -> bool:
        """Register a put task unless the key is already active.

        Args:
            key: Cache key for the pending disk write.

        Returns:
            True when the key was registered, or False when another put task
            for the same key is already active.
        """
        with self.put_lock:
            if key in self.put_tasks:
                return False
            self.put_tasks.append(key)
            return True

    def insert_put_task(self, key: _DiskTaskKey):
        with self.put_lock:
            self.put_tasks.append(key)

    def exists_in_put_tasks(self, key: CacheEngineKey) -> bool:
        with self.put_lock:
            return key in self.put_tasks

    def close(self):
        # Gracefully shut down the executor
        if self._closed:
            return
        self._closed = True
        self.executor.shutdown(wait=True)


class LocalDiskBackend(StorageBackendInterface):
    def __init__(
        self,
        config: LMCacheEngineConfig,
        loop: asyncio.AbstractEventLoop,
        local_cpu_backend: LocalCPUBackend,
        dst_device: str = torch_device_type,
        lmcache_worker: Optional["LMCacheWorker"] = None,
        metadata: Optional[LMCacheMetadata] = None,
    ):
        if torch_dev.is_available():
            super().__init__(dst_device)
        else:
            super().__init__("cpu")

        self.cache_policy = get_cache_policy(config.cache_policy)
        self.dict = self.cache_policy.init_mutable_mapping()

        self.dst_device = dst_device

        self.local_cpu_backend = local_cpu_backend

        self.disk_lock = threading.Lock()

        assert config.local_disk is not None

        sharder = PathSharder(
            raw_csv=config.local_disk,
            strategy=config.local_disk_path_sharding,
            dst_device=dst_device,
            create_dirs=True,
        )
        self.path: str = sharder.selected
        extra = config.extra_config or {}
        self.raid0_enabled = extra.get("local_disk_raid0_enabled", False) is True
        self.raid0_stripe_tokens = int(extra.get("local_disk_raid0_stripe_tokens", 256))
        self.raid0_paths = tuple(sharder.all_paths)
        self._raid0_failed_members: set[int] = set()
        self._raid0_lock = threading.Lock()
        self._raid0_chunk_positions: dict[CacheEngineKey, int] = {}
        if self.raid0_enabled:
            if config.chunk_size != 256:
                raise ValueError("RAID0 requires LMCache chunk_size=256")
            if len(self.raid0_paths) < 2 or len(set(self.raid0_paths)) != len(
                self.raid0_paths
            ):
                raise ValueError("RAID0 requires at least two distinct paths")
            if self.raid0_stripe_tokens not in SUPPORTED_STRIPE_TOKENS:
                raise ValueError("RAID0 stripe must be 16, 32, 64, 128, 256 or 512")

        logger.info(
            "Local disk cache path: %s (device %s, %d path(s) configured)",
            self.path,
            dst_device,
            len(sharder.all_paths),
        )

        self.loop = loop

        self.use_local_cpu = config.local_cpu

        # Block size (for file system I/O)
        stat = os.statvfs(self.path)
        self.os_disk_bs = stat.f_bsize
        if self.raid0_enabled and any(
            os.statvfs(path).f_bsize != self.os_disk_bs for path in self.raid0_paths
        ):
            raise ValueError("RAID0 members must have the same filesystem block size")
        self.use_odirect = False

        if config.extra_config is not None:
            self.use_odirect = config.extra_config.get("use_odirect", False)
        logger.info("Using O_DIRECT for disk I/O: %s", self.use_odirect)

        self._fault_spec_path = None
        self._fault_spec_mtime: Optional[float] = None
        self._fault_spec: dict[str, Any] = {}
        self._fault_read_counter = 0
        self._fault_key_ordinals: dict[str, int] = {}
        self._fault_key_request_indices: dict[str, int] = {}
        self._fault_key_request_lengths: dict[str, int] = {}
        self._fault_lock = threading.Lock()
        self._smoke_read_delay_s = 0.0
        if config.extra_config is not None:
            fault_spec_path = config.extra_config.get("ssd_failure_fault_spec_path")
            if fault_spec_path:
                self._fault_spec_path = str(fault_spec_path)
            inline_fault_spec = config.extra_config.get("ssd_failure_fault_spec")
            if isinstance(inline_fault_spec, dict):
                self._fault_spec = inline_fault_spec
            smoke_delay_ms = float(
                config.extra_config.get("ssd_failure_smoke_read_delay_ms", 0.0)
            )
            if smoke_delay_ms:
                if os.environ.get("VLLM_SERVER_DEV_MODE") != "1":
                    raise ValueError("ssd_failure_smoke_read_delay_ms is dev-mode only")
                self._smoke_read_delay_s = smoke_delay_ms / 1000.0

        thread_count = config.get_extra_config_value(
            "disk_io_threads", _DEFAULT_THREAD_COUNT
        )
        self.disk_worker = LocalDiskWorker(loop, max_workers=thread_count)

        # Plain ThreadPoolExecutor for batched_get_blocking (concurrent
        # synchronous reads).  The existing AsyncPQThreadPoolExecutor in
        # disk_worker is async/priority-queue based and only serves writes
        # and prefetches; a simple pool is a better fit for the blocking
        # read path where we want ThreadPoolExecutor.map() semantics.
        self._read_thread_pool = ThreadPoolExecutor(
            max_workers=thread_count,
            thread_name_prefix="disk-read",
        )

        # TODO(Jiayi): We need a disk space allocator to avoid fragmentation
        # and hide the following details away from the backend.
        self.max_cache_size = int(config.max_local_disk_size * 1024**3)
        self.current_cache_size = 0.0

        # to help maintain suffix -> prefix order in the dict
        # assumption: only one request is looked up at a time
        # (only one worker per cache engine)
        self.keys_in_request: List[CacheEngineKey] = []

        self.lmcache_worker = lmcache_worker
        self.instance_id = config.lmcache_instance_id
        self.stats_monitor = LMCStatsMonitor.GetOrCreate()
        self.usage = 0

        # Batched message sender for controller communication
        self.batched_msg_sender: Optional[BatchedMessageSender] = None

        # Initialize batched message sender
        if lmcache_worker and metadata is not None:
            self.batched_msg_sender = BatchedMessageSender(
                metadata=metadata,
                config=config,
                location=str(self),
                lmcache_worker=lmcache_worker,
            )
        else:
            logger.warning("Controller message sender is not initialized")

    def __str__(self) -> str:
        return "LocalDiskBackend"

    def _key_to_path(
        self,
        key: CacheEngineKey,
    ) -> str:
        return os.path.join(self.path, key.to_string().replace("/", "-") + ".pt")

    def register_stripe_positions(
        self, chunk_infos: Sequence[tuple[CacheEngineKey, int, int]]
    ) -> None:
        """Remember stable absolute token positions before storing chunks."""
        if not getattr(self, "raid0_enabled", False):
            return
        with self._raid0_lock:
            for key, start, _end in chunk_infos:
                previous = self._raid0_chunk_positions.setdefault(key, start)
                if previous != start:
                    raise ValueError("one cache key has conflicting RAID0 positions")

    def _raid0_active_members(self) -> tuple[int, ...]:
        spec = self._load_fault_spec()
        if spec.get("enabled"):
            for member in spec.get("failed_member_indices", []):
                self._mark_raid0_member_failed(int(member))
        with self._raid0_lock:
            return tuple(
                index
                for index in range(len(self.raid0_paths))
                if index not in self._raid0_failed_members
            )

    def _mark_raid0_member_failed(self, member: int) -> None:
        if not 0 <= member < len(self.raid0_paths):
            raise ValueError(f"invalid RAID0 member {member}")
        with self._raid0_lock:
            if member not in self._raid0_failed_members:
                self._raid0_failed_members.add(member)
                logger.warning(
                    "RAID0 member %d failed: %s", member, self.raid0_paths[member]
                )

    def _raid0_fragment_path(self, key: CacheEngineKey, member: int, start: int) -> str:
        name = key.to_string().replace("/", "-")
        return os.path.join(self.raid0_paths[member], f"{name}.stripe-{start:04d}.pt")

    def _raid0_fragment_shape(
        self, shape: torch.Size, fmt: MemoryFormat, start: int, end: int
    ) -> torch.Size:
        result = list(shape)
        result[fmt.token_dim()] = end - start
        return torch.Size(result)

    def _raid0_fragments(
        self, key: CacheEngineKey, obj: MemoryObj
    ) -> tuple[StripeFragment, ...]:
        if obj.metadata.fmt not in (MemoryFormat.KV_2LTD, MemoryFormat.KV_MLA_FMT):
            raise ValueError("RAID0 token stripes require non-layerwise KV format")
        with self._raid0_lock:
            chunk_start = self._raid0_chunk_positions.get(key)
        if chunk_start is None:
            raise ValueError("RAID0 chunk position was not registered before put")
        members = self._raid0_active_members()
        if not members:
            raise OSError(errno.ENODEV, "no healthy RAID0 members")
        tokens = obj.get_num_tokens()
        return tuple(
            StripeFragment(
                self._raid0_fragment_path(key, member, start), member, start, end
            )
            for start, end, member in stripe_ranges(
                chunk_start, tokens, self.raid0_stripe_tokens, members
            )
        )

    def _raid0_write_fragments(
        self, key: CacheEngineKey, obj: MemoryObj, fragments: tuple[StripeFragment, ...]
    ) -> None:
        source = obj.tensor
        assert source is not None
        fmt = obj.metadata.fmt
        assert fmt is not None
        written: list[str] = []
        attempted: str | None = None
        try:
            for fragment in fragments:
                shape = self._raid0_fragment_shape(
                    source.shape, fmt, fragment.start, fragment.end
                )
                part = self.local_cpu_backend.allocate(shape, source.dtype, fmt)
                if part is None or part.tensor is None:
                    raise MemoryError("RAID0 fragment staging allocation failed")
                try:
                    part.tensor.copy_(
                        source.narrow(
                            fmt.token_dim(),
                            fragment.start,
                            fragment.end - fragment.start,
                        )
                    )
                    attempted = fragment.path
                    self.write_file(part.byte_array, fragment.path)
                    written.append(fragment.path)
                finally:
                    part.ref_count_down()
        except Exception as exc:
            if isinstance(exc, OSError) and exc.errno in (
                errno.EIO,
                errno.ENODEV,
                errno.ENXIO,
            ):
                for fragment in fragments:
                    if fragment.path not in written:
                        self._mark_raid0_member_failed(fragment.member)
                        break
            for path in set(written + ([attempted] if attempted else [])):
                try:
                    os.remove(path)
                except OSError:
                    pass
            raise

    def _raid0_read_fragment(
        self, key: CacheEngineKey, meta: DiskCacheMetadata, fragment: StripeFragment
    ) -> Optional[MemoryObj]:
        if fragment.member not in self._raid0_active_members():
            logger.info(
                "SSD_BENCH_READ status=injected_failure bytes=0 seconds=0 "
                "io_mode=%s member=%d key=%s",
                "odirect" if self.use_odirect else "buffered",
                fragment.member,
                key,
            )
            return None
        assert (
            meta.shape is not None and meta.dtype is not None and meta.fmt is not None
        )
        shape = self._raid0_fragment_shape(
            meta.shape, meta.fmt, fragment.start, fragment.end
        )
        part = self.local_cpu_backend.allocate(shape, meta.dtype, meta.fmt)
        if part is None:
            return None
        if part.tensor is None:
            part.ref_count_down()
            return None
        try:
            if not self.read_file(key, part.byte_array, fragment.path):
                part.ref_count_down()
                return None
            return part
        except OSError as exc:
            if exc.errno in (errno.EIO, errno.ENODEV, errno.ENXIO):
                self._mark_raid0_member_failed(fragment.member)
            part.ref_count_down()
            return None

    def _raid0_load_chunk(
        self, key: CacheEngineKey, meta: DiskCacheMetadata
    ) -> Optional[MemoryObj]:
        assert meta.stripe_fragments is not None
        assert (
            meta.shape is not None and meta.dtype is not None and meta.fmt is not None
        )
        full = self.local_cpu_backend.allocate(meta.shape, meta.dtype, meta.fmt)
        if full is None:
            return None
        if full.tensor is None:
            full.ref_count_down()
            return None
        success = False
        try:
            for fragment in meta.stripe_fragments:
                part = self._raid0_read_fragment(key, meta, fragment)
                if part is None or part.tensor is None:
                    return None
                try:
                    full.tensor.narrow(
                        meta.fmt.token_dim(),
                        fragment.start,
                        fragment.end - fragment.start,
                    ).copy_(part.tensor)
                finally:
                    part.ref_count_down()
            full.metadata.cached_positions = meta.cached_positions
            success = True
            return full
        finally:
            if not success:
                full.ref_count_down()

    def _raid0_read_clipped_fragment(
        self,
        key: CacheEngineKey,
        meta: DiskCacheMetadata,
        fragment: StripeFragment,
        valid_end: int,
    ) -> Optional[MemoryObj]:
        full = self._raid0_read_fragment(key, meta, fragment)
        if full is None:
            return None
        assert (
            meta.shape is not None and meta.dtype is not None and meta.fmt is not None
        )
        shape = self._raid0_fragment_shape(
            meta.shape, meta.fmt, fragment.start, valid_end
        )
        clipped = self.local_cpu_backend.allocate(shape, meta.dtype, meta.fmt)
        try:
            if clipped is None or clipped.tensor is None or full.tensor is None:
                if clipped is not None:
                    clipped.ref_count_down()
                return None
            clipped.tensor.copy_(
                full.tensor.narrow(meta.fmt.token_dim(), 0, valid_end - fragment.start)
            )
            return clipped
        finally:
            full.ref_count_down()

    def contains(self, key: CacheEngineKey, pin: bool = False) -> bool:
        with self.disk_lock:
            if key not in self.dict:
                return False
            if pin:
                key_string = key.to_string()
                with self._fault_lock:
                    self._fault_key_request_indices.setdefault(
                        key_string, len(self.keys_in_request)
                    )
                self.dict[key].pin()
                # vllm lookup sets pin to True
                self.keys_in_request.append(key)
                with self._fault_lock:
                    request_len = len(self.keys_in_request)
                    for request_key in self.keys_in_request:
                        self._fault_key_request_lengths.setdefault(
                            request_key.to_string(), request_len
                        )
            return True

    def register_fault_request_chunks(
        self,
        assignments: Sequence[tuple[CacheEngineKey, int, int]],
    ) -> None:
        """Record stable request-local positions for benchmark fault matching."""
        with self._fault_context():
            for key, chunk_index, request_len in assignments:
                key_string = key.to_string()
                self._fault_key_request_indices[key_string] = chunk_index
                self._fault_key_request_lengths[key_string] = request_len

    def touch_cache(self):
        # flip the order of the keys in the request
        with self.disk_lock:
            for key in reversed(self.keys_in_request):
                self.cache_policy.update_on_hit(key, self.dict)
            self.keys_in_request = []

    def exists_in_put_tasks(self, key: CacheEngineKey) -> bool:
        return self.disk_worker.exists_in_put_tasks(key)

    def pin(
        self,
        key: CacheEngineKey,
    ) -> bool:
        with self.disk_lock:
            if key in self.dict:
                self.dict[key].pin()
                return True
            else:
                return False

    def unpin(
        self,
        key: CacheEngineKey,
    ) -> bool:
        with self.disk_lock:
            if key in self.dict:
                self.dict[key].unpin()
                return True
            else:
                return False

    def remove(
        self,
        key: CacheEngineKey,
        force: bool = True,
    ) -> bool:
        lock_context = self.disk_lock if force else nullcontext()
        with lock_context:
            if not (meta := self.dict.pop(key, None)):
                return False

            path = meta.path
            size = meta.size
            self.usage -= size
            self.stats_monitor.update_local_storage_usage(self.usage)

            # NOTE: The following code will cause deadlock
            # res = asyncio.run_coroutine_threadsafe(
            #     self.disk_worker.submit_task("delete", os.remove, path),
            #     self.loop,
            # )
            # res.result()

            if meta.stripe_fragments is None:
                os.remove(path)
            else:
                with self._raid0_lock:
                    self._raid0_chunk_positions.pop(key, None)
                for fragment in meta.stripe_fragments:
                    try:
                        os.remove(fragment.path)
                    except FileNotFoundError:
                        pass
                    except OSError as exc:
                        if exc.errno not in (errno.EIO, errno.ENODEV, errno.ENXIO):
                            raise
                        logger.warning(
                            "Could not delete stripe on failed member %d: %s",
                            fragment.member,
                            fragment.path,
                        )

            if force:
                self.cache_policy.update_on_force_evict(key)

        # Push kv evict msg with batching
        if self.batched_msg_sender is not None:
            self.batched_msg_sender.add_kv_op(
                op_type=OpType.EVICT,
                key=key.chunk_hash,
            )

        return True

    def insert_key(
        self,
        key: CacheEngineKey,
        size: int,
        shape: torch.Size,
        dtype: torch.dtype,
        fmt: MemoryFormat,
        cached_positions: Optional[torch.Tensor] = None,
        stripe_fragments: Optional[tuple[StripeFragment, ...]] = None,
    ) -> None:
        path = stripe_fragments[0].path if stripe_fragments else self._key_to_path(key)

        has_stored = False
        with self.disk_lock:
            if key in self.dict:
                # Update cache recency
                self.cache_policy.update_on_hit(key, self.dict)
                has_stored = True
            else:
                self.dict[key] = DiskCacheMetadata(
                    path,
                    size,
                    shape,
                    dtype,
                    cached_positions,
                    fmt,
                    0,
                    stripe_fragments=stripe_fragments,
                )

        # Push kv admit msg with batching
        if self.batched_msg_sender is not None and not has_stored:
            self.batched_msg_sender.add_kv_op(
                op_type=OpType.ADMIT,
                key=key.chunk_hash,
            )

    def submit_put_task(
        self,
        key: CacheEngineKey,
        memory_obj: MemoryObj,
        on_complete_callback: Optional[Callable[[CacheEngineKey], None]] = None,
    ):
        """
        Submit a single put task to store KV cache to disk asynchronously.

        :param key: The cache key for this KV chunk.
        :param memory_obj: The memory object containing the KV data.
        :param on_complete_callback: Optional callback invoked once per key
            after the disk write completes. Callback exceptions are caught
            and logged.
        :returns: Always ``None``. The task is skipped when a write for this
            key is already in flight or when the key is already on disk.
        """
        assert memory_obj.tensor is not None

        with self.disk_lock:
            existing = self.dict.get(key)
            if existing is not None:
                self.cache_policy.update_on_hit(key, self.dict)
        if existing is not None:
            if getattr(self, "raid0_enabled", False):
                self._raid0_repair_missing_from_store(key, memory_obj, existing)
            return None

        # TODO(Jiayi): Fragmentation is not considered here.
        required_size = memory_obj.get_physical_size()

        task_registered = False
        admission_succeeded = False
        try:
            with self.disk_lock:
                # Keep the resident re-check and registration in one critical
                # section so a completed write cannot expose a gap between
                # publishing the key and removing its in-flight marker.
                if key in self.dict:
                    self.cache_policy.update_on_hit(key, self.dict)
                    return None

                if required_size > self.max_cache_size:
                    logger.warning(
                        "Put task for %s requires %s bytes, exceeding disk cache "
                        "capacity %s bytes.",
                        key,
                        required_size,
                        self.max_cache_size,
                    )
                    return None

                if not self.disk_worker.try_insert_put_task(key):
                    logger.debug("Put task for %s is already in progress.", key)
                    return None
                task_registered = True

                required_eviction = (
                    self.current_cache_size + required_size - self.max_cache_size
                )
                if required_eviction > 0:
                    evictable_size = sum(
                        metadata.size
                        for metadata in self.dict.values()
                        if metadata.can_evict
                    )
                    if evictable_size < required_eviction:
                        logger.warning(
                            "Insufficient evictable disk cache space for %s: "
                            "need %s bytes, have %s bytes.",
                            key,
                            required_eviction,
                            evictable_size,
                        )
                        return None

                while self.current_cache_size + required_size > self.max_cache_size:
                    evict_keys = self.cache_policy.get_evict_candidates(
                        self.dict, num_candidates=1
                    )
                    if not evict_keys:
                        logger.warning(
                            "No eviction candidates found. Disk space under pressure."
                        )
                        return None

                    for evict_key in evict_keys:
                        self.current_cache_size -= self.dict[evict_key].size

                    self.batched_remove(evict_keys, force=False)

                self.current_cache_size += required_size
                self.cache_policy.update_on_put(key)
                admission_succeeded = True
        finally:
            if task_registered and not admission_succeeded:
                self.disk_worker.remove_put_task(key)
        memory_obj.ref_count_up()

        asyncio.run_coroutine_threadsafe(
            self.disk_worker.submit_task(
                "put",
                self.async_save_bytes_to_disk,
                key=key,
                memory_obj=memory_obj,
                on_complete_callback=on_complete_callback,
            ),
            self.loop,
        )

    def _raid0_repair_missing_from_store(
        self, key: CacheEngineKey, memory_obj: MemoryObj, meta: DiskCacheMetadata
    ) -> None:
        """Use a recomputed chunk to repair missing terminal stripes."""
        if meta.stripe_fragments is None or memory_obj.tensor is None:
            return
        fmt = memory_obj.metadata.fmt
        assert fmt is not None
        with self._raid0_lock:
            chunk_start = self._raid0_chunk_positions.get(key)
        if chunk_start is None:
            return
        active = self._raid0_active_members()
        for fragment in meta.stripe_fragments:
            if fragment.member in active and os.path.isfile(fragment.path):
                continue
            shape = self._raid0_fragment_shape(
                memory_obj.tensor.shape, fmt, fragment.start, fragment.end
            )
            part = self.local_cpu_backend.allocate(shape, memory_obj.tensor.dtype, fmt)
            if part is None or part.tensor is None:
                if part is not None:
                    part.ref_count_down()
                logger.warning("Could not stage missing RAID0 stripe for %s", key)
                continue
            try:
                part.tensor.copy_(
                    memory_obj.tensor.narrow(
                        fmt.token_dim(), fragment.start, fragment.end - fragment.start
                    )
                )
                self.submit_repair_task(
                    key,
                    part,
                    {
                        "token_start": chunk_start + fragment.start,
                        "token_end": chunk_start + fragment.end,
                    },
                )
            finally:
                part.ref_count_down()

    def submit_repair_task(
        self,
        key: CacheEngineKey,
        memory_obj: MemoryObj,
        repair_context: Optional[dict[str, Any]] = None,
    ) -> None:
        """Asynchronously replace a failed disk entry with repaired KV.

        Args:
            key: Cache key for the repaired chunk.
            memory_obj: CPU memory containing the reconstructed KV.
            repair_context: Request and token-range fields used for tracing.

        The old entry remains visible as failed until the replacement file is
        atomically installed. Concurrent repairs for the same key are coalesced.
        """
        assert memory_obj.tensor is not None
        context = repair_context or {}
        stripe_repair = (
            getattr(self, "raid0_enabled", False) and "token_start" in context
        )
        task_key = (key, context.get("token_start")) if stripe_repair else key
        with self.disk_lock:
            existing = self.dict.get(key)
            if existing is not None and existing.repaired and not stripe_repair:
                return
            if not self.disk_worker.try_insert_put_task(task_key):
                return

        memory_obj.ref_count_up()
        tp_rank = (
            torch.distributed.get_rank()
            if torch.distributed.is_available() and torch.distributed.is_initialized()
            else int(os.environ.get("LOCAL_RANK", "-1"))
        )
        logger.info(
            "SSD_REPAIR_STORE status=queued request_id=%s execution_id=%s "
            "token_start=%s token_end=%s tp_rank=%d key=%s timestamp=%.9f",
            context.get("request_id"),
            context.get("execution_id"),
            context.get("token_start"),
            context.get("token_end"),
            tp_rank,
            key,
            time.monotonic(),
        )
        asyncio.run_coroutine_threadsafe(
            self.disk_worker.submit_task(
                "put",
                self.async_repair_bytes_to_disk,
                key=key,
                memory_obj=memory_obj,
                repair_context=context,
            ),
            self.loop,
        )

    # TODO(Jiayi): enable real batching
    def batched_submit_put_task(
        self,
        keys: Sequence[CacheEngineKey],
        memory_objs: List[MemoryObj],
        transfer_spec: Any = None,
        on_complete_callback: Optional[Callable[[CacheEngineKey], None]] = None,
    ) -> None:
        """
        Submit batched put tasks to store KV caches to disk asynchronously.

        :param keys: The cache keys for the KV chunks.
        :param memory_objs: The memory objects containing the KV data.
        :param transfer_spec: Optional transfer specification (unused).
        :param on_complete_callback: Optional callback invoked once per key
            after that key's disk write completes (not once per batch).
            Callback exceptions are caught and logged.
        """
        for key, memory_obj in zip(keys, memory_objs, strict=False):
            self.submit_put_task(
                key, memory_obj, on_complete_callback=on_complete_callback
            )

    def batched_submit_repair_task(
        self,
        keys: Sequence[CacheEngineKey],
        memory_objs: List[MemoryObj],
        repair_contexts: Optional[Sequence[dict[str, Any]]] = None,
    ) -> None:
        """Queue atomic replacement writes for reconstructed chunks."""
        contexts = repair_contexts or [{} for _ in keys]
        for key, memory_obj, context in zip(keys, memory_objs, contexts, strict=True):
            self.submit_repair_task(key, memory_obj, context)

    def get_blocking(
        self,
        key: CacheEngineKey,
    ) -> Optional[MemoryObj]:
        """
        Load a cached KV chunk from disk synchronously.

        The cache policy is updated only after a successful load so that a
        failed load (``load_bytes_from_disk`` returning ``None``) does not
        record a phantom cache hit and skew future eviction decisions.

        :param key: The cache key identifying the KV chunk.
        :returns: A ``MemoryObj`` containing the loaded KV data, or ``None``
            if the key is not present or the load fails.
        """
        with self.disk_lock:
            if key not in self.dict:
                return None

            disk_meta = self.dict[key]
            path = disk_meta.path
            dtype = disk_meta.dtype
            shape = disk_meta.shape
            fmt = disk_meta.fmt
            assert dtype is not None
            assert shape is not None

        if disk_meta.stripe_fragments is not None:
            memory_obj = self._raid0_load_chunk(key, disk_meta)
            if memory_obj is not None:
                with self.disk_lock:
                    if key in self.dict:
                        self.cache_policy.update_on_hit(key, self.dict)
            return memory_obj

        # Load is performed outside the lock: it can block for a non-trivial
        # amount of time (CPU staging pool allocation + memcpy from disk) and
        # must not hold disk_lock while waiting, or concurrent insert/evict
        # operations would deadlock.
        memory_obj = self.load_bytes_from_disk(
            key, path, dtype=dtype, shape=shape, fmt=fmt
        )

        if memory_obj is not None:
            # Re-acquire the lock to update the eviction policy.  The key
            # membership check guards against the entry being evicted between
            # the two lock regions � in that case the policy state is already
            # consistent and no update is needed.
            with self.disk_lock:
                if key in self.dict:
                    self.cache_policy.update_on_hit(key, self.dict)

        return memory_obj

    def batched_get_blocking(
        self,
        keys: List[CacheEngineKey],
    ) -> List[Optional[MemoryObj]]:
        """Load multiple KV chunks from disk with concurrent I/O.

        Metadata lookup and memory allocation are performed sequentially
        under the disk lock, then all file reads are dispatched to a
        ``ThreadPoolExecutor`` so they run in parallel.  The GIL is
        released during the underlying ``readinto`` syscall, so threads
        achieve true I/O parallelism.

        :param keys: Cache keys identifying the KV chunks to load.
        :returns: A list of ``MemoryObj`` (or ``None`` for missing keys),
            in the same order as *keys*.
        """
        if len(keys) <= 1:
            return [self.get_blocking(k) for k in keys]
        if getattr(self, "raid0_enabled", False):
            return list(self._read_thread_pool.map(self.get_blocking, keys))

        # --- 1. Batch metadata lookup (single lock acquisition) -----------
        with self.disk_lock:
            metas = [self.dict.get(key) for key in keys]

        # --- 2. Pre-allocate staging buffers (sequential) -----------------
        memory_objs = [
            self.local_cpu_backend.allocate(m.shape, m.dtype, m.fmt)
            if m is not None
            else None
            for m in metas
        ]

        # --- 3. Concurrent file reads via thread pool ---------------------
        paths = [m.path if m is not None else None for m in metas]
        results: List[Optional[MemoryObj]] = list(
            self._read_thread_pool.map(
                self._load_chunk_into_memory, keys, paths, memory_objs
            )
        )

        # --- 4. Update cache policy for successful loads ------------------
        with self.disk_lock:
            for key, mem_obj in zip(keys, results, strict=True):
                if mem_obj is not None and key in self.dict:
                    self.cache_policy.update_on_hit(key, self.dict)

        return results

    def submit_get_tasks(
        self, keys: Sequence[CacheEngineKey]
    ) -> list[Future[Optional[MemoryObj]]]:
        """Submit independent blocking reads without waiting for the batch.

        This is the storage boundary used by pipelined hole recovery.  Buffer
        allocation remains on the caller thread so allocator bookkeeping is
        serialized, while every actual O_DIRECT ``readinto`` is represented
        by its own future and may complete out of order.
        """
        with self.disk_lock:
            metas = [self.dict.get(key) for key in keys]

        if getattr(self, "raid0_enabled", False):
            futures: list[Future[Optional[MemoryObj]]] = []
            for key, meta in zip(keys, metas, strict=True):
                if meta is None:
                    future: Future[Optional[MemoryObj]] = Future()
                    future.set_result(None)
                    futures.append(future)
                else:
                    futures.append(
                        self._read_thread_pool.submit(self._raid0_load_chunk, key, meta)
                    )
            return futures

        futures: list[Future[Optional[MemoryObj]]] = []
        for key, meta in zip(keys, metas, strict=True):
            if meta is None:
                future: Future[Optional[MemoryObj]] = Future()
                future.set_result(None)
                futures.append(future)
                continue
            memory_obj = self.local_cpu_backend.allocate(
                meta.shape, meta.dtype, meta.fmt
            )
            if memory_obj is None:
                future = Future()
                future.set_result(None)
                futures.append(future)
                continue
            futures.append(
                self._read_thread_pool.submit(
                    self._load_chunk_into_memory,
                    key,
                    meta.path,
                    memory_obj,
                )
            )
        return futures

    def submit_stripe_get_tasks(
        self, chunks: Sequence[tuple[CacheEngineKey, int, int]]
    ) -> tuple[
        list[tuple[CacheEngineKey, int, int]], list[Future[Optional[MemoryObj]]]
    ]:
        """Schedule independently readable token stripes for ranged recovery."""
        ranges: list[tuple[CacheEngineKey, int, int]] = []
        futures: list[Future[Optional[MemoryObj]]] = []
        with self.disk_lock:
            metas = [self.dict.get(key) for key, _, _ in chunks]
        for (key, chunk_start, chunk_end), meta in zip(chunks, metas, strict=True):
            if meta is None or meta.stripe_fragments is None:
                future: Future[Optional[MemoryObj]] = Future()
                future.set_result(None)
                ranges.append((key, chunk_start, chunk_end))
                futures.append(future)
                continue
            for fragment in meta.stripe_fragments:
                valid_end = chunk_end - chunk_start
                if fragment.start >= valid_end:
                    break
                if fragment.end > valid_end:
                    ranges.append((key, chunk_start + fragment.start, chunk_end))
                    futures.append(
                        self._read_thread_pool.submit(
                            self._raid0_read_clipped_fragment,
                            key,
                            meta,
                            fragment,
                            valid_end,
                        )
                    )
                    break
                ranges.append(
                    (key, chunk_start + fragment.start, chunk_start + fragment.end)
                )
                futures.append(
                    self._read_thread_pool.submit(
                        self._raid0_read_fragment, key, meta, fragment
                    )
                )
        return ranges, futures

    def _load_chunk_into_memory(
        self,
        key: CacheEngineKey,
        path: Optional[str],
        memory_obj: Optional[MemoryObj],
    ) -> Optional[MemoryObj]:
        """Read a single chunk from disk into a pre-allocated ``MemoryObj``.

        Designed to be called from a thread pool — each invocation is
        independent and performs a single blocking ``readinto`` syscall.

        :param key: Cache key (used for metadata recovery and error logging).
        :param path: File path to read from, or ``None`` if the key was not
            found during the metadata lookup phase.
        :param memory_obj: Pre-allocated staging buffer, or ``None`` if
            allocation failed.
        :returns: The populated ``MemoryObj``, or ``None`` on any failure.
        """
        if path is None or memory_obj is None:
            return None

        try:
            buffer = memory_obj.byte_array
            if not self.read_file(key, buffer, path):
                memory_obj.ref_count_down()
                return None

            # Recover metadata (mirrors load_bytes_from_disk).
            with self.disk_lock:
                disk_meta = self.dict.get(key)
                if disk_meta is None:
                    memory_obj.ref_count_down()
                    return None
                memory_obj.metadata.cached_positions = disk_meta.cached_positions

            return memory_obj
        except Exception as e:
            logger.error("Failed to load chunk from disk for key %s: %s", key, e)
            memory_obj.ref_count_down()
            return None

    async def batched_get_non_blocking(
        self,
        lookup_id: str,
        keys: list[CacheEngineKey],
        transfer_spec: Any = None,
    ) -> list[MemoryObj]:
        if getattr(self, "raid0_enabled", False):
            futures = self.submit_get_tasks(keys)
            loaded = await asyncio.gather(
                *(asyncio.wrap_future(future) for future in futures)
            )
            result: list[MemoryObj] = []
            with self.disk_lock:
                for key, obj in zip(keys, loaded, strict=True):
                    meta = self.dict.get(key)
                    if meta is not None and meta.is_pinned:
                        meta.unpin()
                    if obj is not None:
                        obj.pin()
                        result.append(obj)
            return result
        mem_objs: list[MemoryObj] = []
        paths: list[str] = []

        logger.debug(
            "lookup_id: %s; Prefetching %s keys from disk.", lookup_id, len(keys)
        )
        for key in keys:
            self.disk_lock.acquire()
            assert key in self.dict, f"Key {key} not found in disk cache after pinning"

            path = self.dict[key].path
            dtype = self.dict[key].dtype
            shape = self.dict[key].shape
            fmt = self.dict[key].fmt

            assert dtype is not None
            assert shape is not None

            # busy_loop=False prevents spinning on the event loop thread;
            # if staging memory is exhausted the caller will get a logged
            # error rather than a silent deadlock.
            memory_obj = self.local_cpu_backend.allocate(
                shape,
                dtype,
                fmt,
                busy_loop=False,
            )

            if memory_obj is None:
                logger.error(
                    "Memory allocation failed during async disk load for key %s. "
                    "CPU staging pool may be exhausted (unpin() not called after "
                    "a previous retrieve). Returning partial results.",
                    key,
                )
                return mem_objs

            self.dict[key].pin()

            # NOTE(Jiayi): Currently, we consider prefetch as cache hit.
            # Update cache recency
            self.cache_policy.update_on_hit(key, self.dict)

            self.disk_lock.release()
            logger.debug("Prefetching %s from disk.", key)
            memory_obj.pin()
            mem_objs.append(memory_obj)
            paths.append(path)

        return await self.disk_worker.submit_task(
            "prefetch",
            self.batched_async_load_bytes_from_disk,
            paths=paths,
            keys=keys,
            memory_objs=mem_objs,
        )

    async def batched_async_contains(
        self,
        lookup_id: str,
        keys: list[CacheEngineKey],
        pin: bool = False,
    ) -> int:
        num_hit_counts = 0
        with self.disk_lock:
            for key in keys:
                if key not in self.dict:
                    return num_hit_counts
                if pin:
                    self.dict[key].pin()
                    self.keys_in_request.append(key)
                num_hit_counts += 1
        return num_hit_counts

    @_lmcache_nvtx_annotate
    @torch.inference_mode()
    def async_save_bytes_to_disk(
        self,
        key: CacheEngineKey,
        memory_obj: MemoryObj,
        on_complete_callback: Optional[Callable[[CacheEngineKey], None]] = None,
    ) -> None:
        """
        Convert KV to bytes and async store bytes to disk.

        :param on_complete_callback: Optional callback invoked after the disk
            write completes for this key. Callback exceptions are caught and
            logged.
        """
        kv_chunk = memory_obj.tensor
        assert kv_chunk is not None
        buffer = memory_obj.byte_array
        path = self._key_to_path(key)
        fragments: Optional[tuple[StripeFragment, ...]] = None

        size = len(buffer)
        # TODO(Jiayi): need to add ref count in disk memory object
        try:
            if getattr(self, "raid0_enabled", False):
                while True:
                    fragments = self._raid0_fragments(key, memory_obj)
                    try:
                        self._raid0_write_fragments(key, memory_obj, fragments)
                        break
                    except OSError as exc:
                        if exc.errno not in (errno.EIO, errno.ENODEV, errno.ENXIO):
                            raise
                        if not self._raid0_active_members():
                            raise
            else:
                self.write_file(buffer, path)
        except Exception:
            memory_obj.ref_count_down()
            self.disk_worker.remove_put_task(key)
            if getattr(self, "raid0_enabled", False):
                with self._raid0_lock:
                    self._raid0_chunk_positions.pop(key, None)
            raise
        self.usage += size
        self.stats_monitor.update_local_storage_usage(self.usage)

        # ref count down here because there's a ref_count_up in
        # `submit_put_task` above.
        # Ref count down better be before `insert_key` for testing
        # purposes (e.g., testing mem_leak).
        # TODO(Jiayi): This could be problematic if the
        # freed memory object is immediately reused.
        size = memory_obj.get_physical_size()
        shape = memory_obj.metadata.shape
        dtype = memory_obj.metadata.dtype
        fmt = memory_obj.metadata.fmt
        cached_positions = memory_obj.metadata.cached_positions
        memory_obj.ref_count_down()

        self.insert_key(
            key,
            size,
            shape,
            dtype,
            fmt,
            cached_positions=cached_positions,
            stripe_fragments=fragments,
        )

        self.disk_worker.remove_put_task(key)

        # Call the completion callback if provided
        if on_complete_callback is not None:
            try:
                on_complete_callback(key)
            except Exception as e:
                logger.warning("on_complete_callback failed for key %s: %s", key, e)

    @_lmcache_nvtx_annotate
    @torch.inference_mode()
    def async_repair_bytes_to_disk(
        self,
        key: CacheEngineKey,
        memory_obj: MemoryObj,
        repair_context: dict[str, Any],
    ) -> None:
        """Atomically publish reconstructed KV and mark its metadata repaired."""
        if getattr(self, "raid0_enabled", False) and "token_start" in repair_context:
            self._raid0_repair_fragment(key, memory_obj, repair_context)
            return
        buffer = memory_obj.byte_array
        final_path = self._key_to_path(key)
        temp_path = f"{final_path}.repair-{uuid.uuid4().hex}.tmp"
        status = "complete"
        tp_rank = (
            torch.distributed.get_rank()
            if torch.distributed.is_available() and torch.distributed.is_initialized()
            else int(os.environ.get("LOCAL_RANK", "-1"))
        )
        try:
            self.write_file(buffer, temp_path)
            os.replace(temp_path, final_path)
            size = memory_obj.get_physical_size()
            shape = memory_obj.metadata.shape
            dtype = memory_obj.metadata.dtype
            fmt = memory_obj.metadata.fmt
            cached_positions = memory_obj.metadata.cached_positions
            with self.disk_lock:
                previous = self.dict.get(key)
                pin_count = previous.pin_count if previous is not None else 0
                generation = previous.generation + 1 if previous is not None else 1
                previous_size = previous.size if previous is not None else 0
                self.dict[key] = DiskCacheMetadata(
                    final_path,
                    size,
                    shape,
                    dtype,
                    cached_positions,
                    fmt,
                    pin_count,
                    repaired=True,
                    generation=generation,
                )
                if previous is None:
                    self.cache_policy.update_on_put(key)
                else:
                    self.cache_policy.update_on_hit(key, self.dict)
                size_delta = size - previous_size
                self.current_cache_size += size_delta
                self.usage += size_delta
                self.stats_monitor.update_local_storage_usage(self.usage)
        except Exception:
            status = "failed"
            logger.exception("Failed to persist repaired disk chunk %s", key)
            try:
                os.remove(temp_path)
            except FileNotFoundError:
                pass
        finally:
            memory_obj.ref_count_down()
            self.disk_worker.remove_put_task(key)
            logger.info(
                "SSD_REPAIR_STORE status=%s request_id=%s execution_id=%s "
                "token_start=%s token_end=%s tp_rank=%d key=%s timestamp=%.9f",
                status,
                repair_context.get("request_id"),
                repair_context.get("execution_id"),
                repair_context.get("token_start"),
                repair_context.get("token_end"),
                tp_rank,
                key,
                time.monotonic(),
            )

    def _raid0_repair_fragment(
        self, key: CacheEngineKey, memory_obj: MemoryObj, context: dict[str, Any]
    ) -> None:
        """Replace one missing stripe on the current active member set."""
        start = int(context["token_start"])
        end = int(context["token_end"])
        status = "complete"
        temp_path: str | None = None
        try:
            with self._raid0_lock:
                chunk_start = self._raid0_chunk_positions.get(key)
            if chunk_start is None:
                raise ValueError("missing RAID0 chunk position during repair")
            relative_start = start - chunk_start
            relative_end = end - chunk_start
            with self.disk_lock:
                old_meta = self.dict.get(key)
            if old_meta is None or old_meta.stripe_fragments is None:
                raise ValueError("missing RAID0 stripe metadata during repair")
            old_fragment = next(
                (
                    fragment
                    for fragment in old_meta.stripe_fragments
                    if fragment.start == relative_start and fragment.end == relative_end
                ),
                None,
            )
            if old_fragment is None:
                raise ValueError("repair range does not match a stored stripe")
            members = self._raid0_active_members()
            if not members:
                raise OSError(errno.ENODEV, "no healthy RAID0 members")
            member = members[(start // self.raid0_stripe_tokens) % len(members)]
            path = self._raid0_fragment_path(key, member, relative_start)
            temp_path = f"{path}.repair-{uuid.uuid4().hex}.tmp"
            self.write_file(memory_obj.byte_array, temp_path)
            os.replace(temp_path, path)
            replacement = StripeFragment(path, member, relative_start, relative_end)
            with self.disk_lock:
                current = self.dict.get(key)
                if current is None or current.stripe_fragments is None:
                    raise RuntimeError("RAID0 metadata disappeared during repair")
                current.stripe_fragments = tuple(
                    replacement if item.start == relative_start else item
                    for item in current.stripe_fragments
                )
                current.path = current.stripe_fragments[0].path
                current.repaired = True
                current.generation += 1
            if old_fragment.path != path:
                try:
                    os.remove(old_fragment.path)
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    if exc.errno not in (errno.EIO, errno.ENODEV, errno.ENXIO):
                        raise
        except Exception:
            status = "failed"
            logger.exception("Failed to repair RAID0 stripe for %s", key)
            if temp_path is not None:
                try:
                    os.remove(temp_path)
                except FileNotFoundError:
                    pass
        finally:
            memory_obj.ref_count_down()
            self.disk_worker.remove_put_task((key, start))
            logger.info(
                "SSD_REPAIR_STORE status=%s request_id=%s execution_id=%s "
                "token_start=%s token_end=%s key=%s",
                status,
                context.get("request_id"),
                context.get("execution_id"),
                start,
                end,
                key,
            )

    @_lmcache_nvtx_annotate
    def batched_async_load_bytes_from_disk(
        self,
        paths: list[str],
        keys: list[CacheEngineKey],
        memory_objs: list[MemoryObj],
        write_back: bool = False,
    ) -> list[MemoryObj]:
        """
        Async load bytearray from disk.
        """

        logger.debug("Executing `async_load_bytes` from disk.")
        # TODO (Jiayi): handle the case where loading fails.
        loaded_mem_objs: list[MemoryObj] = []
        for path, key, mem_obj in zip(paths, keys, memory_objs, strict=False):
            buffer = mem_obj.byte_array
            if not self.read_file(key, buffer, path):
                mem_obj.ref_count_down()
                with self.disk_lock:
                    if key in self.dict:
                        self.dict[key].unpin()
                continue

            # TODO(Jiayi): Please recover the metadata in a more
            # elegant way in the future.
            cached_positions = self.dict[key].cached_positions
            mem_obj.metadata.cached_positions = cached_positions

            with self.disk_lock:
                self.dict[key].unpin()

            loaded_mem_objs.append(mem_obj)

        return loaded_mem_objs

    def load_bytes_from_disk(
        self,
        key: CacheEngineKey,
        path: str,
        dtype: torch.dtype,
        shape: torch.Size,
        fmt: MemoryFormat,
    ) -> Optional[MemoryObj]:
        """
        Load bytearray from disk.
        """

        if getattr(self, "raid0_enabled", False):
            with self.disk_lock:
                meta = self.dict.get(key)
            if meta is not None and meta.stripe_fragments is not None:
                return self._raid0_load_chunk(key, meta)

        memory_obj = self.local_cpu_backend.allocate(shape, dtype, fmt)
        assert memory_obj is not None, "Memory allocation failed during disk load."

        buffer = memory_obj.byte_array
        if not self.read_file(key, buffer, path):
            memory_obj.ref_count_down()
            return None

        # TODO(Jiayi): Please recover the metadata in a more
        # elegant way in the future.
        cached_positions = self.dict[key].cached_positions
        memory_obj.metadata.cached_positions = cached_positions

        return memory_obj

    def write_file(self, buffer, path):
        start_time = time.time()
        size = len(buffer)
        if self.use_odirect and size % self.os_disk_bs != 0:
            raise RuntimeError(
                f"O_DIRECT write size {size} is not aligned to "
                f"filesystem block size {self.os_disk_bs}"
            )
        if not self.use_odirect:
            with open(path, "wb") as f:
                f.write(buffer)
        else:
            fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_DIRECT, 0o644)
            try:
                written = os.write(fd, buffer)
            finally:
                os.close(fd)
            if written != size:
                raise OSError(f"short O_DIRECT write: expected {size}, wrote {written}")
        disk_write_time = time.time() - start_time
        if disk_write_time > 0:
            logger.debug(
                "Disk write size: %s bytes, Bandwidth: %.2f MB/s",
                size,
                size / disk_write_time / 1e6,
            )
        else:
            logger.debug("Disk write size: %s bytes", size)

    def _load_fault_spec(self) -> dict[str, Any]:
        if self._fault_spec_path is None:
            return self._fault_spec
        try:
            stat = os.stat(self._fault_spec_path)
        except FileNotFoundError:
            self._fault_spec_mtime = None
            self._fault_spec = {}
            return self._fault_spec
        if self._fault_spec_mtime == stat.st_mtime:
            return self._fault_spec
        try:
            with open(self._fault_spec_path) as f:
                loaded_spec = json.load(f)
        except Exception as e:
            logger.warning(
                "Failed to load SSD failure fault spec %s: %s",
                self._fault_spec_path,
                e,
            )
            loaded_spec = {}
        self._fault_spec_mtime = stat.st_mtime
        self._fault_spec = loaded_spec if isinstance(loaded_spec, dict) else {}
        return self._fault_spec

    def _fault_context(self):
        lock = getattr(self, "_fault_lock", None)
        return lock if lock is not None else nullcontext()

    def _should_inject_read_failure(self, key: CacheEngineKey) -> bool:
        with getattr(self, "disk_lock", nullcontext()):
            metadata = getattr(self, "dict", {}).get(key)
            if metadata is not None and metadata.repaired:
                return False
        spec = self._load_fault_spec()
        if not spec or not spec.get("enabled", False):
            return False

        key_string = key.to_string()
        chunk_hash = str(key.chunk_hash)

        fail_chunk_hashes = {str(v) for v in spec.get("fail_chunk_hashes", [])}
        if chunk_hash in fail_chunk_hashes:
            return True

        fail_key_substrings = [str(v) for v in spec.get("fail_key_substrings", [])]
        if any(substr in key_string for substr in fail_key_substrings):
            return True

        raw_fail_chunk_indices = [int(v) for v in spec.get("fail_chunk_indices", [])]
        if raw_fail_chunk_indices:
            with self._fault_context():
                request_indices = getattr(self, "_fault_key_request_indices", {})
                request_lengths = getattr(self, "_fault_key_request_lengths", {})
                chunk_index = request_indices.get(key_string)
                request_len = request_lengths.get(
                    key_string, len(getattr(self, "keys_in_request", []))
                )
            fail_chunk_indices = {
                index if index >= 0 else request_len + index
                for index in raw_fail_chunk_indices
            }
            if chunk_index in fail_chunk_indices:
                return True

        raw_modulo = spec.get("fail_chunk_index_modulo")
        if raw_modulo is not None:
            try:
                modulo = int(raw_modulo)
                remainder = int(spec.get("fail_chunk_index_remainder", 0))
            except (TypeError, ValueError):
                modulo = 0
                remainder = 0
            with self._fault_context():
                chunk_index = getattr(self, "_fault_key_request_indices", {}).get(
                    key_string
                )
            if (
                modulo > 0
                and 0 <= remainder < modulo
                and chunk_index is not None
                and chunk_index % modulo == remainder
            ):
                return True

        with self._fault_context():
            self._fault_read_counter += 1
            read_counter = self._fault_read_counter
        fail_read_indices = {int(v) for v in spec.get("fail_read_indices", [])}
        if read_counter in fail_read_indices:
            return True

        with self._fault_context():
            key_ordinals = getattr(self, "_fault_key_ordinals", {})
            if key_string not in key_ordinals:
                key_ordinals[key_string] = len(key_ordinals)
                self._fault_key_ordinals = key_ordinals
            key_ordinal = key_ordinals[key_string]
        fail_key_ordinals = {int(v) for v in spec.get("fail_key_ordinals", [])}
        if key_ordinal in fail_key_ordinals:
            return True

        fail_rate = float(spec.get("fail_rate", 0.0) or 0.0)
        if fail_rate <= 0:
            return False
        if fail_rate >= 1:
            return True
        seed = int(spec.get("seed", 0) or 0)
        digest = hashlib.sha256(f"{seed}:{key_string}".encode()).digest()
        value = int.from_bytes(digest[:8], "big") / float(1 << 64)
        return value < fail_rate

    @_lmcache_nvtx_annotate
    def read_file(self, key, buffer, path) -> bool:
        tp_rank = (
            torch.distributed.get_rank()
            if torch.distributed.is_available() and torch.distributed.is_initialized()
            else int(os.environ.get("LOCAL_RANK", "-1"))
        )
        io_mode = "odirect" if self.use_odirect else "buffered"
        if getattr(self, "_smoke_read_delay_s", 0.0):
            time.sleep(self._smoke_read_delay_s)
        if self._should_inject_read_failure(key):
            logger.warning("Injected SSD read failure for key %s", key)
            if self._fault_spec_path is not None:
                logger.info(
                    "SSD_BENCH_READ status=injected_failure bytes=0 seconds=0 "
                    "io_mode=%s tp_rank=%d key=%s",
                    io_mode,
                    tp_rank,
                    key,
                )
            return False

        start_time = time.time()
        size = len(buffer)
        fblock_aligned = size % self.os_disk_bs == 0
        if not fblock_aligned and self.use_odirect:
            raise RuntimeError(
                f"O_DIRECT read size {size} is not aligned to "
                f"filesystem block size {self.os_disk_bs}"
            )

        try:
            if not self.use_odirect:
                with open(path, "rb") as f:
                    bytes_read = f.readinto(buffer)
            else:
                fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
                with os.fdopen(fd, "rb", buffering=0) as fdo:
                    bytes_read = fdo.readinto(buffer)
        except FileNotFoundError:
            logger.warning("File not found on disk: %s", path)
            if not getattr(self, "raid0_enabled", False) and self.dict.get(key, None):
                self.dict.pop(key)
            return False
        except OSError:
            logger.exception(
                "SSD_BENCH_READ status=error bytes=0 seconds=0 "
                "io_mode=%s tp_rank=%d key=%s",
                io_mode,
                tp_rank,
                key,
            )
            raise

        if bytes_read != size:
            raise OSError(
                f"short {io_mode} read for {path}: expected {size}, read {bytes_read}"
            )

        with self.disk_lock:
            repaired = bool(
                (metadata := self.dict.get(key)) is not None and metadata.repaired
            )
        if repaired:
            logger.info(
                "SSD_REPAIR_REUSE source=ssd tp_rank=%d key=%s timestamp=%.9f",
                tp_rank,
                key,
                time.monotonic(),
            )
        disk_read_time = time.time() - start_time
        if self._fault_spec_path is not None:
            logger.info(
                "SSD_BENCH_READ status=success bytes=%d seconds=%.9f "
                "io_mode=%s tp_rank=%d key=%s",
                size,
                disk_read_time,
                io_mode,
                tp_rank,
                key,
            )
        if disk_read_time > 0:
            logger.debug(
                "Disk read size: %s bytes, Bandwidth: %.2f MB/s",
                size,
                size / disk_read_time / 1e6,
            )
        else:
            logger.debug("Disk read size: %s bytes", size)
        return True

    def get_allocator_backend(self) -> LocalCPUBackend:
        return self.local_cpu_backend

    def close(self) -> None:
        if self.batched_msg_sender is not None:
            self.batched_msg_sender.close()
        self._read_thread_pool.shutdown(wait=True)
        self.disk_worker.close()
