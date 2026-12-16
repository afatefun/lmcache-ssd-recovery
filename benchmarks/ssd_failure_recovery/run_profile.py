#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Profile vLLM+LMCache SSD failure recovery with OpenAI streaming requests."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import aiohttp  # type: ignore
except Exception:  # pragma: no cover - dry-run does not need aiohttp.
    aiohttp = None


@dataclass
class BenchRequest:
    request_id: str
    prompt: str
    max_tokens: int
    dataset: str
    task: str
    prompt_tokens: int = 0
    length_bucket: str | None = None


@dataclass
class BenchResult:
    request_id: str
    dataset: str
    task: str
    prompt_tokens: int
    output_tokens: int
    ttft_s: float | None
    latency_s: float | None
    success: bool
    error: str = ""


MODE_SEMANTICS = {
    "normal": (
        "LMCache enabled, no injected SSD read failure; normal no-hole "
        "prefix-cache service baseline."
    ),
    "full_recompute": (
        "LMCache enabled with injected SSD read failure, but KV hole recovery "
        "disabled. Only the contiguous prefix before the first failed chunk is "
        "reused; readable suffix chunks after the hole are not reused and are "
        "recomputed by prefill."
    ),
    "two_stage": (
        "LMCache enabled with injected SSD read failure and KV hole recovery "
        "enabled. Readable suffix chunks after a failed hole are loaded first, "
        "then the hole is recomputed and the loaded suffix is skipped."
    ),
}

DEFAULT_OUTPUT_DIR = Path(
    "Benchmark/results/parallel_two_request/one-hole_recover_qwen3_8b"
)


def load_requests(path: Path, limit: int | None = None) -> list[BenchRequest]:
    requests: list[BenchRequest] = []
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            requests.append(
                BenchRequest(
                    request_id=str(row.get("request_id") or f"req-{len(requests)}"),
                    prompt=str(row["prompt"]),
                    max_tokens=int(row.get("max_tokens") or 128),
                    dataset=str(row.get("dataset") or "unknown"),
                    task=str(row.get("task") or "unknown"),
                    prompt_tokens=int(row.get("prompt_tokens") or 0),
                    length_bucket=row.get("length_bucket"),
                )
            )
            if limit is not None and len(requests) >= limit:
                break
    return requests


def fault_spec_for_pattern(pattern: str, seed: int, rate: float) -> dict[str, Any]:
    if pattern == "none":
        return {"enabled": False}
    if pattern == "middle":
        return {"enabled": True, "fail_chunk_indices": [1], "seed": seed}
    if pattern == "multiple":
        return {"enabled": True, "fail_chunk_indices": [1, 3], "seed": seed}
    if pattern == "tail":
        return {"enabled": True, "fail_chunk_indices": [-1], "seed": seed}
    if pattern == "rate":
        return {"enabled": True, "fail_rate": rate, "seed": seed}
    if pattern == "raid0_even":
        return {
            "enabled": True,
            "fail_chunk_index_modulo": 2,
            "fail_chunk_index_remainder": 1,
        }
    raise ValueError(f"Unknown fault pattern: {pattern}")


def fault_spec_for_mode(
    mode: str, pattern: str, seed: int, rate: float
) -> dict[str, Any]:
    if mode == "normal":
        return {"enabled": False}
    return fault_spec_for_pattern(pattern, seed, rate)


def write_fault_spec(path: Path | None, spec: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(spec, indent=2, sort_keys=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w") as temporary:
            temporary.write(serialized)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_name, path)
    finally:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass


def extra_body_for_mode(
    mode: str, extra_body: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Attach a request-local recovery mode without changing cache tags."""
    body = dict(extra_body or {})
    kv_transfer_params = dict(body.get("kv_transfer_params") or {})
    kv_transfer_params["lmcache.enable_kv_hole_recovery"] = mode == "two_stage"
    body["kv_transfer_params"] = kv_transfer_params
    return body


def read_proc_io(pid: int | None) -> dict[str, int]:
    if pid is None:
        return {}
    path = Path(f"/proc/{pid}/io")
    if not path.exists():
        return {}
    values: dict[str, int] = {}
    try:
        with path.open() as f:
            for line in f:
                key, _, value = line.partition(":")
                try:
                    values[key.strip()] = int(value.strip())
                except ValueError:
                    pass
    except OSError:
        return {}
    return values


def _proc_ppid(pid: int) -> int | None:
    try:
        with Path(f"/proc/{pid}/stat").open() as f:
            parts = f.read().split()
        return int(parts[3])
    except Exception:
        return None


def collect_descendant_pids(root_pid: int | None) -> list[int]:
    if root_pid is None:
        return []
    children: dict[int, list[int]] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        ppid = _proc_ppid(pid)
        if ppid is not None:
            children.setdefault(ppid, []).append(pid)
    result = [root_pid]
    stack = [root_pid]
    while stack:
        parent = stack.pop()
        for child in children.get(parent, []):
            result.append(child)
            stack.append(child)
    return sorted(set(result))


def read_proc_io_tree(root_pid: int | None) -> dict[str, int]:
    totals: dict[str, int] = {}
    for pid in collect_descendant_pids(root_pid):
        for key, value in read_proc_io(pid).items():
            totals[key] = totals.get(key, 0) + value
    return totals


async def send_completion(
    session: Any,
    request: BenchRequest,
    api_url: str,
    model: str,
    temperature: float,
    extra_body: dict[str, Any] | None,
) -> BenchResult:
    headers = {"Content-Type": "application/json", "x-request-id": request.request_id}
    api_key = os.environ.get("OPENAI_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload: dict[str, Any] = {
        "model": model,
        "prompt": request.prompt,
        "max_tokens": request.max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra_body:
        payload.update(extra_body)

    start = time.perf_counter()
    first_token_at: float | None = None
    output_tokens = 0
    try:
        async with session.post(api_url, json=payload, headers=headers) as response:
            if response.status != 200:
                text = await response.text()
                return BenchResult(
                    request.request_id,
                    request.dataset,
                    request.task,
                    request.prompt_tokens,
                    0,
                    None,
                    time.perf_counter() - start,
                    False,
                    f"HTTP {response.status}: {text[:500]}",
                )
            buffer = ""
            async for raw in response.content.iter_any():
                buffer += raw.decode("utf-8", errors="ignore")
                while "\n\n" in buffer:
                    message, buffer = buffer.split("\n\n", 1)
                    message = message.strip()
                    if not message or message.startswith(":"):
                        continue
                    if not message.startswith("data: "):
                        continue
                    data = message.removeprefix("data: ").strip()
                    if data == "[DONE]":
                        continue
                    chunk = json.loads(data)
                    choices = chunk.get("choices") or []
                    if choices:
                        text = choices[0].get("text") or ""
                        if text and first_token_at is None:
                            first_token_at = time.perf_counter()
                        if text:
                            output_tokens += 1
                    usage = chunk.get("usage")
                    if usage and usage.get("completion_tokens") is not None:
                        output_tokens = int(usage["completion_tokens"])
        end = time.perf_counter()
        return BenchResult(
            request.request_id,
            request.dataset,
            request.task,
            request.prompt_tokens,
            output_tokens,
            None if first_token_at is None else first_token_at - start,
            end - start,
            first_token_at is not None,
            "" if first_token_at is not None else "no streamed token received",
        )
    except Exception as exc:
        return BenchResult(
            request.request_id,
            request.dataset,
            request.task,
            request.prompt_tokens,
            0,
            None,
            time.perf_counter() - start,
            False,
            repr(exc),
        )


async def run_pass(
    requests: list[BenchRequest],
    api_url: str,
    model: str,
    concurrency: int,
    temperature: float,
    extra_body: dict[str, Any] | None,
) -> list[BenchResult]:
    if aiohttp is None:
        raise RuntimeError("aiohttp is required for non-dry-run profiling")
    timeout = aiohttp.ClientTimeout(total=6 * 60 * 60)
    semaphore = asyncio.Semaphore(concurrency)

    async with aiohttp.ClientSession(timeout=timeout) as session:

        async def bounded(request: BenchRequest) -> BenchResult:
            async with semaphore:
                return await send_completion(
                    session, request, api_url, model, temperature, extra_body
                )

        return await asyncio.gather(*(bounded(request) for request in requests))


def maybe_start_server(command: str | None) -> subprocess.Popen[str] | None:
    if not command:
        return None
    return subprocess.Popen(command, shell=True, text=True, preexec_fn=os.setsid)


def stop_server(process: subprocess.Popen[str] | None) -> None:
    if process is None:
        return
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
        process.wait(timeout=30)
    except Exception:
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Result JSON path. Defaults to <output-dir>/<dataset>_<mode>.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Canonical one-hole result directory used when --output is omitted.",
    )
    parser.add_argument(
        "--mode", required=True, choices=("normal", "full_recompute", "two_stage")
    )
    parser.add_argument("--api-url", default="http://127.0.0.1:8000/v1/completions")
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--server-command", default=None)
    parser.add_argument("--server-ready-sleep", type=float, default=30.0)
    parser.add_argument("--server-pid", type=int, default=None)
    parser.add_argument("--fault-spec-path", type=Path, default=None)
    parser.add_argument(
        "--fault-pattern",
        default="none",
        choices=("none", "middle", "multiple", "tail", "rate", "raid0_even"),
    )
    parser.add_argument("--fault-rate", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--extra-body-json", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    requests = load_requests(args.dataset, args.limit)
    if args.output is None:
        dataset_name = requests[0].dataset if requests else args.dataset.stem
        args.output = args.output_dir / f"{dataset_name}_{args.mode}.json"
    user_extra_body = json.loads(args.extra_body_json) if args.extra_body_json else None
    extra_body = extra_body_for_mode(args.mode, user_extra_body)
    started_at = datetime.now(timezone.utc).isoformat()
    server = maybe_start_server(args.server_command)
    try:
        if server is not None:
            time.sleep(args.server_ready_sleep)
        write_fault_spec(args.fault_spec_path, {"enabled": False})

        if args.dry_run:
            fault_spec = fault_spec_for_mode(
                args.mode, args.fault_pattern, args.seed, args.fault_rate
            )
            write_fault_spec(args.fault_spec_path, fault_spec)
            results = [
                BenchResult(
                    request.request_id,
                    request.dataset,
                    request.task,
                    request.prompt_tokens,
                    0,
                    0.0,
                    0.0,
                    True,
                )
                for request in requests
            ]
            io_before = io_after = {}
        else:
            if args.warmup:
                asyncio.run(
                    run_pass(
                        requests,
                        args.api_url,
                        args.model,
                        args.concurrency,
                        args.temperature,
                        extra_body,
                    )
                )
            fault_spec = fault_spec_for_mode(
                args.mode, args.fault_pattern, args.seed, args.fault_rate
            )
            write_fault_spec(args.fault_spec_path, fault_spec)
            io_before = read_proc_io_tree(args.server_pid)
            measured_start = time.perf_counter()
            results = asyncio.run(
                run_pass(
                    requests,
                    args.api_url,
                    args.model,
                    args.concurrency,
                    args.temperature,
                    extra_body,
                )
            )
            measured_seconds = time.perf_counter() - measured_start
            io_after = read_proc_io_tree(args.server_pid)
            if io_before and io_after:
                read_bytes = io_after.get("read_bytes", 0) - io_before.get(
                    "read_bytes", 0
                )
                cancelled = io_after.get("cancelled_write_bytes", 0) - io_before.get(
                    "cancelled_write_bytes", 0
                )
            else:
                read_bytes = cancelled = 0
    finally:
        stop_server(server)

    payload: dict[str, Any] = {
        "mode": args.mode,
        "mode_semantics": MODE_SEMANTICS[args.mode],
        "requires_lmcache_connector": True,
        "dataset_path": str(args.dataset),
        "api_url": args.api_url,
        "model": args.model,
        "concurrency": args.concurrency,
        "temperature": args.temperature,
        "fault_pattern": args.fault_pattern,
        "request_kv_hole_recovery": args.mode == "two_stage",
        "fault_spec": fault_spec,
        "fault_spec_path": (
            str(args.fault_spec_path) if args.fault_spec_path else None
        ),
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "requests": [asdict(result) for result in results],
        "proc_io_before": io_before,
        "proc_io_after": io_after,
    }
    if not args.dry_run:
        payload["measured_seconds"] = locals().get("measured_seconds", 0)
    if not args.dry_run and io_before and io_after:
        payload["proc_io_delta"] = {
            "read_bytes": read_bytes,
            "cancelled_write_bytes": cancelled,
            "read_bytes_per_s": (
                read_bytes / measured_seconds if measured_seconds > 0 else 0
            ),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(f"Wrote {len(results)} request results to {args.output}")


if __name__ == "__main__":
    main()
