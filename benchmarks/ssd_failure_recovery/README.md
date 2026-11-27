# SSD Failure Recovery Benchmark

## Physical token-striped LocalDiskBackend

`LocalDiskBackend` can place token stripes of each 256-token LMCache chunk on
multiple filesystem paths. This is disabled by default. For two physical NVMe
filesystems, set:

```yaml
chunk_size: 256
local_disk: /data02/lmcache-raid0,/data03/lmcache-raid0
extra_config:
  local_disk_raid0_enabled: true
  local_disk_raid0_stripe_tokens: 16
  use_odirect: true
  local_cpu.pinned_align_bytes: 4096
```

Supported stripe sizes are 16, 32, 64, 128, 256, and 512 tokens. Placement
continues across LMCache chunk boundaries, so a 512-token stripe assigns two
successive chunks to the same member. Both TP ranks use all configured paths;
the existing `local_disk_path_sharding: by_gpu` behavior applies when the
RAID0 switch is off. A failed member is removed from placement for new writes.
Existing readable stripes stay in place; missing stripes can be recomputed and
written to the remaining members. Missing stripes at the end of a request are
also repaired when the recomputed chunk is stored. A failed member is not
rejoined automatically.

Run the isolated two-NVMe O_DIRECT storage smoke for all six sizes:

```bash
PYTHONPATH=./LMCache:./vllm .venv/bin/python \
  LMCache/benchmarks/ssd_failure_recovery/smoke_local_disk_raid0.py
```

Run a bounded Qwen3-8B TP=2 recovery smoke for one size:

```bash
PYTHONPATH=./LMCache:./vllm .venv/bin/python \
  Benchmark/Evaluation/TokenLength/scripts/smoke_raid0.py --stripe-tokens 16
```

This benchmark profiles vLLM V1 + LMCache V1 service degradation under local SSD read failures.
It compares:

- `normal`: LMCache enabled, no injected SSD failure; normal no-hole service baseline.
- `full_recompute`: LMCache enabled with injected SSD read failure and KV hole recovery disabled. Only the contiguous prefix before the first failed chunk is reused; readable suffix chunks after the hole are intentionally not reused and are recomputed by prefill.
- `two_stage`: LMCache enabled with injected SSD read failure and KV hole recovery enabled. Readable suffix chunks after a hole are loaded first, the hole is recomputed, then the already-loaded suffix is skipped.

A strict cold run with no LMCache connector is not the `full_recompute` mode in this benchmark. It can be useful as an extra lower-bound reference, but it should be reported separately, for example as `cold_no_lmcache`.

## Prepare Data

Convert local LEval/LooGLE JSON or JSONL files into the benchmark JSONL format:

```bash
python3 LMCache/benchmarks/ssd_failure_recovery/prepare_dataset.py \
  --dataset leval \
  --input /path/to/leval/*.jsonl \
  --output /tmp/leval_bench.jsonl \
  --model /path/to/tokenizer-or-model \
  --max-tokens 128 \
  --limit 128
```

`--model` is optional. Without it, prompt tokens are estimated by character count.

## Fault Injection

Set LMCache `extra_config.ssd_failure_fault_spec_path` to a JSON file path. The benchmark writes
that file before warmup and before measured traffic. The local disk backend reloads it by mtime.

Supported spec fields:

```json
{
  "enabled": true,
  "fail_chunk_hashes": ["123"],
  "fail_key_substrings": ["some-key-fragment"],
  "fail_key_ordinals": [1, 3],
  "fail_read_indices": [2],
  "fail_chunk_index_modulo": 2,
  "fail_chunk_index_remainder": 1,
  "fail_rate": 0.1,
  "seed": 0
}
```

`fail_key_ordinals` is useful for deterministic single-request `hit/miss/hit` smoke profiles.
For large concurrent profiles, prefer exact `fail_chunk_hashes` when available, or rate-based runs.

`--fault-pattern raid0_even` fails zero-based chunk indices `1, 3, 5, ...`.
This corresponds to human-numbered chunks 2, 4, 6, ... and preserves the first
256-token chunk as a readable prefix.

The persisted matrix selects
`kv_hole_recovery_ranged_forward_impl=generic`.  Ranged metadata and slot
mapping are installed by the model runner and the ordinary model `forward()`
is used.  The temporary Qwen3-owned `forward_ranged()` implementation remains
available with value `model` for compatibility and A/B profiling until the
generic end-to-end results have been reviewed.

## Run

Validate the concurrency-2 multi-request ranged path without starting the
formal LEval/LooGLE matrix or replacing canonical results:

```bash
PYTHONPATH=./vllm:./LMCache .venv/bin/python \
  LMCache/benchmarks/ssd_failure_recovery/run_consistent_matrix.py \
  --config Benchmark/results/parallel_two_request/configs/ssd_failure_recovery_matrix.json \
  --preflight-only
```

The preflight writes both the ordinary two-client probe (`preflight.json`) and
a deterministic 128-token-ID correctness probe (`batched-preflight.json`) into
`Benchmark/results/parallel_two_request/.consistent_matrix_preflight/`. The RAID0 correctness probe
uses a longer stable completion suffix so each request has more than 8192 hole
tokens and must commit a partial slice before its final slice. Exact token IDs
are compared with full recompute.

Independent API requests can report their synchronous load failures in
adjacent scheduler steps. In that case `multi_request_same_step` is false even
though both requests are concurrent: strict recovery priority intentionally
does not wait for or admit another waiting request. Same-step multi-request
packing is therefore forced deterministically in scheduler/model-runner tests;
the live preflight records whether ingress happened to make both plans ready in
the same step.

Start vLLM with the LMCache connector enabled for all three benchmark modes. Select the LMCache config by mode:

- `configs/normal.yaml`: no fault during measured traffic.
- `configs/full_recompute.yaml`: fault injection enabled by the benchmark, `enable_kv_hole_recovery: false`, prefix-only fallback.
- `configs/two_stage.yaml`: fault injection enabled by the benchmark, `enable_kv_hole_recovery: true`, suffix reuse path.

You can start vLLM yourself, or let `run_profile.py` launch it with `--server-command`. A typical serving command is:

```bash
LMCACHE_CONFIG_FILE=LMCache/benchmarks/ssd_failure_recovery/configs/two_stage.yaml \
python3 -m vllm.entrypoints.openai.api_server \
  --model /path/to/model \
  --kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}'
```

```bash
python3 LMCache/benchmarks/ssd_failure_recovery/run_profile.py \
  --dataset Benchmark/prepared/leval_qwen3_40k_profile6.jsonl \
  --mode two_stage \
  --model /home/libw/MyProject/recover_fw/models/Qwen3-8B \
  --fault-spec-path /tmp/lmcache-ssd-failure-bench/fault_spec.json \
  --fault-pattern middle \
  --warmup \
  --concurrency 2
```

When `--output` is omitted, `run_profile.py` writes the result to the canonical
one-hole directory:

```text
Benchmark/results/parallel_two_request/one-hole_recover_qwen3_8b/<dataset>_<mode>.json
```

Use `--output` for a single custom filename or `--output-dir` to override the
canonical directory while retaining the `<dataset>_<mode>.json` naming scheme.

Summarize one or more runs:

```bash
python3 LMCache/benchmarks/ssd_failure_recovery/summarize_results.py \
  Benchmark/results/parallel_two_request/one-hole_recover_qwen3_8b/leval_*.json \
  Benchmark/results/parallel_two_request/one-hole_recover_qwen3_8b/loogle_*.json \
  --output-json Benchmark/results/parallel_two_request/one-hole_recover_qwen3_8b/summary.json \
  --output-md Benchmark/results/parallel_two_request/one-hole_recover_qwen3_8b/summary.md
```

## One-service RAID0 matrix

The matrix runner keeps one Qwen3-8B TP=2 service alive for the complete
LEval/LooGLE x normal/full-recompute/two-stage experiment. Recovery is selected
per request through `kv_transfer_params`; all modes therefore share the same
disk cache keys. The service is stopped once in a `finally` block.

```bash
python3 LMCache/benchmarks/ssd_failure_recovery/run_matrix.py \
  --leval-dataset Benchmark/prepared/leval_qwen3_40k_profile6.jsonl \
  --loogle-dataset Benchmark/prepared/loogle_qwen3_40k_profile6.jsonl \
  --model /home/libw/MyProject/recover_fw/models/Qwen3-8B \
  --lmcache-config LMCache/benchmarks/ssd_failure_recovery/configs/raid0_matrix.yaml \
  --output-dir Benchmark/results/parallel_two_request/raid0_recover_qwen3_8b \
  --concurrency 2 \
  --repeats 3
```

`--output-dir` defaults to `Benchmark/results/parallel_two_request/raid0_recover_qwen3_8b`, so the
explicit option above documents the canonical location but may be omitted.

Each pass has a fault-free warmup. The runner first performs a one-request
two-stage preflight, then runs 18 measured passes with rotating mode order.
`summary.md` contains latency, throughput, logical KV read bandwidth, GPU load
bandwidth, recompute tokens, skipped suffix tokens, and hole counts. OS-level
physical read bytes remain available in `summary.json`; buffered reads may be
served by the Linux page cache.

## Profiled two-stage O_DIRECT suite

`run_two_stage_suite.py` reruns only `two_stage` for both one-hole and RAID0.
It starts one Qwen3-8B TP=2 service, performs three LEval and three LooGLE
passes per scenario, then stops the complete service process group. The
dedicated configuration uses aligned O_DIRECT I/O on `/data03`; it does not
fall back to buffered reads.

The server command enables Qwen3/FlashAttention batched-segment recovery with
group size 4, skips a failed synchronous load before its doomed initial
forward, and sets `--max-num-batched-tokens 8192`. Ready recovery requests have
strict priority over ordinary prefill/decode. Multiple requests share one
ranged-prefill step when their next groups fit; larger aggregate recovery is
split fairly at group boundaries across steps. Unsupported model or attention
combinations fall back to the existing sequential recovery path.

The equivalent connector settings are:

```json
{
  "kv_hole_recovery_execution": "batched_segment",
  "kv_hole_recovery_group_size": 4,
  "kv_hole_recovery_ranged_forward_impl": "generic",
  "skip_failed_sync_forward": true
}
```

P3 的通用流水执行需要显式选择，不改变现有默认路径：

```json
{
  "kv_hole_recovery_execution": "pipelined_segment",
  "kv_hole_recovery_group_size": 4,
  "kv_hole_recovery_pipeline_prefetch_groups": 2,
  "kv_hole_recovery_ranged_forward_impl": "generic",
  "skip_failed_sync_forward": true
}
```

正式矩阵使用 `Benchmark/results/parallel_two_request/configs/ssd_failure_recovery_pipeline.json`。该配置把新结果写入
各 scenario 下的 `pipeline_overlap/`，不会覆盖 `two_stage/`、
`batched_recover/` 或 `multi_request/`。运行前应先完成单请求 preflight；P3
实现阶段不直接启动 LEval/LooGLE 全量矩阵。

The generic path installs ranged metadata and slot mappings in vLLM's standard
forward context, then calls the model's ordinary `forward()`. It is currently
restricted to standard paged-attention decoder layers, Model Runner V2, eager
execution, FlashAttention, PP=1 and DCP=1. Qwen3-8B is covered by the numerical
and live-service tests; additional model families still require compatibility
validation. The temporary value `model` selects the old Qwen3-owned path for
A/B comparison until the generic end-to-end benchmark has been reviewed.

A recovery request owns its scheduler step. Normal requests with request-local
recovery disabled do not build ranged metadata and do not execute the new TP
load-status check.

```bash
./.venv/bin/python \
  LMCache/benchmarks/ssd_failure_recovery/run_two_stage_suite.py \
  --leval-dataset Benchmark/prepared/leval_qwen3_40k_profile6.jsonl \
  --loogle-dataset Benchmark/prepared/loogle_qwen3_40k_profile6.jsonl \
  --model /home/libw/MyProject/recover_fw/models/Qwen3-8B \
  --lmcache-config \
    LMCache/benchmarks/ssd_failure_recovery/configs/two_stage_nvme_odirect.yaml \
  --port 8011 \
  --concurrency 2 \
  --repeats 3 \
  --result-name generic_recover
```

Use `generic_recover` for the first full comparison so the reviewed
`multi_request` result remains intact. Do not publish it over the canonical
result until end-to-end TTFT, E2E, throughput, and goodput have been reviewed.

The runner writes to a staging directory first. Once all 12 passes validate,
it replaces only the two-stage files and summaries in:

```text
Benchmark/results/parallel_two_request/one-hole_recover_qwen3_8b/<result-name>/
Benchmark/results/parallel_two_request/raid0_recover_qwen3_8b/<result-name>/
```

`--result-name` defaults to `batched_recover`; use `multi_request` for the P1
strict-priority, multi-request packing and fair group-slicing experiment. The
runner builds both scenario directories under one staging root and publishes
them atomically only after all measured passes and validators succeed.

The previous sequential two-stage profile is archived under `two_stage/` in
each scenario directory. Raw normal and full-recompute files remain in their
existing locations, while each `batched_recover/summary.*` contains only the
new batched-segment runs. `KV_HOLE_PROFILE=1` is set by the runner and records
scheduler, input preparation, CUDA forward, output update, and round wall-time.
TP collective timing is intentionally omitted.

Ordinary decode rounds are not profiled by default. Pass `--profile-decode`
to `run_two_stage_suite.py` when investigating post-TTFT stalls. This sets
`KV_HOLE_PROFILE_DECODE=1` only for that server and records, for every pure
decode step, scheduler time, model-executor wait, output-update time, complete
round wall time, input preparation, and CUDA forward time. The switch is
separate from `KV_HOLE_PROFILE` because per-step CUDA events, synchronization,
and logs can perturb throughput. Without the flag no decode CUDA events or
decode profile records are created.

Additional batched-recovery fields include `initial_forward_skipped`,
`load_status_check_us`, ranged hole/token/group counts, and CUDA times for QKV,
KV scatter, attention, output projection plus MLP, and the complete ranged
forward. TP latency is aggregated by taking the slower rank; byte counts are
summed. The scheduler completion timestamp is emitted only after the final
ranged CUDA event has completed.

For correctness preflight, use a stable long prompt and compare 128 greedy
token IDs against full recompute. Some open-ended LEval prompts have near-tied
next-token logits and can diverge after many autoregressive steps even between
two fault-free TP runs. Such prompts must also be evaluated with the configured
KV/logit numerical tolerances rather than treating the entire generated token
sequence as a deterministic oracle.
