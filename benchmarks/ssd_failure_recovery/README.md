# SSD Failure Recovery Benchmark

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

## Run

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
Benchmark/results/one-hole_recover_qwen3_8b/<dataset>_<mode>.json
```

Use `--output` for a single custom filename or `--output-dir` to override the
canonical directory while retaining the `<dataset>_<mode>.json` naming scheme.

Summarize one or more runs:

```bash
python3 LMCache/benchmarks/ssd_failure_recovery/summarize_results.py \
  Benchmark/results/one-hole_recover_qwen3_8b/leval_*.json \
  Benchmark/results/one-hole_recover_qwen3_8b/loogle_*.json \
  --output-json Benchmark/results/one-hole_recover_qwen3_8b/summary.json \
  --output-md Benchmark/results/one-hole_recover_qwen3_8b/summary.md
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
  --output-dir Benchmark/results/raid0_recover_qwen3_8b \
  --concurrency 2 \
  --repeats 3
```

`--output-dir` defaults to `Benchmark/results/raid0_recover_qwen3_8b`, so the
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

```bash
./.venv/bin/python \
  LMCache/benchmarks/ssd_failure_recovery/run_two_stage_suite.py \
  --leval-dataset Benchmark/prepared/leval_qwen3_40k_profile6.jsonl \
  --loogle-dataset Benchmark/prepared/loogle_qwen3_40k_profile6.jsonl \
  --model /home/libw/MyProject/recover_fw/models/Qwen3-8B \
  --lmcache-config \
    LMCache/benchmarks/ssd_failure_recovery/configs/two_stage_nvme_odirect.yaml \
  --concurrency 2 \
  --repeats 3
```

The runner writes to a staging directory first. Once all 12 passes validate,
it replaces only the two-stage files and summaries in:

```text
Benchmark/results/one-hole_recover_qwen3_8b/
Benchmark/results/raid0_recover_qwen3_8b/
```

Raw normal and full-recompute files remain in place, but the regenerated
summaries contain only the new two-stage runs. `KV_HOLE_PROFILE=1` is set by
the runner and records scheduler, input preparation, CUDA forward, output
update, and round wall-time. TP collective timing is intentionally omitted.
