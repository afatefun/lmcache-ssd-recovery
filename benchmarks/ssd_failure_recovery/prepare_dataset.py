#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prepare LEval/LooGLE-style long-context data for SSD failure benchmarks."""

from __future__ import annotations

import argparse
import ast
import json
import random
from pathlib import Path
from typing import Any, Iterable

PROMPT_FIELDS = ("prompt",)
CONTEXT_FIELDS = ("context", "document", "documents", "article", "passage", "input")
QUESTION_FIELDS = ("question", "query")
FALLBACK_PROMPT_FIELDS = ("input", "query", "question")


def _iter_records(path: Path) -> Iterable[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        with path.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    value = json.loads(line)
                    if isinstance(value, dict):
                        yield value
        return

    with path.open() as f:
        payload = json.load(f)
    if isinstance(payload, list):
        for value in payload:
            if isinstance(value, dict):
                yield value
    elif isinstance(payload, dict):
        for key in ("data", "examples", "instances", "records"):
            values = payload.get(key)
            if isinstance(values, list):
                for value in values:
                    if isinstance(value, dict):
                        yield value
                return
        yield payload


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(_stringify(v) for v in value if v is not None)
    if isinstance(value, dict):
        return "\n".join(
            _stringify(value[k]) for k in sorted(value) if value[k] is not None
        )
    return str(value)


def _extract_qa_questions(value: Any) -> list[str]:
    if value is None or value == "none":
        return []
    parsed = value
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            return [value] if value.strip() else []
    if not isinstance(parsed, list):
        return []

    questions: list[str] = []
    for item in parsed:
        if isinstance(item, dict):
            question = _stringify(item.get("Q") or item.get("question")).strip()
            if question:
                questions.append(question)
        else:
            question = _stringify(item).strip()
            if question:
                questions.append(question)
    return questions


def _format_questions(questions: list[str]) -> str:
    if not questions:
        return ""
    return "Questions:\n" + "\n".join(
        f"{idx}. {question}" for idx, question in enumerate(questions, start=1)
    )


def extract_prompt(record: dict[str, Any]) -> str:
    for field in PROMPT_FIELDS:
        value = _stringify(record.get(field)).strip()
        if value:
            return value

    context = ""
    for field in CONTEXT_FIELDS:
        context = _stringify(record.get(field)).strip()
        if context:
            break

    questions: list[str] = []
    instructions = record.get("instructions")
    if isinstance(instructions, list):
        questions.extend(_stringify(item).strip() for item in instructions if item)
    for field in QUESTION_FIELDS:
        question = _stringify(record.get(field)).strip()
        if question and question.lower() != "none":
            questions.append(question)
    questions.extend(_extract_qa_questions(record.get("qa_pairs")))

    task_prompt = _format_questions([q for q in questions if q])
    prompt = "\n\n".join(part for part in (context, task_prompt) if part)
    if prompt:
        return prompt

    for field in FALLBACK_PROMPT_FIELDS:
        value = _stringify(record.get(field)).strip()
        if value:
            return value

    raise ValueError(f"Could not infer prompt fields from keys: {sorted(record)}")


def estimate_tokens(text: str, tokenizer: Any | None = None) -> int:
    if tokenizer is not None:
        return len(tokenizer.encode(text, add_special_tokens=False))
    return max(1, len(text) // 4)


def load_tokenizer(model: str | None) -> Any | None:
    if model is None:
        return None
    try:
        from transformers import AutoTokenizer  # type: ignore
    except Exception:
        return None
    return AutoTokenizer.from_pretrained(model, trust_remote_code=True)


def bucket_name(tokens: int) -> str:
    if tokens < 8_000:
        return "lt8k"
    if tokens < 16_000:
        return "8k_16k"
    if tokens < 32_000:
        return "16k_32k"
    if tokens < 64_000:
        return "32k_64k"
    return "64k_plus"


def convert_dataset(
    input_paths: list[Path],
    output_path: Path,
    dataset_name: str,
    max_tokens: int,
    model: str | None = None,
    limit: int | None = None,
    seed: int = 0,
) -> list[dict[str, Any]]:
    tokenizer = load_tokenizer(model)
    rows: list[dict[str, Any]] = []
    for input_path in input_paths:
        task = input_path.stem
        for idx, record in enumerate(_iter_records(input_path)):
            prompt = extract_prompt(record)
            prompt_tokens = estimate_tokens(prompt, tokenizer)
            request_id = f"{dataset_name}-{task}-{idx}"
            rows.append(
                {
                    "request_id": request_id,
                    "prompt": prompt,
                    "max_tokens": max_tokens,
                    "dataset": dataset_name,
                    "task": str(record.get("task") or task),
                    "prompt_tokens": prompt_tokens,
                    "length_bucket": bucket_name(prompt_tokens),
                    "metadata": {
                        "source_path": str(input_path),
                        "source_index": idx,
                    },
                }
            )

    rng = random.Random(seed)
    rng.shuffle(rows)
    if limit is not None:
        rows = rows[:limit]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dataset", required=True, choices=("leval", "loogle"))
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rows = convert_dataset(
        args.input,
        args.output,
        args.dataset,
        args.max_tokens,
        model=args.model,
        limit=args.limit,
        seed=args.seed,
    )
    print(f"Wrote {len(rows)} requests to {args.output}")


if __name__ == "__main__":
    main()
