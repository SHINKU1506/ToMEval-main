#!/usr/bin/env python3
"""Export multi-benchmark standardized ToM datasets into ROLL GRPO JSONL using official prompts.

Reuses ToMEval-main's official `tasks.<dataset>.prompt` builders, `prepare_samples`,
`build_option_bundle`, and `system_prompt_for` so GRPO training prompts match offline
evaluation with zero template drift. Encodes `ground_truth` for `TomExactRewardWorker`
(`single:X`, `multi:A,C`, `grouped:A|C`) and enforces a token-budget guard.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.data import normalize_sample
from src.evaluation.lang import get_sample_lang
from src.evaluation.prompt_loaders import (
    load_task_prepare_samples,
    load_task_prompt_builder,
    load_task_system_prompt_builder,
)
from src.evaluation.prompts import build_option_bundle, build_prompt, prompt_type
from src.evaluation.protocols import shuffle_for, system_prompt_for


_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
_NON_CJK_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\s\u4e00-\u9fff\u3000-\u303f\uff00-\uffefA-Za-z0-9_]")


def _read_rows(path: Path) -> List[Dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(str(path)).to_pylist()
    rows: List[Dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def estimate_prompt_tokens(
    messages: List[Dict[str, str]],
    tokenizer: Optional[Any] = None,
) -> int:
    """Count exact chat-template tokens when tokenizer is provided, else a conservative heuristic."""
    if tokenizer is not None:
        if hasattr(tokenizer, "apply_chat_template"):
            tokens = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
            )
            return len(tokens)
        joined = "\n".join(str(m.get("content") or "") for m in messages)
        return len(tokenizer.encode(joined))

    text = "\n".join(str(m.get("content") or "") for m in messages)
    cjk_count = len(_CJK_CHAR_RE.findall(text))
    non_cjk_text = _CJK_CHAR_RE.sub(" ", text)
    non_cjk_parts = _NON_CJK_TOKEN_RE.findall(non_cjk_text)
    return int(math.ceil(cjk_count * 1.15 + len(non_cjk_parts) * 1.4 + 32))


def _load_tokenizer(tokenizer_path: Optional[str]) -> Optional[Any]:
    if not tokenizer_path:
        return None
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)


def build_roll_records(
    dataset_name: str,
    raw_rows: Sequence[Dict[str, Any]],
    *,
    protocol: str = "cot",
    source_model: str = "",
    allow_hitom: bool = False,
) -> Tuple[List[Dict[str, Any]], int]:
    """Convert standardized dataset rows into ROLL GRPO records using official task templates.

    Returns (records, skipped_open_or_disallowed_count).
    """
    if dataset_name == "HiToM" and not allow_hitom:
        return [], len(raw_rows)

    normalized_samples = []
    skipped = 0
    for index, row in enumerate(raw_rows):
        sample = normalize_sample(row, index)
        meta = sample.get("meta") or {}
        if dataset_name == "SoMBench" and str(meta.get("qtype") or "").strip() == "Q4":
            skipped += 1
            continue
        normalized_samples.append(sample)

    prepare = load_task_prepare_samples(dataset_name)
    if prepare is not None and normalized_samples:
        normalized_samples = prepare(normalized_samples)

    custom_builder = load_task_prompt_builder(dataset_name)
    builder: Callable = custom_builder or build_prompt
    custom_system = load_task_system_prompt_builder(dataset_name)
    use_shuffle = shuffle_for(protocol)

    records: List[Dict[str, Any]] = []
    for sample in normalized_samples:
        meta = sample.get("meta") or {}
        override = meta.get("prompt_type_override")
        if override:
            option_map = None
            correct_letters: List[str] = []
            shuffle_seed = 0
            current_prompt_type = str(override)
        else:
            option_map, correct_letters, _wrong_letters, shuffle_seed = build_option_bundle(
                dataset_name,
                sample["sample_id"],
                sample["answer"],
                repeat=0,
                shuffle=use_shuffle,
            )
            current_prompt_type = prompt_type(sample["answer"])

        if current_prompt_type == "open":
            skipped += 1
            continue

        lang = get_sample_lang(meta)
        prompt = builder(sample, option_map, include_instruction=False)
        if custom_system is not None:
            system_prompt = custom_system(sample, protocol, lang, current_prompt_type)
        else:
            system_prompt = system_prompt_for(protocol, lang, current_prompt_type)

        if current_prompt_type == "mcq_grouped":
            sub_questions = meta.get("sub_questions") or []
            if not sub_questions:
                skipped += 1
                continue
            sub_letters = [
                str((sub.get("correct_letters") or [""])[0]).upper()
                for sub in sub_questions
            ]
            if any(not letter for letter in sub_letters):
                skipped += 1
                continue
            answer_label = "|".join(sub_letters)
            answer_mode = "grouped"
            ground_truth = f"grouped:{answer_label}"
            standard_answer = "\n".join(f"\\boxed{{{letter}}}" for letter in sub_letters)
            options_payload: Dict[str, Any] = {
                f"Q{idx}": sub.get("options") or {}
                for idx, sub in enumerate(sub_questions, start=1)
            }
            reference_answer = [
                (sub.get("options") or {}).get(letter, letter)
                for sub, letter in zip(sub_questions, sub_letters)
            ]
        elif current_prompt_type == "mcq_multi":
            if not correct_letters or not option_map:
                skipped += 1
                continue
            sorted_letters = sorted(str(letter).upper() for letter in correct_letters)
            answer_label = ",".join(sorted_letters)
            answer_mode = "multi"
            ground_truth = f"multi:{answer_label}"
            standard_answer = f"\\boxed{{{answer_label}}}"
            options_payload = option_map
            reference_answer = [option_map[letter] for letter in sorted_letters]
        else:
            if not correct_letters or not option_map:
                skipped += 1
                continue
            letter = str(correct_letters[0]).upper()
            answer_label = letter
            answer_mode = "single"
            ground_truth = f"single:{letter}"
            standard_answer = f"\\boxed{{{letter}}}"
            options_payload = option_map
            reference_answer = [option_map[letter]]

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]

        record: Dict[str, Any] = {
            "system": system_prompt,
            "prompt": prompt,
            "response": "",
            "benchmark": dataset_name,
            "candidate_id": f"{dataset_name}-{sample['sample_id']}",
            "sample_id": sample["sample_id"],
            "lang": lang,
            "difficulty": str(meta.get("difficulty") or ""),
            "report_dimension": str(meta.get("report_dimension") or meta.get("dim") or ""),
            "primary_cognitive_operation": str(meta.get("primary_cognitive_operation") or ""),
            "prompt_type": current_prompt_type,
            "answer_label": answer_label,
            "answer_mode": answer_mode,
            "standard_answer": standard_answer,
            "ground_truth": ground_truth,
            "reference_answer": reference_answer,
            "options": options_payload,
            "shuffle_seed": shuffle_seed,
            "source_model": source_model,
            "synthetic": True,
            "tag": "tom_exact",
            "domain": "tom_exact",
            "messages": messages,
        }
        if dataset_name == "SoMBench":
            record["qtype"] = str(meta.get("qtype") or "")
            if record["qtype"] == "Q3":
                verdicts = (sample.get("answer") or {}).get("correct_answers") or []
                if verdicts:
                    record["_sombench_q3_verdict"] = str(verdicts[0]).strip()
        records.append(record)

    return records, skipped


def export_grpo_roll(
    inputs: Sequence[Tuple[str, Path]],
    output_path: Path,
    *,
    rejected_overlength_path: Optional[Path] = None,
    manifest_path: Optional[Path] = None,
    protocol: str = "cot",
    max_prompt_tokens: int = 1024,
    tokenizer_path: Optional[str] = None,
    allow_hitom: bool = False,
    source_model: str = "",
) -> Dict[str, Any]:
    """Export one or more dataset inputs to a unified ROLL GRPO JSONL + manifest."""
    tokenizer = _load_tokenizer(tokenizer_path)
    exported: List[Dict[str, Any]] = []
    overlength: List[Dict[str, Any]] = []
    skipped_total = 0

    for dataset_name, input_path in inputs:
        raw_rows = _read_rows(input_path)
        records, skipped = build_roll_records(
            dataset_name=dataset_name,
            raw_rows=raw_rows,
            protocol=protocol,
            source_model=source_model,
            allow_hitom=allow_hitom,
        )
        skipped_total += skipped
        for rec in records:
            tok_count = estimate_prompt_tokens(rec["messages"], tokenizer=tokenizer)
            verdict = rec.pop("_sombench_q3_verdict", "")
            if max_prompt_tokens > 0 and tok_count > max_prompt_tokens:
                rejected = dict(rec)
                rejected["estimated_prompt_tokens"] = tok_count
                overlength.append(rejected)
            else:
                if verdict:
                    rec["sombench_q3_verdict"] = verdict
                exported.append(rec)

    _write_jsonl(output_path, exported)
    if rejected_overlength_path is not None:
        _write_jsonl(rejected_overlength_path, overlength)

    by_benchmark = Counter(r["benchmark"] for r in exported)
    by_prompt_type = Counter(r["prompt_type"] for r in exported)
    by_lang = Counter(r["lang"] for r in exported)
    answer_dist = Counter(r["answer_label"] for r in exported)
    q3_verdicts = Counter(r["sombench_q3_verdict"] for r in exported if r.get("sombench_q3_verdict"))

    manifest: Dict[str, Any] = {
        "protocol": protocol,
        "max_prompt_tokens": max_prompt_tokens,
        "allow_hitom": allow_hitom,
        "total_exported": len(exported),
        "overlength_rejected": len(overlength),
        "skipped_open_or_disallowed": skipped_total,
        "by_benchmark": dict(sorted(by_benchmark.items())),
        "by_prompt_type": dict(sorted(by_prompt_type.items())),
        "by_lang": dict(sorted(by_lang.items())),
        "answer_label_distribution": dict(sorted(answer_dist.items())),
        "sombench_q3_verdict_distribution": dict(sorted(q3_verdicts.items())),
        "output_path": str(output_path),
        "output_sha256": _sha256(output_path),
    }
    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return manifest


def _parse_input_spec(spec: str) -> Tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"Invalid --input '{spec}': expected DATASET=PATH")
    dataset_name, raw_path = spec.split("=", 1)
    dataset_name = dataset_name.strip()
    path = Path(raw_path.strip())
    if not dataset_name:
        raise ValueError(f"Empty dataset name in --input '{spec}'")
    return dataset_name, path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        help="Input specification DATASET=PATH (.jsonl or .parquet); repeatable",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output ROLL GRPO JSONL path")
    parser.add_argument(
        "--rejected-overlength",
        type=Path,
        default=None,
        help="Optional JSONL path to store prompts exceeding --max-prompt-tokens",
    )
    parser.add_argument("--manifest", type=Path, default=None, help="Optional manifest.json output path")
    parser.add_argument("--protocol", default="cot", help="ToMEval protocol (default: cot)")
    parser.add_argument(
        "--max-prompt-tokens",
        type=int,
        default=1024,
        help="Maximum prompt token budget; 0 disables filtering (default: 1024)",
    )
    parser.add_argument("--tokenizer", default=None, help="Optional HuggingFace tokenizer path for exact counting")
    parser.add_argument("--allow-hitom", action="store_true", help="Include HiToM records (skipped by default)")
    parser.add_argument("--source-model", default="", help="Optional source model name tag")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    inputs = [_parse_input_spec(spec) for spec in args.input]
    manifest = export_grpo_roll(
        inputs=inputs,
        output_path=args.output,
        rejected_overlength_path=args.rejected_overlength,
        manifest_path=args.manifest,
        protocol=args.protocol,
        max_prompt_tokens=args.max_prompt_tokens,
        tokenizer_path=args.tokenizer,
        allow_hitom=args.allow_hitom,
        source_model=args.source_model,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
