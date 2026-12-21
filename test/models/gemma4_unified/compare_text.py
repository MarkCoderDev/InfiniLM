"""Run the same greedy workload in separate reference and InfiniLM processes."""

import argparse
import json
from pathlib import Path

import torch

PROMPTS = (
    "What is 17 + 25? Reply with just the number.",
    "用一句中文解释什么是哈希表。",
    "Name three primary colors of light. Return only the color names.",
    "Translate to English: 春天到了，花开了。",
    "Continue the sequence: 2, 4, 8, 16,",
    "Write a Python function that squares a number.",
    "What is the capital city of Japan?",
    "为什么天空是蓝色的？",
    "Give a synonym for 'quick'.",
    "用三个词描述秋天。",
    "Explain gravity in one sentence.",
    "Sort in ascending order: 9, 2, 5, 1.",
    "What does CPU stand for?",
    "Write the first line of a story about a lighthouse.",
    "将 100 摄氏度换算成华氏度。",
    "Complete the proverb: A stitch in time",
    "Name the largest ocean on Earth.",
    "Convert 255 to hexadecimal.",
    "Translate 'good morning' into French.",
    "用一句话描述二分查找的前提条件。",
    "Read this passage and summarize it. " + "A hash table maps keys to values. " * 130,
)


def reference(args):
    from transformers import AutoProcessor, Gemma4UnifiedForConditionalGeneration

    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = (
        Gemma4UnifiedForConditionalGeneration.from_pretrained(
            args.model,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="eager",
        )
        .eval()
        .to("cuda:0")
    )
    tokenizer = processor.tokenizer
    with args.reference.open("w", encoding="utf-8") as out, torch.inference_mode():
        for idx, prompt in enumerate(PROMPTS):
            chat = [{"role": "user", "content": prompt}]
            rendered = processor.apply_chat_template(
                chat, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            ids = processor.apply_chat_template(
                chat,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_tensors="pt",
                return_dict=True,
            )["input_ids"].to("cuda:0")
            # LLM.generate uses tokenizer.encode, which can add a BOS.
            for text in (rendered, rendered.removeprefix(tokenizer.bos_token)):
                if tokenizer.encode(text) == ids[0].tolist():
                    break
            else:
                raise ValueError(
                    "Chat template cannot be reproduced with tokenizer.encode"
                )
            seq = model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=args.tokens,
                do_sample=False,
                num_beams=1,
                cache_implementation="static",
                disable_compile=True,
            )
            expected = seq[0, ids.size(1) :].tolist()
            row = dict(
                index=idx,
                prompt=prompt,
                text=text,
                ids=ids[0].tolist(),
                expected=expected,
                limit=args.tokens,
            )
            print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
            print("REFERENCE", idx, ids.size(1), expected, flush=True)


def check_loaded_weights(engine, model_dir):
    from check_checkpoint import verify_header
    from infinilm import _core
    from safetensors import safe_open

    model = engine.engine.model_runner.model_engine
    ranks = model.state_dict()
    if len(ranks) != 1 or model.model_type != "gemma4_unified":
        raise RuntimeError("Unexpected model type or rank count")
    shapes = {}
    for name, parameter in ranks[0].items():
        tensor = _core.Tensor(parameter)
        if str(tensor.device) != "mars:0" or tensor.dtype != _core.bfloat16:
            raise ValueError(f"Expected BF16 weight on mars:0 for {name}")
        shapes[name] = list(tensor.shape)
    with safe_open(
        model_dir / "model.safetensors", framework="pt", device="cpu"
    ) as weights:
        verify_header(weights, shapes)
    print("GEMMA_BOUND_WEIGHTS", len(shapes), "mars:0 BF16", flush=True)


def compare(args):
    from infinilm import LLM

    cases = [
        json.loads(line)
        for line in args.reference.read_text(encoding="utf-8").splitlines()
    ]
    if [case["prompt"] for case in cases] != list(PROMPTS):
        raise ValueError("Reference is incomplete or stale")
    if any(case["limit"] != args.tokens for case in cases):
        raise ValueError("Token limit must match the reference")
    engine = LLM(
        model_path=str(args.model),
        device="mars",
        dtype="bfloat16",
        cache_type="static",
        max_cache_len=4096,
        max_batch_size=1,
        max_tokens=args.tokens,
        temperature=0,
        top_k=1,
        top_p=1.0,
        enable_graph=False,
        enable_prefix_caching=False,
    )
    print("GEMMA_ENGINE_READY", flush=True)
    matched = 0
    first = 0
    try:
        check_loaded_weights(engine, args.model)
        with args.output.open("w", encoding="utf-8") as out:
            for case in cases[: args.limit]:
                result = engine.generate(prompts=case["text"], use_tqdm=False)[0]
                if list(result.prompt_token_ids) != case["ids"]:
                    raise ValueError(f"Prompt token mismatch at {case['index']}")
                actual = list(result.outputs[0].token_ids)
                expected = case["expected"]
                passed = bool(actual) and actual == expected
                first += int(bool(actual) and actual[:1] == expected[:1])
                matched += int(passed)
                row = dict(
                    index=case["index"],
                    input_length=len(case["ids"]),
                    actual=actual,
                    expected=expected,
                    matched=passed,
                    output=result.outputs[0].text,
                )
                record = json.dumps(row, ensure_ascii=False)
                print(record, file=out, flush=True)
                print("GEMMA_RESULT", record, flush=True)
    finally:
        engine.close()
    total = len(cases[: args.limit])
    print(
        "GEMMA_TEXT_SUMMARY",
        dict(total=total, first=first, matched=matched),
        flush=True,
    )
    if matched != total or total == 0:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("reference", "compare"))
    parser.add_argument("model", type=Path)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--reference", type=Path, default=Path("reference.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("comparison.jsonl"))
    options = parser.parse_args()
    (reference if options.mode == "reference" else compare)(options)
