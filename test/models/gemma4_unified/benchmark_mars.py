"""Single-request end-to-end benchmark for a preloaded Mars Gemma engine."""

import argparse
import hashlib
import json
import os
import statistics
from pathlib import Path
from time import perf_counter
from unittest.mock import patch


def text_prompt(encode, length=2048):
    # Size against the exact tokenizer used by LLM.generate, including BOS.
    prefix = "Continue this sequence for a long time:\n"
    for unit in (" apple", " 7", " blue"):
        n = length - len(encode(prefix))
        for _ in range(5):
            if n <= 0:
                break
            text = prefix + unit * n
            diff = length - len(encode(text))
            if not diff:
                return text
            n += diff
    raise ValueError("Could not construct a prompt with the required token count")


def measure(engine, generate, clock=perf_counter):
    """Measure a synchronous, single-sequence request without chunking."""
    runner = engine.model_runner
    execute = runner.execute_model
    step = engine.step
    prefills = []
    arrivals = []

    def timed_execute(batch):
        if not batch.is_prefill:
            return execute(batch)
        start = clock()
        output = execute(batch)
        # ModelRunner has copied the sampled token to the host at this point.
        prefills.append(clock() - start)
        return output

    def timed_step():
        work = step()
        if work:
            arrivals.append(clock())
        return work

    with (
        patch.object(runner, "execute_model", timed_execute),
        patch.object(engine, "step", timed_step),
    ):
        start = clock()
        result = generate()[0]
        elapsed = clock() - start
    ids = list(result.outputs[0].token_ids)
    if len(prefills) != 1 or len(arrivals) != len(ids) or len(ids) < 2:
        raise RuntimeError("Expected one prefill followed by one step per decode token")
    decode = arrivals[-1] - arrivals[0]
    return {
        "input_tokens": len(result.prompt_token_ids),
        "output_tokens": len(ids),
        "output_ids": ids,
        "end_to_end_s": elapsed,
        "generated_tps": len(ids) / elapsed,
        "ttft_ms": (arrivals[0] - start) * 1000,
        "prefill_ms": prefills[0] * 1000,
        "prefill_tps": len(result.prompt_token_ids) / prefills[0],
        "decode_tps": (len(ids) - 1) / decode,
    }


def summarize(rows, repeats):
    measured = [row for row in rows if row["round"] > 0]
    if [row["round"] for row in rows] != list(range(repeats + 1)):
        raise ValueError("Missing warm-up or timed round")
    if any(
        row["input_tokens"] != rows[0]["input_tokens"]
        or row["output_ids"] != rows[0]["output_ids"]
        for row in rows
    ):
        raise ValueError("Inconsistent input length or greedy output between rounds")
    fields = (
        "generated_tps",
        "ttft_ms",
        "prefill_ms",
        "prefill_tps",
        "decode_tps",
        "end_to_end_s",
    )
    return {field: statistics.median(r[field] for r in measured) for field in fields}


def workloads(engine, fixtures):
    from compare_media import media_content, samples
    from PIL import Image

    prompt = text_prompt(engine.tokenize)
    yield (
        "text",
        "text-2048",
        {"prompts": prompt},
        hashlib.sha256(prompt.encode()).hexdigest(),
    )
    seen = set()
    for name, question, item in samples(fixtures):
        kind = "photo" if isinstance(item, Image.Image) else "speech"
        if kind in seen:
            continue
        seen.add(kind)
        messages = [
            {
                "role": "user",
                "content": [media_content(item), {"type": "text", "text": question}],
            }
        ]
        yield kind, name, {"messages": messages}, None
    if len(seen) != 2:
        raise ValueError("Benchmark needs both an image and an audio case")


def main(args):
    # Initialize the Mars torch runtime before the ATen-linked extension, as in
    # the correctness tests. Leave the host-only measurement helpers importable.
    import torch
    from infinilm import LLM, SamplingParams
    from media_fixtures import manifest_id

    if os.getenv("INFINILM_GEMMA_DEVICE_TRACE") == "1":
        raise ValueError("Disable device trace for timing")
    if not (2 <= args.tokens <= 2048 and args.repeats >= 1):
        raise ValueError("Invalid generation length or repeat count")
    params = SamplingParams(
        temperature=0, top_k=1, top_p=1.0, max_tokens=args.tokens, ignore_eos=True
    )
    llm = LLM(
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
    try:
        with args.output.open("w", encoding="utf-8") as out:
            for kind, name, call, digest in workloads(llm.engine, args.fixtures):
                rows = []
                for iteration in range(args.repeats + 1):
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    row = measure(
                        llm.engine,
                        lambda: llm.generate(
                            **call, sampling_params=params, use_tqdm=False
                        ),
                    )
                    if row["output_tokens"] != args.tokens or (
                        kind == "text" and row["input_tokens"] != 2048
                    ):
                        raise ValueError("Incorrect token count")
                    free, total = torch.cuda.mem_get_info()
                    row.update(
                        scenario=kind,
                        name=name,
                        round=iteration,
                        prompt_hash=digest,
                        manifest=manifest_id(args.fixtures),
                        mask=os.getenv("INFINILM_GEMMA_VISION_MASK", "checkpoint"),
                        torch_peak_alloc_mib=torch.cuda.max_memory_allocated() / 2**20,
                        device_used_after_mib=(total - free) / 2**20,
                    )
                    rows.append(row)
                    print(json.dumps(row), file=out, flush=True)
                    print(
                        "ROUND",
                        kind,
                        iteration,
                        row["input_tokens"],
                        row["output_tokens"],
                        row["generated_tps"],
                        flush=True,
                    )
                print(
                    "MEDIAN",
                    kind,
                    json.dumps(summarize(rows, args.repeats)),
                    flush=True,
                )
    finally:
        print("CLOSING_ENGINE", flush=True)
        llm.close()
        print("ENGINE_CLOSED", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--fixtures", type=Path, required=True)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--output", type=Path, default=Path("benchmark.jsonl"))
    main(p.parse_args())
