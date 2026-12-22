"""Reproduce first differing greedy tokens and report logits on identical prefixes."""

import argparse
import json
from pathlib import Path


def with_static_extents(reference):
    """Retain cache geometry even when replay skips earlier matching cases."""
    extent = 0
    for row in reference:
        extent = max(extent, len(row["ids"]) + row["limit"] - 1)
        yield dict(row, static_kv_extent=extent)


def differences(reference, comparison):
    if len(reference) != len(comparison) or not reference:
        raise ValueError("Incomplete comparison")
    for index, (ref, row) in enumerate(zip(reference, comparison)):
        if (
            ref["index"] != index
            or row["index"] != index
            or row["expected"] != ref["expected"]
        ):
            raise ValueError("Stale reference or case order")
        expected, actual = ref["expected"], row["actual"]
        if expected == actual:
            continue
        for i, (a, b) in enumerate(zip(expected, actual)):
            if a != b:
                yield ref, i, a, b
                break
        else:
            raise ValueError("Length-only mismatch, check stopping conditions")


def logit_row(case, logits, chosen, side):
    ref, i, a, b = case
    scores = logits.reshape(-1).float().cpu()
    if chosen != (a if side == "reference" else b):
        raise ValueError("Rerun did not reproduce the observed token")
    values, indices = scores.topk(5)
    return dict(
        index=ref["index"],
        position=i + 1,
        side=side,
        chosen=chosen,
        reference_id=a,
        engine_id=b,
        reference_score=scores[a].item(),
        engine_score=scores[b].item(),
        top5=list(zip(indices.tolist(), values.tolist())),
        top_gap=(values[0] - values[1]).item(),
        ties=int((scores == values[0]).sum().item()),
    )


def reference(path, cases):
    import torch
    from transformers import Gemma4UnifiedForConditionalGeneration

    model = (
        Gemma4UnifiedForConditionalGeneration.from_pretrained(
            path,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="eager",
        )
        .eval()
        .to("cuda:0")
    )
    with torch.inference_mode():
        for case in cases:
            ref, i, _, _ = case
            ids = torch.tensor([ref["ids"]], device="cuda:0")
            result = model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=ref["limit"],
                max_cache_len=ref["static_kv_extent"],
                do_sample=False,
                num_beams=1,
                cache_implementation="static",
                disable_compile=True,
                return_dict_in_generate=True,
                output_logits=True,
            )
            actual = result.sequences[0, ids.size(1) :].tolist()
            if actual != ref["expected"]:
                raise ValueError("Reference generation changed")
            yield logit_row(case, result.logits[i], actual[i], "reference")


def engine(path, cases):
    import ctypes

    import torch
    from infinilm import _core
    from mars_engine import create_engine

    llm = create_engine(path, max(c[0]["limit"] for c in cases))
    native = llm.engine.model_runner.model_engine
    try:
        for case in cases:
            ref, i, _, _ = case
            tokens = ref["ids"]
            past = 0
            for step in range(i + 1):
                total = past + len(tokens)
                result = native.forward_raw(
                    input_ids=_core.from_list([tokens], dtype=_core.int64),
                    position_ids=_core.from_list(
                        [list(range(past, total))], dtype=_core.int64
                    ),
                    past_kv_lengths=_core.from_list([past], dtype=_core.int32),
                    total_kv_lengths=_core.from_list([total], dtype=_core.int32),
                    input_offsets=_core.from_list([0, len(tokens)], dtype=_core.int32),
                    cu_seqlens=_core.from_list([0, total], dtype=_core.int32),
                    static_kv_extent=ref["static_kv_extent"],
                    sample_all_positions=False,
                    temperature=0.0,
                    top_k=1,
                    top_p=1.0,
                )
                chosen = int(result["output_ids"].to_numpy().item())
                if step < i and chosen != ref["expected"][step]:
                    raise ValueError("Earlier divergence during engine replay")
                tokens, past = [chosen], total
            # Read only the final BF16 score vector, after the native forward.
            # NumPy has no built-in bfloat16 dtype.
            host = result["logits"].to("cpu").contiguous()
            if host.dtype != _core.bfloat16 or tuple(host.shape[:-1]) != (1, 1):
                raise ValueError("Expected one BF16 logits row")
            data = bytearray(ctypes.string_at(host.data_ptr(), 2 * host.numel()))
            scores = torch.frombuffer(data, dtype=torch.bfloat16)
            yield logit_row(case, scores, chosen, "engine")
    finally:
        llm.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("side", choices=("reference", "engine"))
    parser.add_argument("model", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    args = parser.parse_args()
    inputs = [
        list(map(json.loads, path.read_text(encoding="utf-8").splitlines()))
        for path in (args.reference, args.comparison)
    ]
    cases = list(differences(list(with_static_extents(inputs[0])), inputs[1]))
    runner = reference if args.side == "reference" else engine
    with open(f"logits-{args.side}.jsonl", "w", encoding="utf-8") as out:
        for row in runner(args.model, cases) if cases else ():
            print(json.dumps(row), file=out, flush=True)
            print("FIRST_DIFFERENCE", json.dumps(row), flush=True)
    print("DIAGNOSED", len(cases), flush=True)
