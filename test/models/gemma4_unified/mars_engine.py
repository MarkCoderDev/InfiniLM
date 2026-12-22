"""Single-card launch settings shared by Gemma 4 Unified Mars tests."""

import argparse
from pathlib import Path


def engine_options(model, max_tokens):
    if max_tokens < 1 or max_tokens > 4096:
        raise ValueError("Expected a generation limit between 1 and 4096")
    return dict(
        model_path=str(model),
        device="mars",
        dtype="bfloat16",
        cache_type="static",
        max_cache_len=4096,
        max_batch_size=1,
        static_cache_capacity=1,
        max_tokens=max_tokens,
        temperature=0,
        top_k=1,
        top_p=1.0,
        enable_graph=False,
        enable_prefix_caching=False,
    )


def create_engine(model, max_tokens):
    import torch  # noqa: F401
    from infinilm import LLM

    return LLM(**engine_options(model, max_tokens))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "--prompt", default="What is 17 + 25? Reply with just the number."
    )
    parser.add_argument("--tokens", type=int, default=32)
    args = parser.parse_args()
    llm = create_engine(args.model, args.tokens)
    try:
        result = llm.chat([{"role": "user", "content": args.prompt}], use_tqdm=False)[0]
        print(result.outputs[0].text, flush=True)
        print("GEMMA_OUTPUT_IDS", list(result.outputs[0].token_ids), flush=True)
    finally:
        llm.close()
