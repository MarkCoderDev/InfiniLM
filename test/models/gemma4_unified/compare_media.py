"""Compare Gemma 4 Unified on built-in fixtures or a fixed local manifest."""

import argparse
import base64
import io
import json
import os
from pathlib import Path

import numpy as np
import torch
from media_fixtures import manifest_id, read_cases
from PIL import Image

LIMIT = 8


def samples(fixtures=None):
    if fixtures is not None:
        yield from read_cases(fixtures)
        return
    question = "What is the main color? Answer in one word."
    for name, size, color in (
        ("red", (192, 192), (244, 12, 19)),
        ("blue", (192, 192), (8, 28, 245)),
        ("wide", (320, 160), (30, 210, 54)),
        ("tall", (160, 320), (241, 233, 19)),
    ):
        yield name, question, Image.new("RGB", size, color)
    wave = np.arange(16000, dtype=np.float32) / 16000
    yield "tone", "Describe the sound briefly.", 0.35 * np.sin(2 * np.pi * 440 * wave)
    yield "silence", "Describe the sound briefly.", np.zeros(9600, dtype=np.float32)


def prepare(processor, question, media):
    vision = isinstance(media, Image.Image)
    kind = "image" if vision else "audio"
    content = [{"type": kind}, {"type": "text", "text": question}]
    text = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    data = {"images": [media]} if vision else {"audio": [media], "sampling_rate": 16000}
    return processor(text=text, add_special_tokens=False, return_tensors="pt", **data)


def reference(path, fixtures=None):
    from transformers import AutoProcessor, Gemma4UnifiedForConditionalGeneration

    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    cases = []
    digest = manifest_id(fixtures)
    for name, question, media in samples(fixtures):
        inputs = prepare(processor, question, media)
        print("INPUT", name, {k: list(v.shape) for k, v in inputs.items()}, flush=True)
        cases.append((name, inputs))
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
    with (
        open("media-reference.jsonl", "w", encoding="utf-8") as out,
        torch.inference_mode(),
    ):
        for name, inputs in cases:
            ids = inputs["input_ids"][0].tolist()
            generated = model.generate(
                **inputs.to("cuda:0"),
                do_sample=False,
                num_beams=1,
                max_new_tokens=LIMIT,
                cache_implementation="static",
                disable_compile=True,
            )
            expected = generated[0, len(ids) :].tolist()
            answer = processor.tokenizer.decode(expected, skip_special_tokens=True)
            print("MEDIA_REFERENCE", name, len(ids), expected, answer, flush=True)
            print(
                json.dumps(
                    dict(
                        name=name,
                        ids=ids,
                        expected=expected,
                        manifest=digest,
                        answer=answer,
                    )
                ),
                file=out,
                flush=True,
            )


def media_content(media):
    if isinstance(media, Image.Image):
        buf = io.BytesIO()
        media.save(buf, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(
            "ascii"
        )
        return {"type": "image_url", "image_url": {"url": url}}
    # Float samples go in without lossy re-encoding. For silence we can
    # additionally exercise the PCM16 WAV loader without changing the input.
    if not np.any(media):
        import wave

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav:
            wav.setparams((1, 2, 16000, len(media), "NONE", "not compressed"))
            wav.writeframes(np.zeros(len(media), dtype="<i2").tobytes())
        media = "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode(
            "ascii"
        )
    return {"type": "audio_url", "audio_url": {"url": media}}


def check_static_kv(engine):
    from infinilm import _core

    native_model = engine.engine.model_runner.model_engine
    layers = native_model.hf_config["text_config"]["layer_types"]
    caches = native_model.get_kv_cache()
    if len(caches) != 1 or len(caches[0]) != len(layers):
        raise ValueError("Expected one static KV tensor per decoder layer")
    for index, (layer, kv) in enumerate(zip(layers, caches[0])):
        heads, dim = (8, 256) if layer == "sliding_attention" else (1, 512)
        if (
            list(kv.shape) != [2, 1, heads, 4096, dim]
            or str(kv.device) != "mars:0"
            or kv.dtype != _core.bfloat16
        ):
            raise ValueError(
                f"Wrong static cache at layer {index}: {kv.shape} {kv.dtype} {kv.device}"
            )
    print("GEMMA_STATIC_KV", len(layers), "mars:0 BF16", flush=True)


def load_reference(fixtures):
    records = list(
        map(json.loads, Path("media-reference.jsonl").read_text().splitlines())
    )
    digest = manifest_id(fixtures)
    cases = {r["name"]: r for r in records}
    if (
        not cases
        or len(cases) != len(records)
        or any(r.get("manifest") != digest for r in records)
    ):
        raise ValueError("Duplicate, missing or stale media reference")
    if list(cases) != [name for name, _, _ in samples(fixtures)]:
        raise ValueError("Fixture order differs from the reference")
    return cases


def compare(path, audio=False, fixtures=None):
    from infinilm import LLM

    cases = load_reference(fixtures)
    engine = LLM(
        model_path=str(path),
        device="mars",
        dtype="bfloat16",
        cache_type="static",
        max_cache_len=4096,
        max_batch_size=1,
        max_tokens=LIMIT,
        temperature=0,
        top_k=1,
        top_p=1.0,
        enable_graph=False,
        enable_prefix_caching=False,
    )
    passed = total = 0
    try:
        check_static_kv(engine)
        if audio:
            filename = "audio-comparison.jsonl"
        else:
            mode = os.environ.get("INFINILM_GEMMA_VISION_MASK", "checkpoint")
            print("GEMMA_VISION_MASK", mode, flush=True)
            filename = (
                "hf-static-comparison.jsonl"
                if mode == "hf-static"
                else "media-comparison.jsonl"
            )
        with open(filename, "w", encoding="utf-8") as out:
            for name, question, media in samples(fixtures):
                if isinstance(media, Image.Image) == audio:
                    continue
                content = [
                    media_content(media),
                    {"type": "text", "text": question},
                ]
                result = engine.chat(
                    [{"role": "user", "content": content}], use_tqdm=False
                )[0]
                ids = list(result.prompt_token_ids)
                if ids != cases[name]["ids"]:
                    raise ValueError(f"Media input ID mismatch for {name}")
                actual = list(result.outputs[0].token_ids)
                expected = cases[name]["expected"]
                matched = bool(actual) and actual == expected
                total += 1
                passed += int(matched)
                row = dict(
                    name=name,
                    length=len(ids),
                    actual=actual,
                    expected=expected,
                    matched=matched,
                    output=result.outputs[0].text,
                )
                if not audio:
                    row["vision_mask"] = mode
                print("MEDIA_RESULT", row, flush=True)
                print(json.dumps(row), file=out, flush=True)
    finally:
        engine.close()
    print(
        "MEDIA_AUDIO_SUMMARY" if audio else "MEDIA_IMAGE_SUMMARY",
        passed,
        total,
        flush=True,
    )
    if passed != total or not total:
        raise SystemExit(1)


def diagnose_masks(path, fixtures=None):
    """Keep ordinary generate as the acceptance comparison. Report mask variants separately."""
    from transformers import AutoProcessor, Gemma4UnifiedForConditionalGeneration
    from transformers.models.gemma4_unified.modeling_gemma4_unified import (
        create_masks_for_vision_model,
        get_block_sequence_ids_for_mask,
    )

    actual = {
        row["name"]: row
        for row in map(
            json.loads, Path("media-comparison.jsonl").read_text().splitlines()
        )
    }
    reference_rows = load_reference(fixtures)
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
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
    probes = {}

    def inspect_mask(module, args, kwargs):
        mask = kwargs["attention_mask"]
        if mask.shape[2] > 8:
            probes[module.layer_idx] = int((mask[0, 0, 8, :] >= 0).sum().item())

    def uncached(inputs, share_block):
        # For the same prefill IDs only the block assignment changes.
        # Each branch subsequently follows its own greedy prefix.
        ids = inputs["input_ids"]
        token_types = inputs["mm_token_type_ids"]
        generated = []
        probes.clear()
        for step in range(LIMIT):
            position = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
            masks = create_masks_for_vision_model(
                config=model.config.text_config,
                inputs_embeds=model.get_input_embeddings()(ids),
                attention_mask=torch.ones_like(ids),
                past_key_values=None,
                position_ids=position,
                block_sequence_ids=get_block_sequence_ids_for_mask(
                    token_types if share_block else torch.zeros_like(token_types),
                    device=ids.device,
                ),
            )
            result = model(
                input_ids=ids,
                attention_mask=masks,
                pixel_values=inputs["pixel_values"],
                image_position_ids=inputs["image_position_ids"],
                mm_token_type_ids=token_types,
                use_cache=False,
                logits_to_keep=1,
            )
            if step == 0:
                first_mask = probes.copy()
            token = result.logits[:, -1, :].argmax(-1, keepdim=True)
            generated.append(token.item())
            if generated[-1] in model.generation_config.eos_token_id:
                break
            ids = torch.cat((ids, token), dim=1)
            token_types = torch.cat((token_types, torch.zeros_like(token)), dim=1)
        return generated, first_mask

    layers = model.model.language_model.layers
    hooks = [
        layers[i].self_attn.register_forward_pre_hook(inspect_mask, with_kwargs=True)
        for i in (0, 5)
    ]
    passed = total = causal_matches = 0
    with torch.inference_mode():
        for name, question, media in samples(fixtures):
            if not isinstance(media, Image.Image):
                continue
            inputs = prepare(processor, question, media).to("cuda:0")
            ids = inputs["input_ids"]
            if ids[0].tolist() != reference_rows[name]["ids"]:
                raise ValueError("Inconsistent processor input IDs")
            probes.clear()
            generated = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=LIMIT,
                cache_implementation="static",
                disable_compile=True,
            )
            ordinary = generated[0, ids.size(1) :].tolist()
            if ordinary != reference_rows[name]["expected"]:
                raise ValueError("Static reference changed")
            ordinary_mask = probes.copy()
            causal, causal_mask = uncached(inputs, False)
            explicit, explicit_mask = uncached(inputs, True)
            causal_matches += int(causal == ordinary)
            total += 1
            passed += int(actual[name]["actual"] == explicit)
            print(
                "MASK_PROBE",
                json.dumps(
                    dict(
                        name=name,
                        static_visible=ordinary_mask,
                        causal_visible=causal_mask,
                        explicit_visible=explicit_mask,
                        static_ids=ordinary,
                        causal_ids=causal,
                        explicit_ids=explicit,
                        engine_ids=actual[name]["actual"],
                    )
                ),
                flush=True,
            )
    for hook in hooks:
        hook.remove()
    print("CAUSAL_MATCHES_STATIC", causal_matches, total, flush=True)
    print("EXPLICIT_MASK_DIAGNOSTIC", passed, total, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["reference", "compare", "diagnose", "audio"])
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "--fixtures", type=Path, help="Directory with cases.json, PNGs and WAVs"
    )
    args = parser.parse_args()
    if args.mode in ("compare", "audio"):
        compare(args.model, audio=args.mode == "audio", fixtures=args.fixtures)
    else:
        (reference if args.mode == "reference" else diagnose_masks)(
            args.model, args.fixtures
        )
