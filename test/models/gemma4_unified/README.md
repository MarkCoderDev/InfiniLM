# Gemma 4 Unified on Mars

The current implementation targets one Mars device, BF16, eager execution and one static KV row. The tests use a 4096-token cache. They exercise `google/gemma-4-12B-it` with the original safetensors checkpoint. Use a release Mars PyTorch build, the matching InfiniRT and InfiniOps SDK, and Transformers 5.20.2. Set `HPCC_PATH` and `GEMMA_MARS_TORCH` (the directory containing torch's `include` and `lib`) for the InfiniLM build.

## Reproduce the comparisons

Run the commands from a fresh output directory with the built InfiniLM package on the Python path. Keep `HPCC_PATH` set on Mars so the package initializes torch before loading the ATen-linked extension. Use a separate process for each full model. The example assumes `TESTS` points at this directory and `MODEL` at the local checkpoint.

```bash
python "$TESTS/compare_text.py" reference "$MODEL" --tokens 32 --reference reference32.jsonl
python "$TESTS/compare_text.py" compare "$MODEL" --tokens 32 --reference reference32.jsonl --output comparison32.jsonl
python "$TESTS/diagnose_text.py" reference "$MODEL" --reference reference32.jsonl --comparison comparison32.jsonl
python "$TESTS/diagnose_text.py" engine "$MODEL" --reference reference32.jsonl --comparison comparison32.jsonl
```

The comparison checks input IDs, then counts exact greedy output sequences up to EOS or the specified limit. A mismatch produces a nonzero exit after the full comparison has been saved. For a differing case, the two diagnostic commands independently replay generation through the first differing token and report the raw logits. The replay verifies that both models produced the same prefix as the archived run. The diagnostic copies the final score vector to host memory for comparison and is excluded from performance measurements.

```bash
python "$TESTS/compare_media.py" reference "$MODEL"
INFINILM_GEMMA_DEVICE_TRACE=1 python "$TESTS/compare_media.py" audio "$MODEL"
INFINILM_GEMMA_DEVICE_TRACE=1 INFINILM_GEMMA_VISION_MASK=checkpoint python "$TESTS/compare_media.py" compare "$MODEL"
python "$TESTS/compare_media.py" diagnose "$MODEL"
INFINILM_GEMMA_VISION_MASK=hf-static python "$TESTS/compare_media.py" compare "$MODEL"
```

By default these commands generate synthetic color blocks, a tone and silence. To use real inputs, pass `--fixtures /path/to/samples` to **each** command in a separate working directory. The directory should contain a JSON array in `cases.json` with a unique filename stem per sample. Each object needs `file`, `sha256` and `question`. Use PNG images and 16 kHz mono PCM16 WAV files. The fixture reader verifies file hashes. The comparator verifies the manifest hash, input order and token IDs. Only the question and media are given to the model.

The static-cache reference is kept fixed across both mask modes. Checkpoint mode uses bidirectional image blocks where configured. The optional `hf-static` mode uses causal attention to match the static generation path observed with Transformers 5.20.2 on Mars. The diagnostic also compares both mask choices using the same uncached forward. Keep those results separate from the static generation comparison.

## Measure a single request

```bash
INFINILM_GEMMA_DEVICE_TRACE=0 python "$TESTS/benchmark_mars.py" "$MODEL" --fixtures /path/to/samples
```

The benchmark takes an exact 2048-token text prompt, then the first image and first audio item in manifest order. It generates a fixed 128 tokens with EOS stopping disabled for timing only. Each workload gets a warm-up and three measured rounds. The output JSONL includes round zero. The printed medians exclude it. An end-to-end interval starts immediately before `LLM.generate` and includes tokenization or media processing through result construction. The media is already in memory. TTFT ends when the first engine step publishes the sampled token. Prefill measures the first synchronous model runner call. Decode throughput uses the remaining 127 tokens and the time between the first and last step. PyTorch allocator peak and device usage sampled after a request have different scopes. Neither measures the full process's high-water mark.

## Host tests

```bash
python -m pytest -q test/models/gemma4_unified test/scripts/test_base_config_device_detection.py
```
