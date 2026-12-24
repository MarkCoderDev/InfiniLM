# Gemma 4 Unified on Mars

The current implementation targets one Mars device, BF16, eager execution and one static KV row. The tests use a 4096-token cache. They exercise `google/gemma-4-12B-it` with the original safetensors checkpoint. Use a release Mars PyTorch build, the matching InfiniRT and InfiniOps SDK, and Transformers 5.20.2. Set `HPCC_PATH` and `GEMMA_MARS_TORCH` (the directory containing torch's `include` and `lib`) for the InfiniLM build.

## Start a single request

Use the built extension and SDK on the Python and shared library search paths. The common InfiniLM defaults use paged KV. The helper below selects the static backend, BF16, one request, greedy decoding, no graph capture and no prefix reuse. It leaves global defaults unchanged.

```bash
export TESTS="$PWD/test/models/gemma4_unified"
export MODEL=/path/to/gemma-4-12B-it
python "$TESTS/mars_engine.py" "$MODEL" --prompt "What is 17 + 25? Reply with just the number."
```

## Check local audio files without a GPU

For `audio_url.url` file paths, install the optional `audio` dependencies.
Point `GEMMA_EVAL_PACKAGE` at the unpacked reference package for the test.
Set `INFINILM_AUDIO_ROOT` in the **server** environment before launching it.
The client and server must see the files at the same absolute paths.

```bash
python -m pip install 'soundfile>=0.13.1' 'scipy>=1.9'
export GEMMA_EVAL_PACKAGE=/path/to/gemma4_eval_package
export INFINILM_AUDIO_ROOT="$GEMMA_EVAL_PACKAGE/assets/audio"
python -m pytest -q test/models/gemma4_unified/test_audio_input.py
```

Local audio file access is disabled by default. Use a trusted, read-only
directory containing only the intended clips. WAV and MP3 inputs must be
mono or stereo. SoundFile decodes them to float32, stereo channels are
averaged, and SciPy resamples to 16 kHz when needed. Use a libsndfile build
with MP3 support. The existing mono 16 kHz PCM16 WAV data URL and 1-D float
waveform paths work without the optional dependencies.

The external test checks both file hashes, the text-first message layout
and the decoded waveforms. It skips when `GEMMA_EVAL_PACKAGE` is unset.
Run the model separately to compare token IDs and generated output on Mars.

## Run the five integration tests

Run from the repository root with one free Mars GPU. Set `INFINI_ROOT` to the installed SDK prefix, `HPCC_PATH` to the HPCC prefix, and `CXX` to a C++17 compiler if `c++` is unavailable. Initialize the JSON and spdlog headers under `third_party/`. The configuration test compiles the factory probe against the same sources and SDK. The checkpoint test compares its manifest with the official safetensors header. No model download is performed.

```bash
export GEMMA_MODEL_DIR="$MODEL"
# Optional: export GEMMA_FIXTURES=/path/to/a/local/directory/with/cases.json
GEMMA_TEXT_TOKENS=32 python -m pytest -s -v "$TESTS" test/scripts/test_base_config_device_detection.py
```

The three inference tests run HF and InfiniLM in separate processes and check the exit codes. They generate fresh references, check input IDs and complete output sequences, and validate the trace for every prefill and decode step. The suite explicitly uses the `hf-static` vision mode for the static HF reference. Use the separate mask diagnostic below to test checkpoint semantics. Without external fixtures the suite uses synthetic images, a tone and silence. With fixtures, include both image and audio inputs. Results and logs remain under the printed pytest temporary directory. Without `GEMMA_MODEL_DIR`, the five hardware tests skip.

## Static KV geometry

At construction the model initializes two fixed FP32 RoPE frequency vectors using the same host-side rounding as Transformers and copies them to the worker device. These vectors have 128 and 256 elements. Every forward computes positions, phases and rotations on Mars. A long input in the text suite crosses the 1024-token sliding window and exercises both attention types.

Transformers 5.20.2 reserves `prompt length + max_new_tokens - 1` positions and retains the largest prior reservation on the same model. Masked columns can change BF16 reduction order on Mars. The single-row Gemma processor passes this width as `static_kv_extent`, capped at the cache capacity. For sliding layers the padded width is bounded by the window unless a long prefill itself needs more positions. The attention implementation pads unpopulated K/V columns with zeros and masks them before softmax. Only real tokens are written to the cache. Other models leave this optional field unset. For a comparable replay, use the same ordered prompts and token limits in fresh processes. Low-level callers that omit the field retain the original unpadded behavior.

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
