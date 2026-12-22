"""CPU-only regression tests for the measurement and replay scripts."""

import hashlib
import json
import runpy
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
bench = runpy.run_path(str(HERE / "benchmark_mars.py"))
replay = runpy.run_path(str(HERE / "diagnose_text.py"))
diff = replay["differences"]
read_cases = runpy.run_path(str(HERE / "media_fixtures.py"))["read_cases"]


def test_timing_excludes_preprocessing_from_prefill_only():
    runner = SimpleNamespace(execute_model=lambda batch: None)
    engine = SimpleNamespace(model_runner=runner)
    steps = iter([True, False, False])

    def step():
        runner.execute_model(SimpleNamespace(is_prefill=next(steps)))
        return True

    engine.step = step
    original = runner.execute_model

    def generate():
        for _ in range(3):
            engine.step()
        return [
            SimpleNamespace(
                prompt_token_ids=[1, 2], outputs=[SimpleNamespace(token_ids=[7, 8, 9])]
            )
        ]

    clock = iter([1.0, 1.25, 1.75, 2.0, 2.25, 2.5, 3.0])
    row = bench["measure"](engine, generate, lambda: next(clock))
    assert row["prefill_ms"] == 500
    assert row["ttft_ms"] == 1000
    assert row["decode_tps"] == 4
    assert row["generated_tps"] == 1.5
    assert engine.step is step and runner.execute_model is original


def test_benchmark_rejects_unfinished_generation():
    engine = SimpleNamespace(
        model_runner=SimpleNamespace(execute_model=lambda batch: None),
        step=lambda: True,
    )
    with pytest.raises(RuntimeError, match="one prefill"):
        bench["measure"](
            engine, lambda: [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[])])]
        )


def test_median_excludes_warmup_and_checks_output():
    metrics = (
        "generated_tps",
        "ttft_ms",
        "prefill_ms",
        "prefill_tps",
        "decode_tps",
        "end_to_end_s",
    )
    rows = [
        dict(
            round=i, input_tokens=2048, output_ids=[42], **dict.fromkeys(metrics, value)
        )
        for i, value in enumerate((500, 11, 9, 7))
    ]
    assert bench["summarize"](rows, 3)["generated_tps"] == 9
    with pytest.raises(ValueError):
        bench["summarize"](rows[1:], 3)
    rows[2]["output_ids"] = [35]
    with pytest.raises(ValueError):
        bench["summarize"](rows, 3)


def test_prompt_includes_tokenizer_prefix():
    def encode(s):
        return [0] + s.split()

    assert len(encode(bench["text_prompt"](encode))) == 2048
    with pytest.raises(ValueError):
        bench["text_prompt"](lambda _: [2])


def test_first_mismatch_is_zero_based_in_replay():
    ref = dict(index=0, expected=[10, 11, 12])
    assert list(diff([ref], [dict(ref, actual=[10, 21, 22])])) == [(ref, 1, 11, 21)]
    assert list(diff([ref], [dict(ref, actual=ref["expected"])])) == []
    with pytest.raises(ValueError, match="stopping"):
        list(diff([ref], [dict(ref, actual=[10])]))
    with pytest.raises(ValueError, match="Incomplete"):
        list(diff([ref], []))


def test_skipping_matches_preserves_static_extent():
    refs = [
        dict(ids=[0] * n, limit=m) for n, m in [(30, 32), (22, 32), (28, 1), (31, 40)]
    ]
    observed = list(replay["with_static_extents"](refs))
    assert [r["static_kv_extent"] for r in observed] == [61, 61, 61, 70]
    assert all("static_kv_extent" not in r for r in refs)


def test_fixture_integrity_and_pcm_scale(tmp_path):
    f = tmp_path / "one.wav"
    with wave.open(str(f), "wb") as w:
        w.setparams((1, 2, 16000, 2, "NONE", "none"))
        w.writeframes(bytes([0, 128, 0, 64]))
    case = dict(
        file=f.name, sha256=hashlib.sha256(f.read_bytes()).hexdigest(), question="?"
    )
    manifest = tmp_path / "cases.json"
    manifest.write_text(json.dumps([case]))
    ((name, question, data),) = read_cases(tmp_path)
    assert (name, question, data.tolist()) == ("one", "?", [-1, 0.5])
    manifest.write_text(json.dumps([case, case]))
    with pytest.raises(ValueError, match="unique"):
        list(read_cases(tmp_path))
    f.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Modified"):
        list(read_cases(tmp_path))
