"""Compare all fixed text prompts to fresh HF greedy outputs."""

import json
import os

import pytest
from mars_engine import engine_options


def test_mars_launch_config():
    options = engine_options("model", 32)
    assert options["device"] == "mars" and options["dtype"] == "bfloat16"
    assert options["cache_type"] == "static"
    assert options["max_batch_size"] == options["static_cache_capacity"] == 1
    assert options["max_tokens"] == 32
    assert not options["enable_graph"] and not options["enable_prefix_caching"]
    with pytest.raises(ValueError):
        engine_options("model", 0)


def test_text_infer(gemma_run, check_gemma_trace):
    work, run = gemma_run
    limit = int(os.environ.get("GEMMA_TEXT_TOKENS", "32"))
    assert limit > 0
    run("compare_text.py", "reference", "--tokens", str(limit))
    log = run("compare_text.py", "compare", "--tokens", str(limit))
    rows = [
        json.loads(s)
        for s in (work / "comparison.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) >= 20 and [row["index"] for row in rows] == list(range(len(rows)))
    assert "GEMMA_BOUND_WEIGHTS 677 mars:0 BF16" in log
    check_gemma_trace(log, rows)


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "GEMMA_DEVICE mars:0 past=0 length=5 images=0 audio=0 layers=48 aten=3 gpu_inputs=4 gpu_outputs=4 off_device=1 first=aten::copy_",
    ],
)
def test_missing_or_off_device_trace_rejected(check_gemma_trace, bad):
    row = dict(input_length=5, matched=True, actual=[1], expected=[1])
    with pytest.raises(AssertionError):
        check_gemma_trace(bad, [row])
