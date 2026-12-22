"""Static generation contract for the entire image set."""

import json


def test_image_infer(gemma_media, check_gemma_trace):
    work, run, args = gemma_media
    log = run("compare_media.py", "compare", *args)
    output = work / "hf-static-comparison.jsonl"
    rows = [
        json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()
    ]
    assert all(row["vision_mask"] == "hf-static" for row in rows)
    check_gemma_trace(log, rows, image=True)
