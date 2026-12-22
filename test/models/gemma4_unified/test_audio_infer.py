"""Check full token sequences and device placement for audio with text."""

import json


def test_audio_infer(gemma_media, check_gemma_trace):
    work, run, args = gemma_media
    log = run("compare_media.py", "audio", *args)
    output = work / "audio-comparison.jsonl"
    rows = [
        json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()
    ]
    check_gemma_trace(log, rows, audio=True)
