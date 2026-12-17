import json
from pathlib import Path

import pytest

from scripts.run_original_offline import prepare_run, RUN_MARKER


def test_isolated_runner_never_opens_unknown_directory(tmp_path):
    unknown = tmp_path / "original"
    unknown.mkdir()
    (unknown / "isolated-paper.db").write_bytes(b"do not touch")
    with pytest.raises(ValueError, match="Refusing"):
        prepare_run(unknown, True)
    with pytest.raises(FileExistsError):
        prepare_run(unknown, False)
    assert (unknown / "isolated-paper.db").read_bytes() == b"do not touch"


def test_runner_resume_recovers_cycle_and_market_expiration(tmp_path):
    output = tmp_path / "new-run"
    offset, seen = prepare_run(output, False)
    assert offset == 0 and seen == {}
    assert (output / "run-marker.txt").read_text().strip() == RUN_MARKER
    (output / "isolated-paper.db").write_bytes(b"isolated fixture")
    (output / "cycles.jsonl").write_text(json.dumps({"cycle": 2}) + "\n")
    (output / "capture-02.json").write_text(json.dumps({"captures":[{"market":{
        "ticker":"TEST","close_time":"2026-12-17T05:00:00Z"}}]}))
    assert prepare_run(output,True) == (2, {"TEST":"2026-12-17T05:00:00Z"})
