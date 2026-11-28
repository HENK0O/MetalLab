import json
import os
import subprocess
import sys
import time

import pytest

from metallab.adapters import (
    AdapterError,
    benchmark,
    inspect_model,
    mlxl3_progress,
    parse_mlx,
    parse_mlxl3,
    probe,
    register_engine,
)
from metallab.adapters.identity import check_model
from metallab.adapters.runner import execute
from metallab.system import CriticalMemoryWindow


def test_local_manifest_and_replacement(tmp_path):
    root = tmp_path / "weights"
    root.mkdir()
    (root / "config.json").write_text('{"model_type":"llama"}')
    (root / "tokenizer.json").write_text("{}")
    (root / "model.safetensors").write_bytes(b"synthetic test contents")
    first = inspect_model(root, "mlx-lm", tmp_path / "cache")
    assert inspect_model(root, cache_dir=tmp_path / "cache")["fingerprint"] == first["fingerprint"]
    (root / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(AdapterError, match="changed"):
        check_model(first)
    assert inspect_model(root, cache_dir=tmp_path / "cache")["fingerprint"] != first["fingerprint"]
    (root / "tokenizer_config.json").write_text('{"auto_map":{"AutoTokenizer":"code.Tokenizer"}}')
    with pytest.raises(AdapterError, match="built-in"):
        inspect_model(root)
    (root / "tokenizer_config.json").unlink()
    (root / "outside.json").symlink_to(__file__)
    with pytest.raises(AdapterError, match="Materialize"):
        inspect_model(root)


def test_fixture_and_conditions():
    e = register_engine("fixture")
    m = inspect_model(None, "fixture")
    assert probe(e, m)["ready"]
    w = {"prompt": "A simple example", "max_tokens": 5}
    base = benchmark(e, m, w)
    changed = benchmark(e, m, w, {"prefill_step_size": 512})
    assert base["fixture"] and base["quality"] == changed["quality"]
    assert changed["metrics"]["decode_tps"] > base["metrics"]["decode_tps"]
    assert benchmark(e, m, dict(w, max_tokens=1))["metrics"]["decode_tps"] is None
    for config in ({"LD_PRELOAD": "unexpected"}, {"prefill_step_size": True}, {"prefill_step_size": 37}):
        with pytest.raises(AdapterError, match="approved"):
            benchmark(e, m, w, config)
    with pytest.raises(AdapterError, match="cancelled"):
        benchmark(e, m, w, cancelled=lambda: True)


def test_native_report_edges():
    ready = {
        "type": "ready",
        "bridge_protocol": 1,
        "runtime_commit": "12345678",
        "model": "/local/model",
        "load_seconds": 1,
        "memory": {"mlx_peak_bytes": 8192, "process_id": 42},
    }
    complete = {
        "type": "complete",
        "request_id": "measurement",
        "token_hash": "f" * 16,
        "stats": {
            "prompt_tokens": 4,
            "evaluated_prompt_tokens": 4,
            "cached_prompt_tokens": 0,
            "decode_tokens": 2,
            "generated_tokens": 3,
            "decode_seconds": 0.5,
            "prefill_seconds": 0.02,
            "ttft_seconds": 0.03,
            "elapsed_seconds": 0.55,
            "memory": {"mlx_peak_bytes": 5120},
        },
    }

    def parse():
        return parse_mlxl3(
            b"\n".join(json.dumps(x).encode() for x in (ready, complete)),
            "12345678" + "0" * 32,
            "/local/model",
            3,
        )

    result = parse()
    assert result["metrics"]["decode_tps"] == 4 and result["metrics"]["prefill_tps"] == 200
    assert result["quality"]["token_ids"] is None
    assert result["raw"]["load_memory"] == {"mlx_peak_bytes": 8192}
    assert result["metrics"]["peak_memory_bytes"] == 5120
    ready["model"] = "wrong"
    with pytest.raises(AdapterError, match="different model"):
        parse()
    ready["model"] = "/local/model"
    ready["bridge_protocol"] = 2
    with pytest.raises(AdapterError, match="identity"):
        parse()
    ready["bridge_protocol"] = 1
    complete["stats"]["mtp_blocks"] = 1
    with pytest.raises(AdapterError, match="dispatch"):
        parse()
    for data in (b"", b"[]", b"{partial", json.dumps(ready).encode()):
        with pytest.raises(AdapterError):
            parse_mlxl3(data, "12345678", "/local/model", 3)


def test_bridge_reports_complete_progress_lines_even_when_runtime_aborts():
    phase_events = []
    callback = mlxl3_progress("1234567890abcdef", "/local/inkling", phase_events.append)
    payload = [
        {"type": "loading", "model": "/local/inkling"},
        {"type": "ready", "model": "/different", "bridge_protocol": 1, "runtime_commit": "12345678"},
        {"type": "ready", "model": "/local/inkling", "bridge_protocol": 1, "runtime_commit": "unmatched"},
        {"type": "delta", "request_id": "measurement", "text": "Output before readiness"},
        {"type": "ready", "model": "/local/inkling", "bridge_protocol": 1, "runtime_commit": "12345678"},
        {"type": "delta", "request_id": "another_request", "text": "Unrelated output"},
        {"type": "delta", "request_id": "measurement", "text": "First output"},
    ]
    script = (
        "import json,sys,time; events=json.loads(sys.argv[1]); "
        "first=json.dumps(events[0]); print(first[:12],end='',flush=True); time.sleep(.04); "
        "print(first[12:],flush=True); "
        "[print(json.dumps(event),flush=True) for event in events[1:]]; sys.exit(7)"
    )
    with pytest.raises(AdapterError, match="status 7"):
        execute([sys.executable, "-I", "-c", script, json.dumps(payload)], on_stdout_line=callback)
    assert phase_events == ["loading_model", "model_ready", "generating"]


def test_stream_parser_eos_nan_and_invalid_times():
    report = {
        "schema": 1,
        "token_ids": [2],
        "stop_reason": "stop",
        "arrival_ns": [1000],
        "prompt_tps": 15.0,
        "load_ns": 1200,
        "mlx_peak_bytes": 1024,
        "prompt_tokens": 3,
    }
    output = parse_mlx(json.dumps(report).encode(), 8)
    assert output["metrics"]["decode_tps"] is None and output["quality"]["stop_reason"] == "stop"
    for edit in (
        {"prompt_tps": float("nan")},
        {"arrival_ns": []},
        {"arrival_ns": [1000, 990], "token_ids": [1, 2]},
        {"stop_reason": "length"},
    ):
        with pytest.raises(AdapterError):
            parse_mlx(json.dumps(report | edit).encode(), 8)


@pytest.mark.parametrize("reset", [1, 2, None])
def test_critical_memory_requires_three_seconds_after_recovery(reset):
    pressure = CriticalMemoryWindow()
    for quarter in range(20):
        assert not pressure.observe(2, quarter / 4)
    for quarter in range(20, 31):
        assert not pressure.observe(4, quarter / 4)
    assert not pressure.observe(reset, 7.75)
    for quarter in range(32, 44):
        assert not pressure.observe(4, quarter / 4)
    assert pressure.observe(4, 11.0)


def test_unobserved_gap_resets_critical_memory_window():
    pressure = CriticalMemoryWindow()
    assert not pressure.observe(4, 0)
    assert not pressure.observe(4, 4)
    for quarter in range(17, 28):
        assert not pressure.observe(4, quarter / 4)
    assert pressure.observe(4, 7)


def test_runner_allows_warning_and_refuses_critical_preflight(monkeypatch):
    from metallab.adapters import runner

    monkeypatch.setattr(runner, "resource_guard", lambda _: None)
    command = [sys.executable, "-I", "-c", "print('completed')"]
    monkeypatch.setattr(runner, "memory_pressure_level", lambda: 2)
    assert execute(command, guard=True) == b"completed\n"
    monkeypatch.setattr(runner, "memory_pressure_level", lambda: 4)
    with pytest.raises(AdapterError, match="already at critical memory pressure"):
        execute(command, guard=True)


def test_child_limits_and_private_environment():
    assert (
        execute([sys.executable, "-I", "-c", "import os; print(os.getenv('HF_HUB_OFFLINE'))"]).strip()
        == b"1"
    )
    with pytest.raises(AdapterError, match="output"):
        execute([sys.executable, "-I", "-c", "print('a'*40000)"], max_bytes=300)
    with pytest.raises(AdapterError, match="wall time"):
        execute([sys.executable, "-I", "-c", "import time;time.sleep(10)"], timeout=0.25)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process-group supervision")
def test_guardian_observes_controller_death(tmp_path):
    signal_path = tmp_path / "heartbeat"
    child = (
        "import pathlib,time,sys\np=pathlib.Path(sys.argv[1])\nwhile True:\n p.touch()\n time.sleep(.02)"
    )
    controller = "import sys;sys.path.insert(0,sys.argv[1]);from metallab.adapters.runner import execute;execute([sys.executable,'-I','-c',sys.argv[2],sys.argv[3]])"
    from pathlib import Path

    from metallab.adapters import runner

    proc = subprocess.Popen(
        [
            sys.executable,
            "-I",
            "-c",
            controller,
            str(Path(runner.__file__).parents[2]),
            child,
            str(signal_path),
        ]
    )
    try:
        deadline = time.monotonic() + 3
        while not signal_path.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert signal_path.exists()
        proc.kill()
        proc.wait(timeout=2)
        time.sleep(0.2)
        before = os.stat(signal_path).st_mtime_ns
        time.sleep(0.12)
        assert os.stat(signal_path).st_mtime_ns == before
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2)


def test_imported_profile_preserves_private_bytes_and_scope(tmp_path):
    import hashlib

    from metallab.adapters.profiles import import_profile

    recording = tmp_path / "capture.xml"
    data = b"<trace-query-result><node><row><start-time>100</start-time><duration>10</duration></row></node></trace-query-result>"
    recording.write_bytes(data)
    row = import_profile(recording, tmp_path / "stored", "run-1", "prefill")
    assert not row["score_eligible"] and row["spans"][0]["duration_ns"] == 10
    assert row["sha256"] == hashlib.sha256(data).hexdigest()
    assert (tmp_path / "stored" / row["sha256"]).read_bytes() == data
    recording.write_text("<!DOCTYPE evil><trace-toc/>")
    with pytest.raises(AdapterError, match="DTD"):
        import_profile(recording, tmp_path / "stored", "run-1")


def test_profile_bundle_excludes_linked_files(tmp_path):
    from metallab.adapters.profiles import import_profile

    root = tmp_path / "recording.trace"
    root.mkdir()
    (root / "symbols").write_bytes(b"sample symbols")
    assert import_profile(root, tmp_path / "stored", "test")["method"] == "instruments-bundle"
    (root / "other").symlink_to(__file__)
    with pytest.raises(AdapterError, match="symbolic"):
        import_profile(root, tmp_path / "stored", "test")


def test_frozen_m5_bridge_report():
    from pathlib import Path

    # Raw bridge 1 events from the physical Qwen3.8 sample in examples/native/mlxl3-flash.json.
    wire = (Path(__file__).parent / "fixtures" / "mlxl3-2.0.39.jsonl").read_bytes()
    result = parse_mlxl3(wire, "21768f7dabfb7cd1cf751ef6f7c60f5ae322349a", "$MODEL", 16)
    assert result["prompt_tokens"] == 58
    assert result["quality"] == {
        "token_ids": None,
        "token_hash": "943099654cc38c02",
        "generated_tokens": 16,
        "stop_reason": "length",
    }
    assert result["raw"]["ready"]["mtp_supported"] and not result["raw"]["stats"]["mtp_blocks"]
    assert result["metrics"]["decode_tps"] == pytest.approx(4.671374572634158)
