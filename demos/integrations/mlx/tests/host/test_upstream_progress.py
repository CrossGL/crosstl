"""Progress is available even if a hosted worker never returns evidence."""

import json
import threading
from types import SimpleNamespace

import pytest

from demos.integrations.mlx.portable_host import verify_upstream_ops as ops


def test_run_seed_is_available_before_the_first_worker_exits(
    tmp_path, monkeypatch, capsys
):
    args = SimpleNamespace(
        output_dir=tmp_path / "evidence",
        group="fft",
        seed=0,
        packages=tmp_path,
        mlx_root=tmp_path,
    )
    monkeypatch.setattr(ops, "verify_prepared", lambda _: {})
    monkeypatch.setattr(ops, "package_target", lambda _: "opengl")
    monkeypatch.setattr(ops, "upstream_test_sources", lambda *_: {})
    monkeypatch.setattr(ops, "load_indexes", lambda _: ("opengl", {}, ()))

    def interrupted(_, output, mode):
        assert mode == "cpu"
        log = capsys.readouterr().err
        assert "--seed 0" in log
        assert "opengl" in log and "fft" in log and mode in log
        raise InterruptedError("runner stopped")

    monkeypatch.setattr(ops, "run_worker", interrupted)
    with pytest.raises(InterruptedError, match="runner stopped"):
        ops.verify(args)
    evidence = json.loads((args.output_dir / "evidence.json").read_text())
    assert not evidence["passed"]
    assert evidence["error"] == "runner stopped"


def test_progress_follows_only_the_recorded_test_prefix(tmp_path):
    from demos.integrations.mlx.portable_host import upstream_progress

    tests = ops.upstream_tests("opengl", "fft")
    path = tmp_path / "upstream.json"
    assert "0/" in upstream_progress.checkpoint(path, tests)
    assert tests[0] in upstream_progress.checkpoint(path, tests)
    path.write_text(json.dumps({"tests": [{"test": tests[0], "failures": 1}]}))
    progress = upstream_progress.checkpoint(path, tests)
    assert f"1/{len(tests)}" in progress and tests[1] in progress
    assert "passed" not in progress
    path.write_text(json.dumps({"tests": [{"test": name} for name in tests]}))
    progress = upstream_progress.checkpoint(path, tests)
    assert f"{len(tests)}/{len(tests)}" in progress
    assert "awaiting" not in progress and "passed" not in progress


@pytest.mark.parametrize(
    "data",
    [
        "",
        '{"tests": [',
        "null",
        '{"tests": 1}',
        '{"tests": [null]}',
        '{"tests":[{"test":"unexpected"}]}',
        '{"tests":[{"test":"first"},{"test":"first"}]}',
    ],
)
def test_partial_or_unrelated_records_cannot_advance_progress(tmp_path, data):
    from demos.integrations.mlx.portable_host import upstream_progress

    path = tmp_path / "upstream.json"
    path.write_text(data)
    assert (
        upstream_progress.checkpoint(path, ("first", "second"))
        == "checkpoint unavailable"
    )
    assert path.read_text() == data


def test_progress_stops_on_exception_and_reports_only_the_trace_size(
    tmp_path, monkeypatch
):
    from demos.integrations.mlx.portable_host import upstream_progress

    directory = tmp_path / "native"
    directory.mkdir()
    trace = tmp_path / ops.COMPACT_TRACE
    trace.write_bytes(b"private")
    seen = threading.Event()
    messages = []
    threads = []

    def capture(message, **options):
        messages.append(message)
        assert options["flush"] is True
        threads.append(threading.current_thread())
        seen.set()

    monkeypatch.setattr(upstream_progress, "print", capture, raising=False)
    with pytest.raises(TimeoutError, match="timeout"):
        with upstream_progress.follow(directory, ("first",), trace, interval=0.01):
            assert seen.wait(5)
            raise TimeoutError("timeout")
    assert messages and all(
        "native" in line and "first" in line and "7 bytes" in line for line in messages
    )
    assert not any("private" in line for line in messages)
    assert not any(t.is_alive() for t in threads)
