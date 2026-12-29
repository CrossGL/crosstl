"""The Mojo coverage job must run each selected compiler or CPU test."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tools.coverage import mojo_native

ROOT = Path(__file__).resolve().parents[2]


def test_native_tests_use_the_mojo_install_in_the_coverage_job():
    path = ROOT / ".github/workflows/coverage.yml"
    steps = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]["compute"]["steps"]
    (install,) = (s for s in steps if "CROSSTL_COVERAGE_MOJO=" in s.get("run", ""))
    (check,) = (s for s in steps if "tools.coverage.mojo_native" in s.get("run", ""))
    assert steps.index(install) < steps.index(check)
    assert install["if"] == check["if"] == "matrix.backend == 'mojo'"
    assert "python -m pip install pytest==" in check["run"]
    assert "python -m tools.coverage.mojo_native" in check["run"]
    assert not check.get("continue-on-error")


def test_new_host_checks_join_the_selection_as_their_tests_land(tmp_path):
    buffers = tmp_path / "tests/test_translator/test_mojo_hlsl_buffer_objects.py"
    buffers.parent.mkdir(parents=True)
    buffers.write_text("", encoding="utf-8")
    base = mojo_native.selected_tests(tmp_path)
    assert len(base) == 5
    assert "tests/coverage/test_mojo_masks.py::test_mojo_boolean_vectors_on_cpu" in base
    buffers.write_text(
        "def test_mojo_counter_updates_on_the_host(tmp_path): pass\n", encoding="utf-8"
    )
    module = tmp_path / "tests/test_backend/test_mojo/test_divmod.py"
    module.parent.mkdir(parents=True)
    module.touch()
    added = set(mojo_native.selected_tests(tmp_path)) - set(base)
    assert {test.split("::")[1] for test in added} == {
        "test_mojo_counter_updates_on_the_host",
        "test_divmod_words_against_native_mojo",
        "test_every_case_builds_with_mojo[divmod]",
    }


def test_another_mojo_executable_cannot_stand_in_for_the_pin(monkeypatch, tmp_path):
    monkeypatch.setenv("CROSSTL_COVERAGE_MOJO", str(tmp_path / "mojo"))
    monkeypatch.setenv("PATH", "original")
    monkeypatch.setattr(mojo_native.shutil, "which", lambda name: "other/mojo")
    with pytest.raises(SystemExit, match="pinned Mojo compiler"):
        mojo_native.main()


@pytest.mark.parametrize("outcome", ["passed", "skipped", "missing", "failed"])
@pytest.mark.parametrize("index", [0, -1])
def test_only_executed_native_tests_count(monkeypatch, tmp_path, outcome, index):
    compiler = tmp_path / "mojo"
    monkeypatch.setenv("CROSSTL_COVERAGE_MOJO", str(compiler))
    monkeypatch.setenv("PATH", "original")
    monkeypatch.setattr(mojo_native.shutil, "which", lambda name: str(compiler))
    monkeypatch.chdir(ROOT)
    expected = mojo_native.selected_tests(ROOT)

    def run(args, plugins):
        assert os.environ["PATH"].split(os.pathsep) == [str(tmp_path), "original"]
        assert args[-len(expected) :] == expected
        (required,) = plugins
        for node in expected:
            affected = node == expected[index]
            for phase in ("setup", "call", "teardown"):
                if affected and phase == "call" and outcome == "missing":
                    continue
                passed = not affected or phase != "call" or outcome == "passed"
                report = SimpleNamespace(nodeid=node, when=phase, passed=passed)
                required.pytest_runtest_logreport(report)
        return int(outcome == "failed")

    monkeypatch.setattr(pytest, "main", run)
    if outcome == "passed":
        mojo_native.main()
    else:
        with pytest.raises(SystemExit) as error:
            mojo_native.main()
        if outcome == "failed":
            assert error.value.code == 1
        else:
            assert expected[index] in str(error.value)
