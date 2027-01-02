"""Parallel device checks must keep every selector and every required verdict."""

import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from tools import pytest_required


def _invoke(tmp_path, *args):
    root = Path(__file__).resolve().parents[1]
    return subprocess.run(
        [sys.executable, "-m", "tools.pytest_required", *args],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": str(root),
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "PYTEST_ADDOPTS": "",
        },
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.mark.parametrize(
    "problem", ["none", "failure", "skip", "collection", "missing"]
)
def test_other_groups_cannot_hide_a_missing_verdict(tmp_path, problem):
    cases = {
        "none": "assert True",
        "failure": "assert False",
        "skip": "pytest.skip('no driver')",
        "collection": "assert True",
        "missing": "assert True",
    }
    (tmp_path / "test_probe.py").write_text(
        "import pytest\nfrom pathlib import Path\n"
        "def test_first():\n    Path('first').touch()\n"
        f"def test_case():\n    {cases[problem]}\n"
        "def test_last():\n    Path('last').touch()\n"
        "def test_unselected():\n    raise AssertionError('not selected')\n"
    )
    middle = ["test_probe.py::test_case"]
    if problem == "collection":
        (tmp_path / "test_other.py").write_text(
            "import pytest\npytest.skip('no driver', allow_module_level=True)\n"
        )
        middle.append("test_other.py")
    if problem == "missing":
        middle.append("test_probe.py::test_absent")
    outcome = _invoke(
        tmp_path,
        "-q",
        "-rs",
        "test_probe.py::test_first",
        "--next-group",
        "-q",
        "-rs",
        *middle,
        "--next-group",
        "-q",
        "-rs",
        "test_probe.py::test_last",
    )
    assert (outcome.returncode == 0) == (problem == "none"), outcome
    assert (tmp_path / "first").exists() and (tmp_path / "last").exists()
    assert "not selected" not in outcome.stdout
    if problem in {"skip", "collection"}:
        assert "Required tests did not run" in outcome.stdout


def test_an_empty_group_cannot_start_discovery(tmp_path):
    (tmp_path / "test_probe.py").write_text(
        "from pathlib import Path\nPath('collected').touch()\ndef test_it(): pass\n"
    )
    result = _invoke(tmp_path, "test_probe.py", "--next-group", "-q")
    assert result.returncode and "explicit test file" in result.stderr
    assert not (tmp_path / "collected").exists()


def test_the_groups_can_make_progress_together(monkeypatch):
    barrier = threading.Barrier(2, timeout=10)

    def meet(args):
        barrier.wait()
        return subprocess.CompletedProcess(args, 0, stdout=b"")

    monkeypatch.setattr(pytest_required, "_run_group", meet)
    assert pytest_required._parallel([__file__, "--next-group", __file__]) == 0
