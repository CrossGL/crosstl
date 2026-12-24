"""Shared toolchain discovery for core tests and project demos."""

import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import pytest


@lru_cache(maxsize=1)
def _xcrun_resolves_missing_metal_toolchain() -> bool:
    """Hide only a confirmed missing component, not an inconclusive probe."""
    xcrun = shutil.which("xcrun")
    if xcrun is None:
        return False

    try:
        lookup = subprocess.run(
            [xcrun, "-sdk", "macosx", "-f", "metal"],
            capture_output=True,
            check=False,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return False
    if lookup.returncode != 0:
        return False

    with tempfile.TemporaryDirectory() as temp_dir:
        source_path = Path(temp_dir) / "probe.metal"
        output_path = Path(temp_dir) / "probe.air"
        source_path.write_text(
            """
#include <metal_stdlib>
using namespace metal;
kernel void probe() {}
""".lstrip(),
            encoding="utf-8",
        )
        try:
            probe = subprocess.run(
                [
                    xcrun,
                    "-sdk",
                    "macosx",
                    "metal",
                    "-c",
                    str(source_path),
                    "-o",
                    str(output_path),
                ],
                capture_output=True,
                check=False,
                text=True,
                timeout=30,
            )
        except subprocess.TimeoutExpired:
            return False

    diagnostics = "\n".join(
        part for part in (probe.stdout, probe.stderr) if part.strip()
    )
    return (
        probe.returncode != 0
        and "missing Metal Toolchain" in diagnostics
        and "xcodebuild -downloadComponent MetalToolchain" in diagnostics
    )


def pytest_collection_modifyitems(config, items):
    # Tests that a pinned WARP library is documented to fail become strict
    # expected failures on that library only; see tests/directx_runtime_defects.py.
    from tests.directx_runtime_defects import mark_known_runtime_defects

    mark_known_runtime_defects(items)


def _hide_incomplete_xcrun(monkeypatch):
    if not _xcrun_resolves_missing_metal_toolchain():
        return

    real_which = shutil.which

    def which(name, *args, **kwargs):
        if name == "xcrun":
            return None
        return real_which(name, *args, **kwargs)

    monkeypatch.setattr(shutil, "which", which)


@pytest.fixture(autouse=True)
def hide_xcrun_when_metal_toolchain_is_incomplete(monkeypatch):
    _hide_incomplete_xcrun(monkeypatch)


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    """Hide xcrun from ``skipif`` conditions too: they run when a test module is imported."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        _hide_incomplete_xcrun(monkeypatch)
        yield
