"""Fixtures shared by the Direct3D request encoding tests."""

import shutil

import pytest


@pytest.fixture(scope="session")
def d3d12_request_parser(tmp_path_factory):
    """Share the read-only parser within one pytest process, never its requests."""
    from .process import run
    from .runtimes import REPOSITORY

    compiler = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("no C++ compiler builds the worker's request parser")
    worker = tmp_path_factory.mktemp("d3d12-parser") / "worker"
    built = run(
        [
            compiler,
            "-std=c++17",
            REPOSITORY / "crosstl/project/directx_runtime_worker.cpp",
            "-o",
            worker,
        ],
        timeout=180,
    )
    assert built.status == "accepted", built.log
    return worker
