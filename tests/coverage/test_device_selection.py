"""Explicit runtime selection must keep independent device checks and caches separate."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from tools.coverage import execution, tint
from tools.coverage.model import Feature, Result

DEVICES = ("opengles-llvmpipe", "opencl-pocl", "webgpu-vulkan", "vulkan-lavapipe")


def _probe(language, name="abs"):
    return Result(
        Feature(language, "function", name, None),
        "input",
        "supported",
        sources=("fin", "fin"),
    )


@pytest.mark.parametrize("mask", [None, *range(16)])
def test_select_direct_and_harness_devices_independently(monkeypatch, mask):
    def host(device):
        def run(items, root, workers):
            for index, result in items:
                yield index, replace(result, runtime=device)

        return SimpleNamespace(RUNTIME=device, accepts=lambda _: True, run=run)

    gles, opencl, webgpu, vulkan = DEVICES
    monkeypatch.setitem(execution._DIRECT, "gles", host(gles))
    monkeypatch.setitem(execution._DIRECT, "opencl", host(opencl))
    monkeypatch.setattr(tint, "compare", lambda *_: (True, ""))
    cached = []

    def kept(selection):
        cached.append(selection)
        return SimpleNamespace(
            lookup=lambda result, languages: replace(result, runtime=vulkan),
            forget_unused=lambda: None,
        )

    monkeypatch.setattr(execution, "_kept", kept)
    monkeypatch.setattr(
        execution, "_pass", lambda *_: pytest.fail("unexpected harness run")
    )
    probes = [
        _probe("gles"),
        _probe("opencl"),
        _probe("wgsl", "subgroupElect"),
        _probe("wgsl"),
    ]
    selected = [
        device for i, device in enumerate(DEVICES) if mask is None or mask & (1 << i)
    ]
    spec = "available" if mask is None else ",".join(reversed(selected)) or "none"
    results, used = execution.run(probes, runtimes=spec)
    assert used == sorted(selected)
    assert cached == (
        ["available" if mask is None else vulkan] if vulkan in selected else []
    )
    # A Vulkan-only request still measures the WGSL probe via SPIR-V.
    fallback = vulkan if vulkan in selected else ""
    assert [result.runtime for result in results] == [
        gles if gles in selected else "",
        opencl if opencl in selected else "",
        webgpu if webgpu in selected else fallback,
        fallback,
    ]


def test_unavailable_webgpu_never_falls_back_to_another_device(monkeypatch):
    monkeypatch.setattr(tint, "compare", lambda *_: (None, "no Vulkan adapter"))
    monkeypatch.setattr(
        execution, "_pass", lambda *_: pytest.fail("unexpected fallback")
    )
    probe = _probe("wgsl", "subgroupElect")
    (result,), used = execution.run([probe], "webgpu-vulkan")
    assert not used and not result.runtime
    assert result.unrun == "on webgpu-vulkan, no Vulkan adapter"
