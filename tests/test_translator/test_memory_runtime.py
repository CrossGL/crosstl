"""The Vulkan loader and the selected device must reach both memory helpers."""

import os
import subprocess

import pytest

from tests.kernel_value_helpers import vulkan_environment

from . import test_memory_pointers, test_memory_views


def test_provisioned_paths_override_the_host(monkeypatch):
    monkeypatch.setenv("LD_LIBRARY_PATH", "/other")
    monkeypatch.setenv("DYLD_LIBRARY_PATH", "/private/mac")
    monkeypatch.delenv("VK_LAYER_PATH", raising=False)
    selected = {"LD_LIBRARY_PATH": "/selected"}
    env = vulkan_environment(selected)
    assert env["LD_LIBRARY_PATH"] == "/selected"
    assert env["DYLD_LIBRARY_PATH"] == "/private/mac"
    assert "VK_LAYER_PATH" not in env
    assert selected == {"LD_LIBRARY_PATH": "/selected"}


@pytest.mark.parametrize("helper", [test_memory_pointers, test_memory_views])
def test_memory_dispatch_keeps_the_loader_and_selected_driver(
    tmp_path, monkeypatch, helper
):
    inherited = {
        "LD_LIBRARY_PATH": "/private/mesa/lib",
        "VK_LAYER_PATH": "/private/layers",
        "VK_INSTANCE_LAYERS": "VK_LAYER_KHRONOS_validation",
    }
    selected = {
        "CROSSTL_CONFORMANCE_VKRUN": "selected-vkrun",
        "VK_DRIVER_FILES": "selected-icd.json",
        "VK_ICD_FILENAMES": "selected-icd.json",
    }
    monkeypatch.setenv("UNRELATED_SETTING", "local")
    for key, value in inherited.items():
        monkeypatch.setenv(key, value)
    for key in selected:
        monkeypatch.setenv(key, "other")
    launches = []

    def capture(command, **kwargs):
        if command[0] != "spirv-as":
            env = kwargs["env"]
            assert "UNRELATED_SETTING" not in env
            launches.append(
                (command[0], {key: env.get(key) for key in inherited | selected})
            )
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    monkeypatch.setattr(subprocess, "run", capture)
    helper._run(tmp_path, selected.copy(), 'OpEntryPoint GLCompute %1 "run"\n', [])
    assert launches == [("selected-vkrun", inherited | selected)]
    assert all(os.environ[key] == "other" for key in selected)
