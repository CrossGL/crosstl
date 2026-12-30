"""Test processes that build the Vulkan runner at the same time do not take each other's file away."""

from types import SimpleNamespace

from tests.conformance import toolchains


def test_two_processes_build_the_runner_at_once(tmp_path, monkeypatch):
    process, built, tools = [1], [], []

    def link(command, timeout):
        output = command[-1]
        output.write_bytes(b"runner")
        built.append(output)
        if process == [1]:
            # The second process starts and ends its build while the first one still runs its own.
            process[:] = [2]
            tools.append(toolchains.vkrun())
            process[:] = [1]
        return SimpleNamespace(status="accepted", log="")

    monkeypatch.setattr(toolchains, "CACHE", tmp_path)
    monkeypatch.setattr(toolchains, "_override", lambda name: None)
    monkeypatch.setattr(toolchains.shutil, "which", lambda name: "/usr/bin/cc")
    monkeypatch.setattr(toolchains.os, "getpid", lambda: process[0])
    monkeypatch.setattr(toolchains, "run", link)
    tools.append(toolchains.vkrun())

    assert all(tool.available for tool in tools)
    assert tools[0].command == tools[1].command
    assert len(set(built)) == 2
    assert [path.read_bytes() for path in tmp_path.iterdir()] == [b"runner"]
