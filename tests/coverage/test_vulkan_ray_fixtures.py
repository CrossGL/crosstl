"""Reuse fixed ray modules only within one batch and one target environment."""

from types import SimpleNamespace

from tests.conformance import runner
from tools.coverage import vulkan_callables, vulkan_draws
from tools.coverage.model import Result

from .hit_queries import query_feature


def test_ray_distance_stages_share_companions_but_keep_both_probes(
    tmp_path, monkeypatch
):
    runtime = SimpleNamespace(id="vulkan-test")
    device = SimpleNamespace(available=True)
    monkeypatch.setattr(
        runner,
        "select_runtimes",
        lambda *_: {"spirv": [(runtime, device)]},
    )
    builds, stages = [], {}

    def compile_shader(path, shader, *, environment):
        builds.append((path.suffix, shader, environment))
        return path.with_suffix(".spv"), ""

    def observe(items, runtime, device, root, lower, fixture, *, stage):
        assert len(items) == 1
        modules, error = vulkan_callables._fixtures(root, stage, fixture)
        assert not error
        stages[stage] = modules
        return {items[0][0]: stage}

    monkeypatch.setattr(vulkan_draws, "_fixture", compile_shader)
    monkeypatch.setattr(vulkan_callables, "run", observe)
    rows = [
        (i, Result(query_feature(name, "hlsl"), "input", "supported"))
        for i, name in enumerate(("RayTMin", "RayTCurrent"))
    ]
    found, used, skipped = vulkan_draws.run(rows, runtime.id, tmp_path / "draws")
    assert found == {0: "minimum", 1: "current"}
    assert used == runtime.id and not skipped
    assert stages["minimum"] == stages["current"]
    assert len(stages["minimum"]) == len(builds) == len(set(builds)) == 4


def test_fixture_reuse_keeps_sources_stages_and_targets_separate(tmp_path, monkeypatch):
    builds = []

    def compile_shader(path, shader, *, environment):
        data = (path.suffix, shader, environment)
        builds.append(data)
        module = path.with_suffix(".spv")
        module.write_text(repr(data))
        return module, ""

    monkeypatch.setattr(vulkan_draws, "_fixture", compile_shader)
    source = tmp_path / "first.rmiss"
    build = vulkan_draws._ray_fixture_builder()
    original = build(source, "miss", environment="vulkan1.2")
    assert build(tmp_path / "other.rmiss", "miss", environment="vulkan1.2") == original
    for path, text, target in (
        (source, "miss", "vulkan1.1"),
        (source, "changed", "vulkan1.2"),
        (source.with_suffix(".rgen"), "miss", "vulkan1.2"),
    ):
        module, error = build(path, text, environment=target)
        assert not error and module != original[0]
        assert module.read_text() == repr((path.suffix, text, target))
    assert build(source, "miss", environment="vulkan1.2") == original
    assert original[0].read_text() == repr((".rmiss", "miss", "vulkan1.2"))
    assert len(builds) == 4
    vulkan_draws._ray_fixture_builder()(source, "miss", environment="vulkan1.2")
    assert len(builds) == 5


def test_failed_companion_builds_are_retried(tmp_path, monkeypatch):
    tools = []

    def run(command, _root):
        tools.append(command[0])
        return SimpleNamespace(accepted=len(tools) not in (1, 3), log="rejected")

    monkeypatch.setattr(vulkan_draws.validators, "command", lambda tool: [tool])
    monkeypatch.setattr(vulkan_draws.validators, "run", run)
    build = vulkan_draws._ray_fixture_builder()
    source = tmp_path / "ray.rgen"
    compiler, validator = "glslangValidator", "spirv-val"
    for tool in (compiler, validator):
        module, reason = build(source, "ray", environment="vulkan1.2")
        assert module is None and tool in reason
    module, reason = build(source, "ray", environment="vulkan1.2")
    assert module and not reason
    assert build(source, "ray", environment="vulkan1.2") == (module, reason)
    assert tools == [compiler, compiler, validator, compiler, validator]
