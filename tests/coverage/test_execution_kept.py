"""Execution verdicts kept between coverage runs (tools/coverage/executed.py)."""

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from tests.conformance import runner as harness
from tools.coverage import executed, execution

from .execution_cases import fake_harness, hlsl_result


def _count_runs(monkeypatch):
    """Count the cases each ``run_suite`` call gets, on top of the fake harness."""
    calls = []
    original = harness.run_suite

    def run_suite(cases, *args, **kwargs):
        calls.append(len(cases))
        return original(cases, *args, **kwargs)

    monkeypatch.setattr(harness, "run_suite", run_suite)
    return calls


@pytest.fixture
def kept(monkeypatch, tmp_path):
    folder = tmp_path / "executions"
    monkeypatch.setenv(executed.EXECUTIONS, str(folder))
    return folder


def _verdict(result):
    return tuple(getattr(result, name) for name in executed.FIELDS)


def test_a_run_without_the_variable_keeps_nothing(monkeypatch, tmp_path):
    monkeypatch.delenv(executed.EXECUTIONS, raising=False)
    fake_harness(monkeypatch, "preserved", 0, "d3d12-warp")
    calls = _count_runs(monkeypatch)
    execution.run([hlsl_result()], "d3d12-warp")
    execution.run([hlsl_result()], "d3d12-warp")
    assert calls == [2, 2]
    assert not any(tmp_path.iterdir())


def test_a_later_run_takes_the_kept_verdict_instead_of_running_again(monkeypatch, kept):
    fake_harness(monkeypatch, "preserved", 0, "d3d12-warp")
    calls = _count_runs(monkeypatch)
    [first], used = execution.run([hlsl_result()], "d3d12-warp")
    assert first.runtime == "d3d12-warp" and used == ["d3d12-warp"]
    assert len(list(kept.iterdir())) == 1
    [again], used_again = execution.run([hlsl_result()], "d3d12-warp")
    assert calls == [2]
    assert _verdict(again) == _verdict(first) and used_again == used


@pytest.mark.parametrize(
    "change",
    [
        "translation",
        "storage offset",
        "storage format",
        "runtime identity",
        "compiler version",
        "code",
    ],
)
def test_anything_the_verdict_depends_on_runs_the_probes_again(
    monkeypatch, kept, change
):
    fake_harness(monkeypatch, "preserved", 0, "d3d12-warp")
    calls = _count_runs(monkeypatch)
    execution.run([hlsl_result()], "d3d12-warp")
    result = hlsl_result()
    if change == "translation":
        native, translated = result.sources
        result = replace(result, sources=(native, translated + "\n"))
    elif change == "storage offset":
        result = replace(result, storage_offset=1)
    elif change == "storage format":
        result = replace(result, storage_format="rgba8")
    elif change == "runtime identity":
        select = harness.select_runtimes

        def other_device(spec, targets):
            chosen = select(spec, targets)
            return {
                target: [
                    (runtime, replace_identity(provision))
                    for runtime, provision in pairs
                ]
                for target, pairs in chosen.items()
            }

        monkeypatch.setattr(harness, "select_runtimes", other_device)
    elif change == "compiler version":
        executed._compilers.cache_clear()
        monkeypatch.setattr(executed.validators, "version", lambda tool: "next")
    else:
        executed.code_digest.cache_clear()
        monkeypatch.setattr(executed, "distributions", lambda: "numpy==99")
    try:
        execution.run([result], "d3d12-warp")
    finally:
        executed._compilers.cache_clear()
        executed.code_digest.cache_clear()
    assert calls == [2, 2]


def replace_identity(provision):
    class Other:
        available = provision.available
        identity = f"{provision.identity} (another driver)"

    return Other()


def test_only_the_verdicts_the_latest_run_used_survive(monkeypatch, kept):
    fake_harness(monkeypatch, "preserved", 0, "d3d12-warp")
    execution.run([hlsl_result()], "d3d12-warp")
    [old] = list(kept.iterdir())
    native, translated = hlsl_result().sources
    changed = replace(hlsl_result(), sources=(native, translated + "\n"))
    # The kept file predates this run by more than the one second of slack forget_unused allows.
    stamp = old.stat().st_mtime - 5
    os.utime(old, (stamp, stamp))
    execution.run([changed], "d3d12-warp")
    [new] = list(kept.iterdir())
    assert new != old


def test_a_verdict_the_runtime_did_not_give_is_not_kept(monkeypatch, kept):
    fake_harness(
        monkeypatch, "skipped", 0, "d3d12-warp", message="needs 64-bit atomics"
    )
    [result], _ = execution.run([hlsl_result()], "d3d12-warp")
    assert result.runtime == "" and result.unrun
    assert not any(kept.iterdir())


def test_the_code_digest_follows_the_installed_distributions(monkeypatch):
    assert "numpy==" in executed.distributions()
    executed.code_digest.cache_clear()
    try:
        before = executed.code_digest()
        executed.code_digest.cache_clear()
        monkeypatch.setattr(executed, "distributions", lambda: "numpy==99")
        assert executed.code_digest() != before
    finally:
        executed.code_digest.cache_clear()


# An engine whose probes run from engine/run.py: helper.py is imported, harness.loop is imported inside a function and
# harness.child is started with python -m. report.py and harness/unused.py are not reached; harness/budgets/ is data
# only the harness's tests read.
SMALL_TREE = {
    "engine/__init__.py": "",
    "engine/run.py": (
        "from . import helper\n\n\ndef go():\n    from harness import loop\n"
    ),
    "engine/helper.py": "COMMAND = ['-m', 'harness.child']\n",
    "engine/report.py": "from . import helper\n",
    "harness/__init__.py": "",
    "harness/loop.py": "",
    "harness/child.py": "",
    "harness/unused.py": "",
    "harness/runner.mjs": "",
    "harness/budgets/run.json": "{}",
}


@pytest.fixture
def small_tree(monkeypatch, tmp_path):
    for name, text in SMALL_TREE.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    monkeypatch.setattr(executed, "ROOT", tmp_path)
    monkeypatch.setattr(executed, "ENTRY", tmp_path / "engine" / "run.py")
    monkeypatch.setattr(executed, "CODE", (tmp_path / "engine", tmp_path / "harness"))
    monkeypatch.setattr(executed, "TEST_DATA", (tmp_path / "harness" / "budgets",))
    executed.code_digest.cache_clear()
    yield tmp_path
    executed.code_digest.cache_clear()


def test_the_code_digest_reads_the_modules_the_probes_reach(small_tree):
    found = [path.relative_to(small_tree).as_posix() for path in executed.code_files()]
    assert found == [
        "engine/__init__.py",
        "engine/helper.py",
        "engine/run.py",
        "harness/__init__.py",
        "harness/child.py",
        "harness/loop.py",
        "harness/runner.mjs",
    ]


@pytest.mark.parametrize(
    "name,changes",
    [
        ("engine/report.py", False),
        ("harness/unused.py", False),
        ("harness/budgets/run.json", False),
        ("engine/helper.py", True),
        ("harness/loop.py", True),
        ("harness/child.py", True),
        ("harness/runner.mjs", True),
    ],
)
def test_only_a_change_to_the_code_the_probes_reach_runs_them_again(
    small_tree, name, changes
):
    before = executed.code_digest()
    executed.code_digest.cache_clear()
    path = small_tree / name
    path.write_text(path.read_text() + "\n# changed\n")
    assert (executed.code_digest() != before) is changes


def test_the_code_digest_holds_the_harness_the_probes_run_on():
    found = {
        path.relative_to(executed.ROOT).as_posix() for path in executed.code_files()
    }
    # The harness execution.py calls, the worker it starts with python -m, and the Vulkan and WebGPU runners.
    for name in (
        "tools/coverage/execution.py",
        "tools/coverage/compute_words.py",
        "tools/coverage/executed.py",
        "tools/coverage/opengl_pairs.py",
        "tools/coverage/opengl_sampler_pairs.py",
        "tools/coverage/gles_shared.py",
        "tools/coverage/gles_vulkan_pairs.py",
        "tools/coverage/gles_vertex_pairs.py",
        "tools/coverage/gles_geometry_pairs.py",
        "tools/coverage/gles_evaluation_pairs.py",
        "tools/coverage/gles_control_pairs.py",
        "tests/conformance/vulkan_patches.py",
        "tests/conformance/vulkan_geometry.py",
        "tests/conformance/vulkan_strips.py",
        "tools/coverage/vulkan_geometry_streams.py",
        "tools/coverage/vulkan_emissions.py",
        "tools/coverage/vulkan_strip_feedback.py",
        "tools/coverage/vulkan_sample_interface.py",
        "tools/coverage/vulkan_sampling.py",
        "tools/coverage/gles_fences.py",
        "tools/coverage/gles_opencl_calls.py",
        "tools/coverage/gles_opencl_ids.py",
        "tools/coverage/gles_opencl_image_layout.py",
        "tools/coverage/gles_opencl_images.py",
        "tools/coverage/gles_opencl_shared.py",
        "tools/coverage/gles_opencl_squares.py",
        "tools/coverage/opencl_from_gles.py",
        "tools/coverage/gles_from_opencl.py",
        "tools/coverage/glsl_opencl_desktop.py",
        "tools/coverage/vulkan_to_opencl.py",
        "tools/coverage/opencl_named.py",
        "tools/coverage/slang_aligned.py",
        "tests/conformance/runner.py",
        "tests/conformance/runtimes.py",
        "tests/conformance/worker.py",
        "tests/conformance/vulkan_batch.py",
        "tests/conformance/vkrun.c",
        "tests/conformance/vulkan_task.py",
        "tests/conformance/vulkan_callable.py",
        "tests/conformance/vulkan_hit.py",
        "tests/conformance/vulkan_miss.py",
        "tools/coverage/vulkan_callables.py",
        "tools/coverage/vulkan_hits.py",
        "tools/coverage/vulkan_misses.py",
        "tools/coverage/vulkan_payloads.py",
        "tools/coverage/vulkan_task.py",
        "tools/coverage/webgpu/tint.mjs",
        "tools/coverage/webgpu/samples.mjs",
        "tools/coverage/wgsl_samples.py",
        "tools/coverage/webgpu/webgl.mjs",
        "tools/coverage/webgl_pairs.py",
        "tools/coverage/webgl_pair_draw.py",
        "tools/coverage/webgl_centroid.py",
        "tools/coverage/webgl_views.py",
        "tools/coverage/webgl_from_gles.py",
        "tools/coverage/webgl_from_vulkan.py",
        "tools/coverage/webgl_es_functions.py",
        "tools/coverage/webgl_pair_feedback.py",
        "tools/coverage/webgl_vectors.py",
        "tools/coverage/webgl_uniforms.py",
        "tools/coverage/webgl_pair_textures.py",
        "tools/coverage/webgl_textures.py",
        "tools/coverage/webgl_encoding.py",
    ):
        assert name in found, name
    # The report, the probe templates, the harness's own tests and its size budgets run no probe.
    for name in (
        "tools/coverage/publish.py",
        "tools/coverage/pairs.py",
        "tools/coverage/gles_opencl_exchange.py",
        "tools/coverage/probes.py",
        "tools/coverage/runner.py",
        "tools/coverage/templates/__init__.py",
        "tools/coverage/templates/primitives.py",
        "tools/coverage/features/slang.py",
        "tests/conformance/test_harness.py",
    ):
        assert name not in found, name
    assert not any(name.startswith("tests/conformance/size_budgets/") for name in found)


def test_every_module_the_probe_code_loads_is_in_the_code_digest():
    # Reading imports statically must not miss one Python makes: what importing the probes' code loads from the two
    # folders, packages included, is part of the digest.
    script = (
        "import sys\n"
        "import tools.coverage.execution\n"
        "import tests.conformance.cases, tests.conformance.interface, tests.conformance.runner\n"
        "import tests.conformance.runtimes, tests.conformance.worker\n"
        "print('\\n'.join(getattr(module, '__file__', None) or '' for module in list(sys.modules.values())))\n"
    )
    output = subprocess.run(
        [sys.executable, "-c", script],
        cwd=executed.ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    loaded = {Path(line).resolve() for line in output.splitlines() if line}
    inside = {
        path
        for path in loaded
        if any(path.is_relative_to(folder) for folder in executed.CODE)
    }
    assert len(inside) > 10
    assert inside <= set(executed.code_files())


def test_the_linux_coverage_leg_carries_its_executions_like_its_verdicts():
    import yaml

    workflow = yaml.safe_load(
        (executed.ROOT / ".github/workflows/coverage.yml").read_text()
    )
    steps = {step.get("name"): step for step in workflow["jobs"]["linux"]["steps"]}
    restored = steps["Restore verdicts"]["with"]["path"].splitlines()
    saved = steps["Keep verdicts"]["with"]["path"].splitlines()
    for name, folder in (
        ("Measure coverage", "coverage-executions"),
        ("Measure the translation matrix", "pairs-executions"),
    ):
        env = steps[name]["env"]
        assert env[executed.EXECUTIONS] == "${{ runner.temp }}/" + folder
        assert (
            env[executed.EXECUTIONS] in restored and env[executed.EXECUTIONS] in saved
        )
