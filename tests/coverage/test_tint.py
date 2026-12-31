"""WGSL is checked by naga and then by Tint (tools/coverage/tint.py), and naga reads it without ``enable subgroups;``."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from tools.coverage import __main__ as cli
from tools.coverage import (
    execution,
    issues,
    lowering,
    pairs,
    probes,
    runner,
    tint,
    validators,
)
from tools.coverage.features import wgsl
from tools.coverage.model import PAIR, Feature, Result

WEBGPU = Path(tint.__file__).with_name("webgpu")
SUBGROUPS = (
    "enable subgroups;\n"
    "diagnostic(off, subgroup_uniformity);\n"
    "@group(0) @binding(0) var<storage, read_write> outp: array<f32>;\n"
    "@compute @workgroup_size(64, 1, 1)\n"
    "fn main(@builtin(global_invocation_id) id: vec3<u32>) {\n"
    "    if (id.x % 3u != 0u) {\n"
    "        outp[id.x] = subgroupAdd(outp[id.x]);\n"
    "    }\n"
    "}\n"
)


def test_naga_reads_wgsl_with_the_subgroups_directive_blanked_out():
    read = validators.naga_source(SUBGROUPS)
    # Only the directive naga has not implemented goes; every other line keeps its text and its number.
    assert read.splitlines() == ["", *SUBGROUPS.splitlines()[1:]]
    assert validators.naga_source("enable f16;\n") == "enable f16;\n"
    assert (
        validators.naga_source("  enable subgroups ;  \nfn f() {}\n") == "\nfn f() {}\n"
    )


def test_wgsl_toolchain_is_naga_then_tint():
    assert validators.toolchain("wgsl") == ("naga", "tint")


def _recorder(tmp_path: Path, tool: str, status: int) -> tuple[str, ...]:
    """A stand-in for ``tool`` that copies the file it is given to ``tmp_path/<tool>.wgsl`` and exits ``status``."""
    script = tmp_path / f"{tool}.py"
    script.write_text(
        "import shutil, sys\n"
        f"shutil.copy(sys.argv[1], {str(tmp_path / (tool + '.wgsl'))!r})\n"
        f"print('probe.wgsl:1:1: error: {tool} rejected it', file=sys.stderr) if {status} else None\n"
        f"sys.exit({status})\n"
    )
    return (sys.executable, str(script))


@pytest.mark.parametrize("naga_status, tint_status", [(0, 0), (0, 1), (1, 0)])
def test_naga_checks_the_blanked_source_and_tint_the_source_as_written(
    monkeypatch, tmp_path, naga_status, tint_status
):
    commands = {
        "naga": _recorder(tmp_path, "naga", naga_status),
        "tint": _recorder(tmp_path, "tint", tint_status),
    }
    monkeypatch.setattr(validators, "command", lambda name: commands[name])
    verdict = validators.validate("wgsl", SUBGROUPS)
    assert verdict.accepted == (not naga_status and not tint_status)
    assert (tmp_path / "naga.wgsl").read_text() == validators.naga_source(SUBGROUPS)
    if naga_status:
        # Tint does not run on a module naga rejects.
        assert "naga rejected it" in verdict.log
        assert not (tmp_path / "tint.wgsl").exists()
    else:
        assert (tmp_path / "tint.wgsl").read_text() == SUBGROUPS
        assert ("tint rejected it" in verdict.log) == bool(tint_status)


@pytest.mark.parametrize(
    "source, extension",
    [
        ("var x: texture_storage_2d<r32uint, atomic>;", True),
        ("var x: texture_storage_2d_array < r64uint, read_write >;", True),
        ("var x: texture_storage_3d<r32sint, /* data */ atomic>;", True),
        ("const r64uint = 7u;", False),
        ("var x: texture_storage_2d<r32uint, read_write>;", False),
        ("// var x: texture_storage_2d<r64uint, atomic>;\n", False),
        ("/* outer /* inner */ texture_storage_2d<r32uint, atomic> */", False),
    ],
)
def test_only_extension_images_use_naga_alone(monkeypatch, tmp_path, source, extension):
    commands = {
        "naga": _recorder(tmp_path, "naga", 0),
        "tint": _recorder(tmp_path, "tint", 1),
    }
    monkeypatch.setattr(validators, "command", lambda name: commands[name])
    verdict = validators.validate("wgsl", source)
    assert (tmp_path / "naga.wgsl").read_text() == source
    assert (tmp_path / "tint.wgsl").exists() is not extension
    assert verdict.accepted is extension


def test_lowering_hands_naga_the_blanked_source(monkeypatch, tmp_path):
    commands = {
        "naga": _recorder(tmp_path, "naga", 1),
        "spirv-dis": ("false",),
    }
    monkeypatch.setattr(validators, "command", lambda name: commands[name])
    assembly, log = lowering.lower("wgsl", SUBGROUPS)
    assert not assembly and "naga rejected it" in log
    assert (tmp_path / "naga.wgsl").read_text() == validators.naga_source(SUBGROUPS)


def test_tint_needs_node_and_the_configured_webgpu_package(monkeypatch, tmp_path):
    monkeypatch.delenv(tint.VARIABLE, raising=False)
    assert tint.command() == () and tint.version() == ""
    package = tmp_path / "webgpu"
    package.mkdir()
    monkeypatch.setenv(tint.VARIABLE, str(package))
    # A directory that holds no package is not an installation.
    assert tint.command() == ()
    (package / "index.js").write_text("")
    (package / "package.json").write_text(json.dumps({"version": "0.6.2"}))
    monkeypatch.setattr(tint.shutil, "which", lambda name: None)
    assert tint.command() == ()
    monkeypatch.setattr(tint.shutil, "which", lambda name: f"/usr/bin/{name}")
    assert tint.command() == ("/usr/bin/node", str(tint.SCRIPT), str(package))
    assert tint.version() == "tint (npm webgpu 0.6.2)"


def test_the_pinned_webgpu_package_is_locked_with_integrity_hashes():
    manifest = json.loads((WEBGPU / "package.json").read_text())
    assert manifest["dependencies"] == {"webgpu": "0.6.2", "playwright-core": "1.62.0"}
    lock = json.loads((WEBGPU / "package-lock.json").read_text())
    assert lock["packages"][""]["dependencies"] == manifest["dependencies"]
    installed = {k: v for k, v in lock["packages"].items() if k}
    assert installed["node_modules/webgpu"]["version"] == "0.6.2"
    assert installed["node_modules/playwright-core"]["version"] == "1.62.0"
    assert all(entry["integrity"].startswith("sha512-") for entry in installed.values())
    assert tint.SCRIPT.is_file()


def test_first_error_passes_over_naga_warnings():
    log = (
        "[WARN  naga::front::wgsl::parse::directive] error: unknown `diagnostic(…)` rule name `subgroup_uniformity`\n"
        "Could not parse WGSL:\n"
        "error: no definition in scope for identifier: `subgroupElect`\n"
    )
    assert validators.first_error(log, "wgsl") == (
        "error: no definition in scope for identifier: `subgroupElect`"
    )


def test_tools_names_tint_when_only_tint_is_missing(monkeypatch, capsys):
    monkeypatch.setattr(
        validators, "available", lambda language, target="": language != "wgsl"
    )
    monkeypatch.setattr(validators, "missing", lambda language, target="": "tint")
    monkeypatch.setattr(validators, "version", lambda tool: "v")
    assert cli.main(["tools"]) == 0
    row = next(
        line for line in capsys.readouterr().out.splitlines() if line.startswith("wgsl")
    )
    assert row.endswith("see tools/coverage/tint.py")


WGSL_DEF = """
match fiu32_f16: f32 | i32 | u32 | f16

////////////////////////////////////////////////////////////////////////////////
// Builtin Functions                                                          //
////////////////////////////////////////////////////////////////////////////////
@must_use @const implicit(T: fiu32_f16)
  fn abs(T) -> T

//////////////////////////////////////////
// subgroups
//////////////////////////////////////////
@must_use @stage("compute") implicit(T: fiu32_f16)
  fn subgroupAdd(value: T) -> T

////////////////////////////////////////////////////////////////////////////////
// Value constructors                                                         //
////////////////////////////////////////////////////////////////////////////////
@must_use @const fn i32() -> i32
"""


def test_subgroup_probes_enable_the_extension_and_drop_the_uniformity_diagnostic():
    found = {f.name: f for f in wgsl.parse(WGSL_DEF, {"abs"})}
    assert found["subgroupAdd"].extension == "subgroups"
    assert found["abs"].extension == ""
    probe = probes.build(found["subgroupAdd"], "wgsl").source
    assert probe.startswith(
        "enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n@group(0)"
    )
    # A function outside the subgroups section enables nothing.
    assert "enable" not in probes.build(found["abs"], "wgsl").source


@pytest.mark.skipif(not validators.command("tint"), reason="Tint is not installed")
def test_tint_requires_the_subgroups_directive(tmp_path):
    (tmp_path / "enabled.wgsl").write_text(SUBGROUPS)
    (tmp_path / "blanked.wgsl").write_text(validators.naga_source(SUBGROUPS))
    accepted = validators.run(
        [*validators.command("tint"), "enabled.wgsl"], str(tmp_path)
    )
    assert accepted.accepted, accepted.log
    rejected = validators.run(
        [*validators.command("tint"), "blanked.wgsl"], str(tmp_path)
    )
    assert not rejected.accepted
    assert "without extension 'subgroups'" in validators.first_error(rejected.log)


_ELECT = Feature("wgsl", "function", "subgroupElect", None)
_UNDEFINED = "error: no definition in scope for identifier: `subgroupElect`"


@pytest.mark.parametrize(
    "name, diagnostic, tint_status, accepted",
    [
        ("subgroupElect", _UNDEFINED, 0, True),
        ("subgroupElect", _UNDEFINED, 1, False),
        ("subgroupElect", "error: type mismatch", 0, False),
        ("subgroupAdd", _UNDEFINED, 0, False),
    ],
)
def test_only_the_unsupported_native_election_can_use_tint_alone(
    tmp_path, monkeypatch, name, diagnostic, tint_status, accepted
):
    monkeypatch.setattr(
        runner, "_validated", lambda *args: validators.Verdict(False, diagnostic)
    )
    command = _recorder(tmp_path, "tint", tint_status)
    monkeypatch.setattr(tint, "command", lambda: command)
    feature = Feature("wgsl", "function", name, None)
    source = "enable subgroups;\nfn f() { let first = subgroupElect(); }"
    probed, verdict = runner._native_verdict(feature, "wgsl", source, "")
    assert verdict.accepted is accepted
    assert probed == feature  # the translation keeps the ordinary two compilers
    recorded = tmp_path / "tint.wgsl"
    if name == "subgroupElect" and diagnostic == _UNDEFINED:
        assert recorded.read_text() == source
    else:
        assert not recorded.exists()


@pytest.mark.parametrize("matches", [None, True, False])
def test_webgpu_election_reports_an_unavailable_device_or_a_mismatch(
    monkeypatch, matches
):
    monkeypatch.setattr(execution, "_kept", lambda _: None)

    def compare(sources, words):
        assert words is None
        return matches, "readback"

    monkeypatch.setattr(tint, "compare", compare)
    result = Result(_ELECT, "input", "supported", sources=("fin", "fin"))
    (judged,), used = execution.run([result])
    assert judged.outcome == ("wrong" if matches is False else "supported")
    if matches is None:
        assert "readback" in judged.unrun and not judged.runtime and not used
        assert execution.idle([judged]) == ["wgsl"]
    else:
        assert used == [judged.runtime] == ["webgpu-vulkan"]
        assert execution.idle([judged]) == []
        regular = Feature("wgsl", "function", "abs", None)
        other = Result(regular, "input", "supported", sources=("fin", "fin"))
        assert execution.idle([judged, other]) == ["wgsl"]
        if not matches:
            assert "readback" in judged.detail
            row = {"language": "wgsl", "direction": "input"}
            feature = {
                "name": "subgroupElect",
                "category": "function",
                "detail": judged.detail,
            }
            body = issues.bug_body(row, "cause", [feature], "CrossGL/crosstl")
            assert "--feature subgroupElect --execute" in body


@pytest.mark.skipif(not tint.command(), reason="Dawn is not installed")
def test_election_readback_catches_an_inverted_result():
    native = """
enable subgroups;
diagnostic(off, subgroup_uniformity);
@group(0) @binding(1) var<storage, read_write> outp: array<i32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x % 3u != 0u) {
        outp[id.x] = select(0, 1, subgroupElect());
    }
}
"""
    match, reason = tint.compare((native, native))
    if match is None and "no Vulkan adapter" in reason:
        pytest.skip(reason)
    assert match, reason
    match, reason = tint.compare(
        (native, native.replace("select(0, 1,", "select(1, 0,"))
    )
    assert match is False and "lane" in reason


_WORKGROUPS = {
    "barrier-in-loop": "iin",
    "shared-2d-array": "iin",
    "shared-memory": "fin",
    "shared-memory-in-helper": "iin",
    "shared-struct-array": "iin",
    "shared-vector-array": "iin",
    "specialization-array-size": "fin",
}


@pytest.mark.parametrize("direction", ["input", "output"])
@pytest.mark.parametrize("name,buffer", _WORKGROUPS.items())
def test_workgroup_rows_send_the_same_input_bits(monkeypatch, direction, name, buffer):
    import numpy as np

    feature = Feature("wgsl", "compute", name, None)
    native = probes.build(feature, "wgsl").source
    assert execution.input_buffers(native) == (buffer,)
    result = Result(feature, direction, "supported", sources=(native, native))

    def compare(sources, words):
        assert sources == result.sources
        assert len(words) == 64
        actual = np.array(words, np.uint32).tobytes()
        assert actual == execution.probe_inputs(feature, buffer)[:64].tobytes()
        return True, ""

    monkeypatch.setattr(execution, "_kept", lambda _: None)
    monkeypatch.setattr(tint, "compare", compare)
    (judged,), used = execution.run([result])
    assert used == [judged.runtime] == ["webgpu-vulkan"]
    assert judged.outcome == "supported"
    assert not judged.unrun and not execution.idle([judged])


@pytest.mark.parametrize(
    "name,into,runtimes",
    [
        ("abs", "", "available"),
        ("shared-memory", "spirv", "available"),
        ("shared-memory", "", "vulkan-lavapipe"),
    ],
)
def test_webgpu_keeps_ordinary_probes_pairs_and_explicit_runtimes_on_spirv(
    monkeypatch, name, into, runtimes
):
    category = "function" if name == "abs" else "compute"
    feature = Feature("wgsl", category, name, None)
    result = Result(
        feature,
        PAIR if into else "input",
        "supported",
        sources=("fin", "fin"),
        into=into,
    )
    error = "VUID-StandaloneSpirv-None-10684"

    def run_spirv(language, items, selection, root, workers, via_spirv):
        assert language == "wgsl" and via_spirv
        assert selection == runtimes and items == [(0, result)]
        native = {"outcome": "invalid", "message": error}
        translated = {"outcome": "preserved"}
        record = (native, translated, {}, False, "", True, None, None, False)
        return {0: record}, "vulkan-lavapipe", {}

    monkeypatch.setattr(execution, "_kept", lambda _: None)
    monkeypatch.setattr(execution, "_pass", run_spirv)
    monkeypatch.setattr(tint, "compare", lambda *_: pytest.fail("unexpected WebGPU"))
    (judged,), used = execution.run([result], runtimes=runtimes)
    assert used == ["vulkan-lavapipe"] and not judged.runtime
    assert error in judged.unrun


@pytest.mark.parametrize("code,verdict", [(0, True), (2, None), (3, False), (1, None)])
def test_webgpu_transports_words_and_separates_failures(monkeypatch, code, verdict):
    command = ("node", "tint.mjs", "package")
    words = [0, 1, 0x80000000, 0xFFFFFFFF] * 16
    source = (
        "@id(7) override crossgl_workgroup_size_x: u32;\n"
        "@id(8) override crossgl_workgroup_size_y: u32 = 4u;\n"
        "@id(9) override size: u32;"
    )

    def run(args, *, input, capture_output, text, timeout):
        assert args == ["node", str(WEBGPU / "compare.mjs"), "package"]
        assert json.loads(input) == ["native", source, words, {"7": 1}]
        assert capture_output and text and timeout > 0
        return subprocess.CompletedProcess(args, code, stderr="warning\nreadback\n")

    monkeypatch.setattr(tint, "command", lambda: command)
    monkeypatch.setattr(tint.subprocess, "run", run)
    match, detail = tint.compare(("native", source), words)
    assert match is verdict
    assert detail == ("" if verdict else "readback")


@pytest.mark.parametrize("source", ["cuda", "hip", "metal", "mojo", "opencl"])
def test_webgpu_only_compares_shared_arrays_with_a_wgsl_reference(monkeypatch, source):
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    feature = Feature(source, "compute", "shared-memory", None)
    pair = Result(
        feature,
        "pair",
        "supported",
        sources=("fin", "fin"),
        into="wgsl",
        reference="wgsl",
    )
    error = "VUID-StandaloneSpirv-None-10684"

    def spirv(language, items, selection, root, workers, via_spirv):
        assert via_spirv and selection == "vulkan-lavapipe"
        return {}, selection, {0: error}

    monkeypatch.setattr(execution, "_pass", spirv)
    monkeypatch.setattr(tint, "compare", lambda *_: (None, "no Vulkan adapter"))
    (unrun,), used = execution.run([pair])
    assert not used and not unrun.runtime and unrun.outcome == "supported"
    assert "no Vulkan adapter" in unrun.unrun
    (explicit,), used = execution.run([pair], runtimes="vulkan-lavapipe")
    assert used == ["vulkan-lavapipe"] and error in explicit.unrun
    monkeypatch.setattr(tint, "compare", lambda *_: (False, "lane 0 expected 1, got 2"))
    (wrong,), used = execution.run([pair])
    assert used == ["webgpu-vulkan"] and wrong.outcome == "wrong"
    assert execution.failure(wrong.detail) == execution.DIVERGED
    assert execution.STAND_IN in wrong.detail and "both WGSL shaders" in wrong.detail
    assert f"The {source} source is translated without running it." in wrong.detail
    assert not execution._webgpu(replace(pair, into="glsl", reference="glsl"))
    assert not execution._webgpu(replace(pair, reference=""))
    for name in (
        "specialization-array-size",
        "subgroup-size",
        "subgroup-size-in-helper",
    ):
        assert not execution._webgpu(replace(pair, feature=replace(feature, name=name)))


def test_webgpu_reports_a_rejected_translation_separately_from_a_mismatch(monkeypatch):
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    failure = "invalid WebGPU translation: missing pipeline constants"
    monkeypatch.setattr(tint, "compare", lambda *_: (False, failure))
    result = Result(_ELECT, "output", "supported", sources=("fin", "fin"))
    (wrong,), used = execution.run([result])
    assert used == ["webgpu-vulkan"] and wrong.outcome == "wrong"
    assert execution.failure(wrong.detail) == execution.REJECTED
    assert failure in wrong.detail and execution.STAND_IN not in wrong.detail


@pytest.mark.skipif(not validators.available("wgsl"), reason="naga and Tint required")
def test_webgpu_runs_a_host_sized_translation_and_catches_a_wrong_word(monkeypatch):
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    feature = Feature("cuda", "compute", "shared-memory", None)
    pair = pairs.run_pair(feature, "cuda", "wgsl", replace(feature, language="wgsl"))
    assert pair.outcome == "supported" and pair.reference == "wgsl", pair.detail
    native, translated = pair.sources
    assert len(validators.host_workgroup_constants(translated)) == 3
    # A single workgroup element can lower to a scalar. Perturb the store
    # regardless of how the translation reads that element.
    changed = translated.replace("outp[i] = ", "outp[i] = 1234.0 + ", 1)
    assert changed != translated
    (same, wrong), used = execution.run(
        [pair, replace(pair, sources=(native, changed))]
    )
    if "no Vulkan adapter" in same.unrun:
        pytest.skip(same.unrun)
    assert used == ["webgpu-vulkan"]
    assert same.outcome == "supported" and same.runtime == used[0], same.unrun
    assert wrong.outcome == "wrong" and wrong.runtime == used[0]
    assert execution.failure(wrong.detail) == execution.DIVERGED
    assert "lane 0" in wrong.detail and execution.STAND_IN in wrong.detail


@pytest.mark.parametrize("single_group", [False, True])
def test_translation_sends_only_host_workgroup_overrides(monkeypatch, single_group):
    source = """
@id(7) override crossgl_workgroup_size_x: u32;
@id(8) override crossgl_workgroup_size_y: u32 = 2u;
@id(9) override crossgl_workgroup_size_z: u32;
@id(10) override user_constant: u32;
"""
    words = [0, 0xFFFFFFFF] * 32
    expected = [0] * 65 + words

    def run(payload):
        native, generated, inputs, sizes, count, *dispatch = payload
        assert native is None and generated == source and inputs == words
        assert sizes == {"7": 1, "9": 1}
        assert count == 65 and dispatch == ([None, True] if single_group else [])
        return subprocess.CompletedProcess([], 0, stdout=json.dumps(expected)), ""

    monkeypatch.setattr(tint, "_run", run)
    values, error = tint.translation(source, words, 65, single_group=single_group)
    assert values == expected and not error


@pytest.mark.skipif(not tint.command(), reason="Dawn is not installed")
@pytest.mark.parametrize("single_group", [False, True])
def test_translation_readback_respects_workgroup_dimensions(single_group):
    source = """
@id(7) override crossgl_workgroup_size_x: u32;
@id(8) override crossgl_workgroup_size_y: u32 = 2u;
@id(9) override crossgl_workgroup_size_z: u32;
@group(0) @binding(0) var<storage, read> inputs: array<u32>;
@group(0) @binding(1) var<storage, read_write> output_words: array<u32>;
@compute @workgroup_size(crossgl_workgroup_size_x, crossgl_workgroup_size_y, crossgl_workgroup_size_z)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.y == 1u) { output_words[id.x] = inputs[id.x] + 17u; }
}
"""
    words = list(range(64))
    values, error = tint.translation(source, words, 65, single_group=single_group)
    if error == "no Vulkan adapter":
        pytest.skip(error)
    written = 1 if single_group else 64
    expected = [i + 17 for i in range(written)] + [0xA5A5A5A5] * (65 - written)
    assert values == expected + words, error


@pytest.mark.skipif(not tint.command(), reason="Dawn is not installed")
def test_workgroup_readback_checks_the_first_lane_and_the_trailing_guard():
    source = """
@group(0) @binding(0) var<storage, read_write> uin: array<u32>;
@group(0) @binding(1) var<storage, read_write> outp: array<u32>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    outp[i] = uin[i];
}
"""
    words = [0, 1, 0x80000000, 0xFFFFFFFF] * 16
    write = "outp[i] = uin[i];"
    native = source.replace(write, write + " uin[i] = 99u;")

    def compare(original, replacement):
        return tint.compare((original, source.replace(write, replacement)), words)

    match, reason = compare(native, write)
    if match is None and "no Vulkan adapter" in reason:
        pytest.skip(reason)
    assert match, reason
    for lane in (0, 64):
        mutation = write + f" if (i == 0u) {{ outp[{lane}u] = 17u; }}"
        match, reason = compare(native, mutation)
        assert match is False and f"lane {lane} " in reason
    unwritten = source.replace(write, "if (i != 63u) { " + write + " }")
    match, reason = compare(unwritten, write)
    assert match is None and "invalid native readback at lane 63" in reason


@pytest.mark.skipif(not validators.available("wgsl"), reason="naga and Tint required")
def test_all_wgsl_workgroup_array_probes_run_in_both_directions(monkeypatch):
    results = [
        run(Feature("wgsl", "compute", name, None), "wgsl")
        for name in _WORKGROUPS
        for run in (runner.run_input, runner.run_output)
    ]
    for result in results:
        assert result.outcome == "supported", result.detail
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    checked, used = execution.run(results)
    if all("no Vulkan adapter" in result.unrun for result in checked):
        pytest.skip(checked[0].unrun)
    assert used == ["webgpu-vulkan"]
    for result in checked:
        assert result.runtime == "webgpu-vulkan", result.unrun
        assert result.outcome == "supported", result.detail


@pytest.mark.skipif(not validators.available("wgsl"), reason="naga and Tint required")
def test_webgpu_sampling_checks_texels_bias_and_depth(monkeypatch):
    from tools.coverage import wgsl_samples

    monkeypatch.setattr(execution, "_kept", lambda _: None)
    rows = [
        run(feature, "wgsl")
        for feature in wgsl_samples.PROBES.values()
        for run in (runner.run_input, runner.run_output)
    ]
    for row in rows:
        assert row.outcome == "supported" and row.sources, row.detail or row.unrun
    measured, used = execution.run(rows)
    if all("no Vulkan adapter" in row.unrun for row in measured):
        pytest.skip(measured[0].unrun)
    assert used == ["webgpu-vulkan"]
    assert not execution.idle(measured)
    for row in measured:
        assert row.runtime == used[0], row.unrun
        assert row.outcome == "supported", row.detail

    # Use independent, valid shaders with the round trip's exact binding layout.
    # A lost bias can return the right value for a constant-coordinate probe.
    faults = {
        "textureSample": ("tex, smp, uv)", "tex, smp, uv.yx)"),
        "textureSampleBias": ("2.0 * floor(uv.x * 2.0) - 1.0", "0.0"),
        "textureSampleCompare": ("uv, uv.x)", "uv, 0.0)"),
    }
    for row in rows:
        if row.direction == "input":
            native, translated = row.sources
            damaged = native.replace(*faults[row.feature.name])
            assert damaged != native
            (wrong, broken), _ = execution.run(
                [
                    replace(row, sources=(native, damaged)),
                    replace(row, sources=(damaged, translated)),
                ],
                runtimes=used[0],
            )
            assert wrong.outcome == "wrong" and wrong.runtime == used[0]
            assert execution.failure(wrong.detail) == execution.DIVERGED
            assert "pixel" in wrong.detail
            assert not broken.runtime and broken.outcome == "supported"
            assert "its native probe diverged" in broken.unrun
    output = next(row for row in rows if row.direction == "output")
    native, translated = output.sources
    moved = translated.replace("@binding(0)", "@binding(7)")
    assert moved != translated
    (rejected,), _ = execution.run(
        [replace(output, sources=(native, moved))], runtimes=used[0]
    )
    assert rejected.outcome == "wrong" and rejected.runtime == used[0]
    assert execution.failure(rejected.detail) == execution.REJECTED
