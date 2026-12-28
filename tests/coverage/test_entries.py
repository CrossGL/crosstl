"""A compiler can accept a library without the shader the coverage probe needs."""

import pytest

from tests.coverage.issue_cases import backend_row, coverage_report, feature_entry
from tools.coverage import entries, issues, pairs, runner, validators
from tools.coverage.model import Feature, Param, Signature, Type

SIN = Signature(Type("float"), (Param(Type("float")),))


def probe(language):
    return Feature(language, "function", "sin", SIN, crossgl="sin")


@pytest.mark.parametrize("language", runner.OUTPUT_BACKENDS)
def test_an_empty_module_is_not_a_shader(language):
    comment = {"mojo": "#", "spirv": ";"}.get(language, "//")
    for text in ("", "  \n", f"{comment} generated code\n"):
        assert entries.MISSING in entries.missing(language, "compute", text)


@pytest.mark.parametrize(
    ("language", "library", "shader"),
    [
        ("opencl", "__kernel void lost(void);", "kernel void probe(void) {}"),
        ("opencl", 'char *s = "__kernel void lost() {}";', "__kernel void main_() {}"),
        ("cuda", "__device__ void f() {}", 'extern "C" __global__ void f() {}'),
        ("hip", "// __global__ void lost() {}", "__global__ void f() {}"),
        ("glsl", "void main();", "void main(void) {}"),
        ("gles", "#version 310 es\nvoid f() {}", "void main() {}"),
        ("webgl", "/* void main() {} */", "void /* stage */ main() {}"),
        (
            "wgsl",
            "/* /* nested */ @compute */ fn f() {}",
            "@/*stage*/compute @workgroup_size(1) fn f() {}",
        ),
        ("wgsl", "@vertex fn f() {}", "// /*\n@compute @workgroup_size(1) fn f() {}"),
    ],
)
def test_the_entry_must_be_defined_outside_comments(language, library, shader):
    assert entries.MISSING in entries.missing(language, "compute", library)
    assert not entries.missing(language, "compute", shader)


@pytest.mark.parametrize(
    ("language", "library"),
    [
        ("opencl", "int helper(void) { return 1; }"),
        ("wgsl", "fn helper() {}"),
        ("glsl", "#version 450\nvoid helper() {}"),
        ("gles", "#version 310 es\nvoid helper() {}"),
    ],
)
def test_compiler_accepted_libraries_fail_all_three_directions(
    monkeypatch, language, library
):
    import crosstl

    if not validators.available(language):
        pytest.skip(f"{validators.TOOLS[language]} is not installed")
    assert validators.validate(language, library).accepted
    original = crosstl.translate

    def lose_entry(*args, backend, **kwargs):
        if backend == runner.OUTPUT_BACKENDS[language]:
            return library
        return original(*args, backend=backend, **kwargs)

    monkeypatch.setattr(crosstl, "translate", lose_entry)
    feature = probe(language)
    for result in (
        runner.run_input(feature, language),
        runner.run_output(feature, language),
        pairs.run_pair(probe("hlsl"), "hlsl", language, feature),
    ):
        assert result.outcome == "wrong", result.detail
        assert entries.MISSING in result.detail
        assert not result.sources


def test_a_blank_import_is_caught_before_a_round_trip_can_hide_it(monkeypatch):
    def translate(source, suffix, target, backend):
        assert target == "cgl"
        return "/* no code */"

    monkeypatch.setattr(runner, "translate", translate)
    monkeypatch.setattr(validators, "available", lambda *args: True)
    monkeypatch.setattr(runner, "_validated", lambda *args: validators.Verdict(True))
    result = runner.run_input(probe("opencl"), "opencl")
    assert (result.outcome, result.detail) == ("wrong", entries.EMPTY_IMPORT)


def test_missing_entries_share_one_cause_and_a_compiler_accepted_reproduction():
    row = backend_row(
        "opencl",
        "output",
        [
            feature_entry(
                name, "wrong", detail=entries.missing("opencl", "compute", source)
            )
            for name, source in [("sin", ""), ("cos", "float f() { return 1; }")]
        ],
    )
    data = coverage_report(row)
    actions = issues.plan(data, [])
    [bug] = [action for action in actions if action.key.startswith("wrong/")]
    assert "clang accepts the translated" in bug.body
    assert "entry point is missing" in bug.body
    assert "sin" in bug.body and "cos" in bug.body
    applied = issues.applied([], [(action, i) for i, action in enumerate(actions, 1)])
    # The tracking issue can now link to the new bug. The bug itself should not change.
    assert not any(a.key == bug.key for a in issues.plan(data, applied))
