"""Reproduction commands and labels for the routes of the crash campaign."""

import pytest

from tools.tracker import engine
from tools.tracker.sources import fuzz


def finding(source, route, path="shader.cgl", program="shader Broken {}"):
    signature = f"{route}|crash|KeyError|file.py:emit"
    summary = {
        "seed": 19,
        "importers": {source: {"newSignatures": [signature]}},
        "new": {signature: path},
    }
    (scan,) = fuzz.scan(summary, {signature: program}, "o/r")
    return scan


@pytest.mark.parametrize(
    "source,backend,label,suffix",
    [
        ("opengl", "cgl", "glsl", ".vert"),
        ("vulkan", "cgl", "spirv", ".spvasm"),
        ("directx", "cgl", "hlsl", ".hlsl"),
        ("wgsl", "cgl", "wgsl", ".wgsl"),
        ("webgl", "cgl", "webgl", ".frag"),
        ("cgl", "directx", "hlsl", ".cgl"),
        ("cgl", "vulkan", "spirv", ".cgl"),
        ("cgl", "wgsl", "wgsl", ".cgl"),
        ("cgl", "gles", "glsl", ".cgl"),
        ("cgl", "opencl", "opencl", ".cgl"),
    ],
)
def test_fuzz_reports_replay_the_right_translator_and_stage(
    source, backend, label, suffix
):
    route = source if backend == "cgl" else f"{source}->{backend}"
    scan = finding(source, route, "minimal" + suffix)
    (issue,) = scan.findings
    assert f"input{suffix} --source-backend {source} --backend {backend}" in issue.body
    assert f"backend:{label}" in issue.labels
    if backend == "cgl":
        assert {"area:frontend", "direction:input"} <= set(issue.labels)
    else:
        assert {"area:codegen", "direction:output", "backend:crossgl"} <= set(
            issue.labels
        )
        assert f"--backends {backend}" in issue.body
        assert "crosstl/translator/codegen" in issue.body
    actions, waiting = engine.plan([scan], [])
    assert len(actions) == 1 and not waiting
    state = engine.applied([], [(actions[0], 1, 1)])
    assert engine.plan([scan], state) == ([], 0)
    assert engine.plan(fuzz.scan({}, {}, "o/r"), state) == ([], 0)


def test_preprocessor_findings_do_not_suggest_translating_json():
    (issue,) = finding(
        "preprocessor", "preprocessor->preprocess", "case.pp.json"
    ).findings
    assert "--importers preprocessor" in issue.body
    assert "crosstl translate" not in issue.body
    assert "translator/preprocessor" in issue.body


def test_an_unknown_route_and_untrusted_filename_cannot_enter_the_command():
    (issue,) = finding("other;echo", "other;echo->wgsl", "a.\nhello").findings
    command = issue.body.split("```bash\n")[1].split("\n```")[0]
    assert (
        command
        == "python -m tests.conformance.fuzz --importers all --seconds 300 --seed 19 --backends wgsl --output fuzz-out"
    )
    assert "crosstl translate" not in issue.body


def test_long_reproducer_points_to_the_right_artifact_without_copying_directory_names():
    (issue,) = finding(
        "vulkan", "vulkan", "../../vulkan-42.spvasm", "a" * (fuzz.SHOWN + 1)
    ).findings
    assert "Only the beginning is shown" in issue.body
    assert "`findings/vulkan-42.spvasm`" in issue.body
    assert "../" not in issue.body


@pytest.mark.parametrize(
    "status,program,direct",
    [
        ("crash|KeyError|crosstl/backend/parser.py:parse", "body", True),
        ("crash|KeyError|crosstl/backend/parser.py:parse", "", False),
        ("crash|KeyError|<external>", "body", False),
        ("timeout", "body", False),
        ("worker-crash", "body", False),
    ],
)
def test_only_a_translator_crash_with_its_reproducer_gets_precedence(
    status, program, direct
):
    signature = "cgl->wgsl|" + status
    summary = {"importers": {"cgl": {"newSignatures": [signature]}}}
    (report,) = fuzz.scan(summary, {signature: program}, "o/r")
    assert report.findings[0].direct_evidence is direct
