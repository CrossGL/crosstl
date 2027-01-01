"""Linking GLSL graphics probes and every GLSL ES and WebGL probe in an OpenGL or OpenGL ES context."""

import json
import subprocess
import sys
import xml.etree.ElementTree as ElementTree
from dataclasses import replace
from pathlib import Path

import pytest

from tools.coverage import chart, execution, issues, linking, publish, report
from tools.coverage.model import Feature, Result

from .execution_cases import SIN

FRAGMENT = Feature(
    "glsl", "function", "dFdx", SIN.signature, crossgl="dFdx", stage="fragment"
)
GEOMETRY = "#version 430 core\nlayout(points) in;\nlayout(points, max_vertices = 1) out;\nvoid main() { EmitVertex(); }\n"
# A geometry shader that declares no input primitive compiles, but no program links it (OpenGL 4.6, section 7.3).
NO_PRIMITIVE = "#version 430 core\nlayout(points, max_vertices = 1) out;\nvoid main() { EmitVertex(); }\n"


def _result(feature=FRAGMENT, sources=("native", "translated"), **changes):
    return Result(feature, "output", "supported", sources=sources, **changes)


def _verdict(native="linked", translated="linked", **extra):
    return {
        "native": {"status": native, "log": "" if native == "linked" else "error: N"},
        "translated": {
            "status": translated,
            "log": "" if translated == "linked" else "error: T\nline two",
        },
        **extra,
    }


@pytest.mark.parametrize(
    ("language", "stage", "linked_as"),
    [
        ("glsl", "fragment", "fragment"),
        ("glsl", "geometry", "geometry"),
        ("glsl", "tessellation-control", "tessellation-control"),
        # A GLSL compute probe runs in the execution step, on the same driver.
        ("glsl", "compute", ""),
        ("glsl", "mesh", ""),
        ("glsl", "ray-generation", ""),
        ("gles", "compute", "compute"),
        ("gles", "geometry", "geometry"),
        # A WebGL kernel probe is a fragment shader (validators.suffix).
        ("webgl", "compute", "fragment"),
        ("webgl", "vertex", "vertex"),
        ("hlsl", "fragment", ""),
    ],
)
def test_each_language_links_the_stages_its_context_has(language, stage, linked_as):
    feature = replace(FRAGMENT, language=language, stage=stage)
    assert linking.stage(_result(feature)) == linked_as
    assert linking.linkable(_result(feature)) is bool(linked_as)
    assert linking.links(feature, language) is bool(linked_as)


def test_a_result_links_only_when_it_is_a_supported_row_result_with_both_sources():
    assert not linking.linkable(replace(_result(), outcome="wrong"))
    assert not linking.linkable(_result(sources=()))
    # A matrix cell's native probe is in another language.
    assert not linking.linkable(_result(into="glsl"))
    vulkan = replace(FRAGMENT, target="vulkan")
    assert not linking.linkable(_result(vulkan))
    assert linking.unlinkable(_result(vulkan)) == (
        "it is GLSL for Vulkan, which OpenGL does not compile"
    )
    mesh = replace(FRAGMENT, stage="mesh")
    assert linking.unlinkable(_result(mesh)) == "llvmpipe's OpenGL has no mesh stage"
    assert linking.unlinkable(_result()) == ""


def test_a_graphics_probe_with_sources_does_not_execute():
    native = "#version 460\nlayout(std430, binding = 0) buffer B0 { float fin[]; };\nvoid main() {}\n"
    assert not execution.executable(_result(sources=(native, native)))
    compute = replace(FRAGMENT, stage="compute")
    assert execution.executable(_result(compute, sources=(native, native)))


def test_a_translation_that_links_where_the_native_probe_links_records_its_context():
    judged = linking._judge(_result(), _verdict(), "opengl-llvmpipe")
    assert (judged.outcome, judged.linked, judged.unrun) == (
        "supported",
        "opengl-llvmpipe",
        "",
    )


@pytest.mark.parametrize(
    ("status", "verb"), [("rejected", linking.DRIVER), ("unlinked", linking.UNLINKED)]
)
def test_a_translation_the_driver_rejects_or_cannot_link_is_wrong(status, verb):
    judged = linking._judge(_result(), _verdict(translated=status), "opengl-llvmpipe")
    assert judged.outcome == "wrong"
    assert judged.linked == "opengl-llvmpipe"
    assert (
        judged.detail
        == f"on opengl-llvmpipe, the translation {verb}\nerror: T\nline two"
    )
    assert linking.found(judged.detail)
    assert not execution.found(judged.detail)
    assert not linking.found(
        f"on vulkan-lavapipe, the translation {execution.DIVERGED}"
    )


def test_a_native_probe_that_does_not_link_leaves_the_result_unlinked():
    judged = linking._judge(
        _result(), _verdict(native="unlinked", translated="rejected"), "opengl-llvmpipe"
    )
    assert (judged.outcome, judged.linked) == ("supported", "")
    assert (
        judged.unrun == "on opengl-llvmpipe, its native probe does not link\nerror: N"
    )


def test_a_translation_compiled_below_its_version_that_fails_keeps_its_result():
    verdict = _verdict(translated="rejected", lowered=True)
    judged = linking._judge(_result(), verdict, "opengl-llvmpipe")
    assert (judged.outcome, judged.linked) == ("supported", "")
    assert judged.unrun.startswith(
        "on opengl-llvmpipe, the driver compiles the translation only at a lower version"
    )


def test_a_probe_the_driver_stopped_on_says_so():
    judged = linking._judge(_result(), None, "opengles-llvmpipe")
    assert judged.unrun == "on opengles-llvmpipe, the driver stopped while linking it"


def test_glsl_460_links_as_450_and_a_lowered_translation_is_marked(
    monkeypatch, tmp_path
):
    seen = []

    def chunk(api, jobs, root):
        seen.extend(jobs)
        return {job["id"]: _verdict() for job in jobs}, f"{api}-llvmpipe"

    monkeypatch.setattr(linking, "_link_chunk", chunk)
    result = _result(sources=("#version 460\nvoid main() {}\n", GEOMETRY))
    later = _result(sources=(GEOMETRY, "#version 460\nvoid main() {}\n"))
    verdicts, context = linking._link_all(
        "opengl", [(0, result), (1, later)], tmp_path / "a", 2
    )
    assert context == "opengl-llvmpipe" and set(verdicts) == {0, 1}
    jobs = {job["id"]: job for job in seen}
    assert jobs[0]["sources"][0].startswith("#version 450 core\n")
    assert (jobs[0]["lowered"], jobs[1]["lowered"]) == (False, True)
    assert jobs[0]["stage"] == "fragment"


def test_run_links_each_api_once_and_names_the_languages_without_a_context(monkeypatch):
    def link_all(api, items, root, workers):
        if api == "opengles":
            return {}, ""
        return {index: _verdict() for index, _ in items}, "opengl-llvmpipe"

    monkeypatch.setattr(linking, "_link_all", link_all)
    gles = replace(FRAGMENT, language="gles")
    mesh = replace(FRAGMENT, stage="mesh")
    results = [
        _result(),
        _result(gles),
        Result(mesh, "output", "supported"),
        Result(SIN, "output", "supported"),
    ]
    linked, contexts, unlinked = linking.run(results)
    assert contexts == ["opengl-llvmpipe"] and unlinked == ["gles"]
    assert [r.linked for r in linked] == ["opengl-llvmpipe", "", "", ""]
    assert linked[2].unrun == "llvmpipe's OpenGL has no mesh stage"
    assert linked[3] == results[3]


def test_link_worker_starts_without_loading_the_execution_backends():
    # Check a fresh interpreter, since the test runner also prepares jobs.
    program = """
import sys
from tools.coverage import linking

print('tools.coverage.execution' in sys.modules)
print(linking.prepared('glsl', 'fragment', '#version 460 core'))
"""
    process = subprocess.run(
        [sys.executable, "-c", program],
        cwd=Path(linking.__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        check=True,
    )
    assert process.stdout.splitlines() == ["False", "#version 450 core"]


def test_a_worker_that_stops_loses_only_the_probe_it_was_linking(monkeypatch, tmp_path):
    calls = []

    def fake_run(command, **_):
        request, answers = (json.loads(open(command[-2]).read()), command[-1])
        calls.append([job["id"] for job in request["jobs"]])
        with open(answers, "w") as out:
            out.write(json.dumps({"context": "opengl-llvmpipe"}) + "\n")
            for job in request["jobs"]:
                # The driver crashes on job 2 the first time it sees it.
                if job["id"] == 2:
                    return subprocess.CompletedProcess(command, -11)
                out.write(json.dumps({"id": job["id"], **_verdict()}) + "\n")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(linking.subprocess, "run", fake_run)
    jobs = [{"id": n, "stage": "fragment", "sources": ["", ""]} for n in range(1, 5)]
    verdicts, context = linking._link_chunk("opengl", jobs, tmp_path / "c")
    assert context == "opengl-llvmpipe"
    assert sorted(verdicts) == [1, 3, 4]
    assert calls == [[1, 2, 3, 4], [3, 4]]


def test_a_worker_without_a_context_links_nothing(monkeypatch, tmp_path):
    monkeypatch.setattr(
        linking.subprocess,
        "run",
        lambda command, **_: subprocess.CompletedProcess(command, 1),
    )
    jobs = [{"id": 1, "stage": "fragment", "sources": ["", ""]}]
    assert linking._link_chunk("opengles", jobs, tmp_path / "c") == ({}, "")


def test_rows_count_their_linked_probes_and_publish_them():
    gles = Feature("gles", "function", "sin", SIN.signature, crossgl="sin")
    glsl = replace(FRAGMENT, name="dFdy")
    results = [
        _result(gles, linked="opengles-llvmpipe"),
        _result(glsl, linked="opengl-llvmpipe"),
        _result(
            replace(FRAGMENT, name="sin", stage="compute"), runtime="opengl-llvmpipe"
        ),
    ]
    data = report.build(results, ["gles", "glsl"], ["output"], execute=True)
    rows = {b["language"]: b for b in data["backends"] if b["direction"] == "output"}
    assert rows["gles"]["executes"]
    assert (rows["gles"]["executed"], rows["gles"]["linked"]) == (0, 1)
    assert rows["gles"]["linker"] == "opengles-llvmpipe"
    assert (rows["glsl"]["executed"], rows["glsl"]["linked"]) == (1, 1)
    linked = [f for f in rows["glsl"]["features"] if f["name"] == "dFdy"]
    assert linked[0]["linked"] == "opengl-llvmpipe"
    text = publish.markdown(data)
    assert (
        "| GLSL ES | output | 100.0 % | 1 | 0 | 0 | 0 | 0; 1 linked in opengles-llvmpipe |"
        in text
    )
    assert (
        "| 2 | 0 | 0 | 0 | 1 on opengl-llvmpipe; 1 linked in opengl-llvmpipe |" in text
    )
    svg = ElementTree.fromstring(chart.render(data))
    texts = [t.text for t in svg.iter("{http://www.w3.org/2000/svg}text")]
    assert "0 executed, 1 linked" in texts and "1 executed, 1 linked" in texts
    # Measured with --execute, a row that links records that none linked; without it, nothing.
    none = report.build([_result(gles)], ["gles"], ["output"], execute=True)
    assert none["backends"][0]["linked"] == 0 and "linker" not in none["backends"][0]
    plain = report.build([_result(gles)], ["gles"], ["output"])
    assert "linked" not in plain["backends"][0]
    assert "| 1 | 0 | 0 | 0 | not run |" in publish.markdown(plain)


def test_a_link_bug_is_reproduced_with_execute():
    detail = f"on opengl-llvmpipe, the translation {linking.UNLINKED}\nerror: x"
    feature = {
        "name": "EmitVertex",
        "category": "function",
        "outcome": "wrong",
        "detail": detail,
    }
    row = {
        "language": "glsl",
        "direction": "output",
        "offered": True,
        "score": 0.0,
        "counts": {"supported": 0, "refused": 0, "wrong": 1, "untested": 0},
        "features": [feature],
    }
    body = issues.bug_body(row, "cause", [feature], "CrossGL/crosstl")
    assert "cannot link it, where it links the native GLSL probe" in body
    assert "--feature EmitVertex --execute --keep probes" in body


def _context(api):
    """Whether an EGL context of ``api`` can be made on this host."""
    probe = (
        "import sys\nfrom tools.coverage import linking\n"
        f"linking._Context({api!r}, *linking._api_version({api!r}))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        env={"LIBGL_ALWAYS_SOFTWARE": "1", **__import__("os").environ},
        timeout=60,
        check=False,
    )
    return done.returncode == 0


@pytest.mark.parametrize(
    ("api", "language", "version"),
    [("opengl", "glsl", "#version 430 core"), ("opengles", "gles", "#version 320 es")],
)
def test_the_driver_links_a_geometry_shader_only_with_its_input_primitive(
    api, language, version
):
    if not _context(api):
        pytest.skip(f"EGL makes no {api} context here")
    feature = replace(FRAGMENT, language=language, stage="geometry")
    good = GEOMETRY.replace("#version 430 core", version)
    bad = NO_PRIMITIVE.replace("#version 430 core", version)
    results = [
        _result(feature, sources=(good, good)),
        _result(feature, sources=(good, bad)),
    ]
    linked, contexts, unlinked = linking.run(results, workers=1)
    assert contexts == [f"{api}-llvmpipe"] and not unlinked
    assert linked[0].outcome == "supported" and linked[0].linked == contexts[0]
    assert linked[1].outcome == "wrong"
    assert linked[1].detail.startswith(
        f"on {api}-llvmpipe, the translation does not link\n"
    )
    assert "primitive" in linked[1].detail
