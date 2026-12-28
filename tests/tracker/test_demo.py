"""The demo tracker only decides about artifacts a named native command checked."""

import json

import pytest

from tools.tracker import __main__ as cli
from tools.tracker import artifacts, engine
from tools.tracker.model import items_of
from tools.tracker.sources import demo

REVISION = "a" * 40
CASE = "glslang-push-constant-vertex"
GLSL = "crosstl-out/opengl/spv.pushConstant.glsl"
METAL = "crosstl-out/metal/spv.pushConstant.metal"
PROFILE = "linux-opengl"


@pytest.fixture(autouse=True)
def current(monkeypatch):
    monkeypatch.setenv("GITHUB_SHA", REVISION)


def write(
    folder, profile=PROFILE, *, case=CASE, path=GLSL, status="rejected", detail=""
):
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "commit.txt").write_text(REVISION + "\n")
    runner, target, _ = demo.PROFILES[profile]
    root = folder / f"open-source-porting-demo-reports-{runner}"
    report = root / profile / f"{case}-native.json"
    report.parent.mkdir(exist_ok=True, parents=True)
    report.write_text(
        json.dumps(
            [{"target": target, "path": path, "outcome": status, "detail": detail}]
        )
    )
    return root / runner


def scans(folder):
    return demo.scan(folder, "owner/repo")


def test_group_one_report_per_target_and_require_every_affected_case(tmp_path):
    write(tmp_path, detail="native check failed")
    other = "raylib-base-fragment"
    shader = next((demo.CASES / other / "crosstl-out/opengl").glob("*.glsl"))
    name = shader.relative_to(demo.CASES / other).as_posix()
    write(tmp_path, case=other, path=name, status="missing")
    first = scans(tmp_path)
    (create,) = engine.plan(first, [])[0]
    assert create.key == "demo/opengl"
    assert "--target opengl --run-toolchains" in create.body
    assert "native check failed" in create.body and "priority:high" in create.labels
    assert len(items_of(create.body)) == 2
    existing = engine.applied([], [(create, 123, 1)])
    assert engine.plan(first, existing) == ([], 0)
    partial = tmp_path / "partial"
    write(partial, status="checked")
    assert engine.plan(scans(partial), existing) == ([], 0)
    write(partial, case=other, path=name, status="checked")
    (close,) = engine.plan(scans(partial), existing)[0]
    assert close.kind == "close"


def test_availability_cannot_pass_as_metal_output_compilation(tmp_path):
    meta = write(tmp_path, "macos-metal", path=METAL, status="available")
    assert scans(tmp_path) == []
    meta.mkdir()
    log = meta / "metal-references.tsv"
    shader = (demo.CASES / CASE / METAL).as_posix()
    log.write_text(f"rejected\t{shader}\n")
    (create,) = engine.plan(scans(tmp_path), [])[0]
    assert create.key == "demo/metal" and "xcrun -sdk macosx metal -c" in create.body
    existing = engine.applied([], [(create, 1, 1)])
    for unknown in (
        "",
        "checked\tother.metal\n",
        f"checked\t{shader}\nrejected\t{shader}\n",
    ):
        log.write_text(unknown)
        assert engine.plan(scans(tmp_path), existing) == ([], 0)
    log.write_text(f"checked\t{shader}\n")
    assert engine.plan(scans(tmp_path), existing)[0][0].kind == "close"


def test_only_unchanged_inputs_allow_an_earlier_demo_revision(tmp_path, monkeypatch):
    meta = write(tmp_path)
    monkeypatch.setenv("GITHUB_SHA", "b" * 40)
    monkeypatch.setattr(
        demo, "_inputs", lambda: ["compiler", "project", "workflow", "dependencies"]
    )
    assert scans(tmp_path) == []
    meta.mkdir()
    pin = meta / "native-inputs.txt"
    pin.write_text("compiler\nproject\nworkflow\ndependencies\n")
    (create,) = engine.plan(scans(tmp_path), [])[0]
    existing = engine.applied([], [(create, 1, 1)])
    pin.write_text("changed\nproject\nworkflow\ndependencies\n")
    assert scans(tmp_path) == []
    write(tmp_path, status="checked")
    assert engine.plan(scans(tmp_path), existing) == ([], 0)


@pytest.mark.parametrize(
    "path",
    ["../escape", GLSL + "/../../other", "/outside", "crosstl-out/opengl/$(cmd)"],
)
def test_malformed_results_do_not_hide_independent_platforms(tmp_path, path, capsys):
    write(tmp_path, path=path)
    write(tmp_path, "macos-metal", path=METAL, status="missing")
    (scan,) = scans(tmp_path)
    assert [f.key for f in scan.findings] == ["demo/metal"]
    assert "::warning::" in capsys.readouterr().out


def test_collection_uses_only_completed_main_push_or_manual_demo_reports(
    tmp_path, capsys
):
    events = []

    class Replay:
        def completed_runs(self, workflow, event, count):
            assert workflow == "demo.yml"
            events.append(event)
            return (
                [{"id": 99, "head_sha": REVISION, "conclusion": "failure"}]
                if event == "push"
                else []
            )

        def download(self, run, pattern, folder):
            assert run == 99 and pattern == "open-source-porting-demo-reports-*"
            write(folder)
            return True

    source = next(item for item in artifacts.SOURCES if item.name == "demo")
    artifacts.newest(source, Replay(), tmp_path)
    assert events == ["push", "workflow_dispatch"]
    assert cli.main(["file", "--demo", str(tmp_path / "demo"), "--show", "demo/"]) == 0
    output = capsys.readouterr().out
    assert "demo/opengl" in output and "::warning::" not in output


def test_project_errors_group_across_cases_without_resolving_native_reports(tmp_path):
    profile = "ubuntu-latest/artifacts"
    problem = "CrossGL parsing: invalid generated shader"

    def result(folder, case, status):
        write(
            folder,
            profile,
            case=case,
            path="crosstl.toml",
            status=status,
            detail=problem if status == "rejected" else "",
        )

    other = "directx-shader-compiler-neg1"
    result(tmp_path, CASE, "rejected")
    result(tmp_path, other, "rejected")
    write(tmp_path)
    initial, _ = engine.plan(scans(tmp_path), [])
    assert {a.key for a in initial} == {"demo/opengl", "demo/project"}
    project = next(a for a in initial if a.key == "demo/project")
    assert len(items_of(project.body)) == 2
    assert problem in project.body
    assert f"run_demo.py --check --case {other}" in project.body
    assert "--target" not in project.body
    existing = engine.applied([], [(a, n, n) for n, a in enumerate(initial, 1)])
    assert engine.plan(scans(tmp_path), existing) == ([], 0)
    partial = tmp_path / "partial"
    result(partial, CASE, "checked")
    assert engine.plan(scans(partial), existing) == ([], 0)
    result(partial, other, "checked")
    (close,) = engine.plan(scans(partial), existing)[0]
    assert (close.kind, close.key) == ("close", "demo/project")


def test_project_only_upload_uses_own_revision_and_complete_evidence(
    tmp_path, monkeypatch
):
    profile = "ubuntu-latest/artifacts"

    class Replay:
        def completed_runs(self, workflow, event, count):
            return (
                [{"id": 1, "head_sha": REVISION, "conclusion": "failure"}]
                if event == "push"
                else []
            )

        def download(self, run, pattern, folder):
            meta = write(
                folder, profile, path="crosstl.toml", detail="Translation: exit 1"
            )
            (meta / "native-inputs.txt").write_text("expected\n")
            return True

    source = next(s for s in artifacts.SOURCES if s.name == "demo")
    artifacts.newest(source, Replay(), tmp_path)
    folder = tmp_path / "demo"
    monkeypatch.setenv("GITHUB_SHA", "b" * 40)
    monkeypatch.setattr(demo, "_inputs", lambda: ["changed"])
    assert scans(folder) == []
    monkeypatch.setattr(demo, "_inputs", lambda: ["expected"])
    (create,) = engine.plan(scans(folder), [])[0]
    assert create.key == "demo/project"
    existing = engine.applied([], [(create, 1, 1)])
    write(folder, profile, path=GLSL, status="checked")
    assert engine.plan(scans(folder), existing) == ([], 0)
