"""A deterministic translation may still fail to compile. Resolve only on the exact source pair."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.conformance import fixture_compilers as checks
from tests.conformance import opencl, validators
from tests.conformance.process import CommandResult
from tools.tracker import __main__ as cli
from tools.tracker import engine, fixtures
from tools.tracker.model import items_of
from tools.tracker.sources import fixture_compilers as tracker

COMMIT = "3" * 40
A, B = checks.INPUTS


@pytest.fixture
def measure(tmp_path, monkeypatch):
    import crosstl

    fixtures.harness.source_extensions()
    monkeypatch.setenv("GITHUB_SHA", COMMIT)
    monkeypatch.setattr(
        fixtures.harness, "discover_inputs", lambda: list(checks.INPUTS)
    )
    monkeypatch.setattr(
        validators, "tool", lambda _: SimpleNamespace(available=True, command=("dxc",))
    )

    def record(failures=(), *, missing=False):
        root = tmp_path / str(len(list(tmp_path.iterdir())))
        out = root / "conformance-ci-opencl/fixtures"
        seeds = root / "conformance-ci-determinism"
        seeds.mkdir(parents=True)
        (root / "commit.txt").write_text(COMMIT)

        def translate(source, backend):
            assert source in checks.INPUTS and backend == "opencl"
            name = checks.INPUTS[source]
            return f"kernel void {name}() {{ {'bad;' if source in failures else ''} }}"

        def run(command, *, input=None, **kwargs):
            cmd = tuple(map(str, command))
            if "-Fo" in cmd:
                Path(cmd[cmd.index("-Fo") + 1]).write_bytes(b"DXBC" + bytes(range(16)))
            if "-G" in cmd:
                Path(cmd[-1]).write_bytes(b"\x03\x02\x23\x07" + bytes(16))
            if input:
                assert "__local const int" in input
                if missing:
                    return CommandResult(cmd, "unavailable", None, "no compiler")
            elif cmd[0] == "clang-18" and "bad;" in Path(cmd[-1]).read_text():
                return CommandResult(
                    cmd, "rejected", 1, f"{cmd[-1]}:1:8: error: bad address space"
                )
            return CommandResult(cmd, "accepted", 0, "")

        monkeypatch.setattr(crosstl, "translate", translate)
        for module in (checks, validators, opencl):
            monkeypatch.setattr(module, "run", run)
        assert checks.main([str(out)]) == int(missing)
        programs, results = {}, {}
        for source in checks.INPUTS:
            programs[source] = {
                **fixtures.harness.fixture_metadata(
                    fixtures.harness.REPOSITORY, source
                ),
                "targets": {"opencl": [7, 8, 9]},
            }
            results[source + "\topencl"] = fixtures.harness.translate_result(
                source, "opencl"
            )
        (seeds / "determinism.json").write_text(
            json.dumps(dict.fromkeys(fixtures.MAIN_SEEDS, results))
        )
        (seeds / "translation-times.json").write_text(
            json.dumps({"seeds": fixtures.MAIN_SEEDS, "programs": programs})
        )
        return root

    return record


def scans(root, *, checkout=COMMIT):
    return tracker.scan(
        root, root / "conformance-ci-determinism", "o/r", COMMIT, checkout=checkout
    )


def opened(root):
    (action,), deferred = engine.plan(scans(root), [])
    assert not deferred and action.kind == "create" and action.key == tracker.KEY
    return engine.applied([], [(action, 11, 11)])


def test_two_sdk_rejections_share_a_report_and_recover_independently(measure):
    red = measure((A, B))
    issues = opened(red)
    body = issues[0].body
    assert len(items_of(body)) == 2 and A in body and B in body
    assert body.count("shader.cl:1:8: error: bad address space") == 2
    assert (
        "compiler checks only" in body and "tests.conformance.fixture_compilers" in body
    )
    assert "DXC" in body and "spirv-val" in body and str(red) not in body
    assert engine.plan(scans(measure((A, B))), issues) == ([], 0)

    (edit,), _ = engine.plan(scans(measure((B,))), issues)
    assert edit.kind == "edit" and A not in edit.body and B in edit.body
    assert len(items_of(edit.body)) == 1 and items_of(edit.body) < items_of(body)
    assert engine.plan(scans(measure(missing=True)), issues) == ([], 0)
    green = measure()
    assert engine.plan(scans(green, checkout="5" * 40), issues) == ([], 0)
    (close,), _ = engine.plan(scans(green), issues)
    assert close.kind == "close" and close.number == 11


@pytest.mark.parametrize(
    "damage",
    [
        "missing",
        "duplicate",
        "other-case",
        "input",
        "output",
        "control",
        "native-command",
        "native-status",
        "target-command",
        "unavailable",
        "timeout",
        "log",
        "binary",
        "shader",
        "seeds",
    ],
)
def test_incomplete_or_unrelated_evidence_cannot_open_or_close(measure, damage):
    issues = opened(measure((A,)))
    for failures in ((A,), ()):
        root = measure(failures)
        report = next(root.rglob(checks.REPORT))
        data = json.loads(report.read_text())
        row = data["checks"][0]
        if damage == "missing":
            data["checks"].pop(0)
        elif damage == "duplicate":
            data["checks"].append(row)
        elif damage == "other-case":
            row["source"] = B
        elif damage == "input":
            row["sourceSHA256"] = "a" * 64
        elif damage == "output":
            row["artifactSHA256"] = "b" * 64
        elif damage == "control":
            row["validation"][0]["sourceSHA256"] = "c" * 64
        elif damage == "native-command":
            row["reference"][0]["command"][1] = B
        elif damage == "native-status":
            row["reference"][-1]["returncode"] = 1
        elif damage == "target-command":
            row["validation"][-1]["command"][5] = "spir"
        elif damage in ("unavailable", "timeout"):
            row["validation"][-1]["status"] = damage
        elif damage == "log":
            row["validation"][-1]["log"] = "other.cl:1:8: error: wrong file"
        elif damage == "binary":
            next(root.rglob("source.dxil")).unlink()
        elif damage == "shader":
            (report.parent / "sdk-reduce-hlsl/opencl/translated/shader.cl").write_text(
                "different"
            )
        elif damage == "seeds":
            path = next(root.rglob("determinism.json"))
            results = json.loads(path.read_text())
            results["1"][A + "\topencl"] = "ok " + "f" * 64
            path.write_text(json.dumps(results))
        report.write_text(json.dumps(data))
        assert engine.plan(scans(root), issues) == ([], 0)
        assert engine.plan(scans(root), []) == ([], 0)


def test_collector_keeps_valid_sibling_and_rejects_mixed_or_stale_reports(
    measure, monkeypatch
):
    root = measure((A, B))
    monkeypatch.setattr(cli.conformance, "SCOREBOARDS", root / "empty")
    args = SimpleNamespace(conformance=root, repository="o/r", allow_partial=True)

    def findings():
        return [
            f
            for scan in cli._conformance(args)
            for f in scan.findings
            if f.key == tracker.KEY
        ]

    issues = opened(root)
    report = next(root.rglob(checks.REPORT))
    data = json.loads(report.read_text())
    data["checks"].pop()
    report.write_text(json.dumps(data))
    (finding,) = findings()
    assert A in finding.body and B not in finding.body
    assert len(items_of(finding.body)) == 1
    (partial,), _ = engine.plan(scans(root), issues)
    assert partial.kind == "edit" and items_of(partial.body) == items_of(issues[0].body)
    assert B in partial.body and "earlier failures still need a result" in partial.body
    assert engine.plan(scans(root), engine.applied(issues, [(partial, 11, 11)])) == (
        [],
        0,
    )
    (root / "commit.txt").write_text("f" * 40)
    assert not findings()
    (root / "commit.txt").write_text(COMMIT)
    other = root / checks.REPORT
    other.write_text(report.read_text())
    assert not findings()
    other.unlink()
    report.unlink()
    assert not findings()


def test_missing_checked_in_input_neither_files_nor_resolves(measure, monkeypatch):
    root = measure((B,))
    issues = opened(root)
    fixed = measure()
    monkeypatch.setattr(fixtures.harness, "discover_inputs", lambda: [A])
    assert engine.plan(scans(root), []) == ([], 0)
    assert engine.plan(scans(fixed), issues) == ([], 0)
