"""Keep old weekly fuzz artifacts from reopening a crash already fixed on main."""

import json
from types import SimpleNamespace

import pytest

from tools.tracker import __main__ as cli
from tools.tracker import engine
from tools.tracker.model import Issue


def campaign(folder):
    folder.mkdir(parents=True, exist_ok=True)
    signature = "opencl|crash|IndexError|crosstl/backend/OpenCL/OpenCLParser.py:parse"
    summary = {
        "new": {signature: "case.cl"},
        "importers": {"opencl": {"newSignatures": [signature]}},
    }
    (folder / "summary.json").write_text(json.dumps(summary))
    (folder / "findings").mkdir()
    (folder / "findings/case.cl").write_text("kernel void trigger(")


def scans(folder, *, partial=False):
    args = SimpleNamespace(
        repository="o/r",
        coverage=None,
        corpus=None,
        conformance=False,
        demo=None,
        fuzz=folder,
        runs=False,
        allow_partial=partial,
    )
    return cli._scans(args, None)


@pytest.mark.parametrize("nested", [False, True])
def test_an_earlier_campaign_cannot_reopen_a_fixed_crash(tmp_path, nested):
    campaign(tmp_path / "fuzz-findings" if nested else tmp_path)
    revision = tmp_path / "commit.txt"
    revision.write_text("before\n")
    (scan,) = scans(tmp_path)
    (found,) = scan.findings
    assert "kernel void trigger(" in found.body
    assert scan.commit == "before"
    closed = Issue(27, found.key, "closed", found.title, found.body, reason="completed")
    github = SimpleNamespace(
        managed=lambda: [closed],
        closing_commit=lambda number: "fix",
        contains=lambda head, commit: (head, commit) == ("after", "fix"),
    )
    assert not engine.reconcile([scan], github)
    revision.write_text("after\n")
    (action,) = engine.reconcile(scans(tmp_path), github)
    assert (action.kind, action.number) == ("reopen", 27)


def test_local_campaigns_need_one_report_and_no_revision(tmp_path, capsys):
    campaign(tmp_path / "first")
    (scan,) = scans(tmp_path / "first")
    assert scan.findings and scan.commit == ""
    campaign(tmp_path / "second")
    with pytest.raises(ValueError, match="one fuzz campaign"):
        scans(tmp_path)
    assert scans(tmp_path, partial=True) == []
    assert "::warning::Skipped fuzz measurements" in capsys.readouterr().out
