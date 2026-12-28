"""Historical samples can only confirm a matching crash, never settle another issue."""

import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tools.tracker import engine, replay_fuzz
from tools.tracker.sources import fuzz

OLD = "1" * 40
HEAD = "2" * 40
A = "vulkan|crash|IndexError|crosstl/backend/SPIRV/VulkanParser.py:parse"
B = "vulkan|crash|IndexError|crosstl/backend/SPIRV/vertex_block_names.py:parse"


def sample(folder, importer, text, extension):
    digest = hashlib.sha256(text.encode()).hexdigest()[:12]
    name = f"{importer}-{digest}{extension}"
    path = folder / "findings" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode())
    return name


@pytest.fixture
def campaign(tmp_path):
    folder = tmp_path / "fuzz-findings"
    first = sample(folder, "vulkan", "OpVariable", ".spvasm")
    second = sample(folder, "vulkan", "OpName", ".spvasm")
    data = {
        "new": {A: first, B: second},
        "importers": {"vulkan": {"newSignatures": [A, B]}},
    }
    (folder / "summary.json").write_text(json.dumps(data))
    (tmp_path / "commit.txt").write_text(OLD)
    return folder


def test_replay_carries_only_a_matching_signature_and_keeps_originals(
    campaign, monkeypatch
):
    def run(job, packages):
        assert job["backend"] == "cgl" and job["extension"] == ".spvasm"
        if job["source"] == "OpVariable":
            return {"status": "crash", "signature": A}
        return {"status": "crash", "signature": "different"}

    monkeypatch.setattr(replay_fuzz, "isolated", run)
    root = campaign.parent
    replay_fuzz.verify(root, HEAD, root)
    summary, programs = fuzz.read(campaign)
    assert list(summary["new"]) == [A]
    assert programs == {A: "OpVariable"}
    assert set(json.loads((campaign / "campaign.json").read_text())["new"]) == {A, B}
    assert (root / "campaign-commit.txt").read_text() == OLD
    assert (root / "commit.txt").read_text().strip() == HEAD
    replay_fuzz.verify(root, HEAD, root)
    assert fuzz.read(campaign) == (summary, programs)


@pytest.mark.parametrize("status", ["accepted", "refused", "timeout", "worker-crash"])
def test_inconclusive_replay_cannot_create_or_close(campaign, monkeypatch, status):
    def run(job, packages):
        if status == "timeout":
            raise subprocess.TimeoutExpired("worker", 60)
        return {"status": status}

    monkeypatch.setattr(replay_fuzz, "isolated", run)
    before = fuzz.scan(*fuzz.read(campaign), "o/r")
    opened = engine.plan(before, [])[0]
    issues = engine.applied([], [(a, i, i) for i, a in enumerate(opened, 1)])
    assert len(issues) == 2
    replay_fuzz.verify(campaign.parent, HEAD, campaign.parent)
    after = fuzz.scan(*fuzz.read(campaign), "o/r")
    assert not after[0].findings
    assert engine.plan(after, issues) == ([], 0)


def test_an_absent_or_modified_reproducer_cannot_reach_a_worker(campaign, monkeypatch):
    def unexpected(*args):
        pytest.fail("Invalid samples must not run")

    monkeypatch.setattr(replay_fuzz, "isolated", unexpected)
    names = json.loads((campaign / "summary.json").read_text())["new"]
    (campaign / "findings" / names[A]).unlink()
    (campaign / "findings" / names[B]).write_text("something else")
    replay_fuzz.verify(campaign.parent, HEAD, campaign.parent)
    assert not fuzz.read(campaign)[1]


def test_replay_uses_the_original_crossgl_target_and_preprocessor(tmp_path):
    output = "cgl->wgsl|crash|IndexError|crosstl/translator/example.py:emit"
    preprocess = "preprocessor->preprocess|crash|KeyError|<external>"
    importers = {
        "cgl": {"newSignatures": [output]},
        "preprocessor": {"newSignatures": [preprocess]},
    }
    name = sample(tmp_path, "cgl", "shader broken", ".cgl")
    job = replay_fuzz._job(tmp_path, output, name, importers)
    assert (job["importer"], job["backend"]) == ("cgl", "wgsl")
    unit = {"headers": {}, "main": "x", "dialect": "hlsl"}
    name = sample(tmp_path, "preprocessor", json.dumps(unit), ".pp.json")
    job = replay_fuzz._job(tmp_path, preprocess, name, importers)
    assert job["kind"] == "preprocess" and job["unit"] == unit


def test_an_unsafe_path_cannot_supply_an_input(campaign):
    summary = json.loads((campaign / "summary.json").read_text())
    name = summary["new"][A]
    for path in (f"../{name}", str(campaign / "findings" / name)):
        with pytest.raises(ValueError, match="Invalid reproducer name"):
            replay_fuzz._job(campaign, A, path, summary["importers"])
    original = campaign / "findings" / name
    other = campaign.parent / "outside"
    original.rename(other)
    try:
        original.symlink_to(other)
    except OSError:
        pytest.skip("Symlinks unavailable")
    with pytest.raises(ValueError, match="unsafe"):
        replay_fuzz._job(campaign, A, name, summary["importers"])


def test_missing_or_ambiguous_reports_are_never_used(tmp_path):
    (tmp_path / "commit.txt").write_text(OLD)
    with pytest.raises(ValueError):
        replay_fuzz.verify(tmp_path, HEAD, tmp_path)
    for name in ("one", "two"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "summary.json").write_text("{}")
    with pytest.raises(ValueError):
        replay_fuzz.verify(tmp_path, HEAD, tmp_path)


def test_worker_has_no_credentials_network_or_artifact_mount(tmp_path, monkeypatch):
    data = {"source": "OpName", "backend": "cgl"}
    monkeypatch.setenv("GH_TOKEN", "not-for-the-worker")

    def run(command, **options):
        assert "--network=none" in command and "--read-only" in command
        volumes = [arg for arg in command if arg.startswith("--volume=")]
        assert len(volumes) == 3
        assert all(mount.endswith(":ro") for mount in volumes)
        assert all("findings" not in mount for mount in volumes)
        assert set(options["env"]) == {"HOME", "PATH"}
        assert options["timeout"] <= 60
        assert json.loads(options["input"]) == data
        return SimpleNamespace(stdout='{"ready": true}\n{"status": "refused"}\n')

    monkeypatch.setattr(subprocess, "run", run)
    assert replay_fuzz.isolated(data, tmp_path) == {"status": "refused"}


def test_only_the_read_only_collector_replays_before_upload():
    root = Path(__file__).resolve().parents[2]
    workflow = root / ".github/workflows/issue-tracker.yml"
    jobs = yaml.safe_load(workflow.read_text())["jobs"]
    collector = jobs["measurements"]
    assert set(collector["permissions"].values()) == {"read"}
    steps = collector["steps"]
    replay, upload = steps[-2:]
    assert "tools.tracker.replay_fuzz" in replay["run"]
    assert "env" not in replay and "GH_TOKEN" not in replay["run"]
    assert "unverified-fuzz" in replay["run"]
    assert upload["uses"].startswith("actions/upload-artifact@")
    assert "replay_fuzz" not in str(jobs["track"])
