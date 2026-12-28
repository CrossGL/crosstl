"""Guards for the scope and ownership of the pinned hooks in the Lint workflow."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _hooks():
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text())
    for repo in config["repos"]:
        for hook in repo["hooks"]:
            yield repo["repo"], hook


def _hook_step():
    workflow = yaml.safe_load((ROOT / ".github/workflows/lint.yml").read_text())
    steps = workflow["jobs"]["hooks"]["steps"]
    return next(step for step in steps if step.get("name") == "Run the pinned hooks")


def test_lint_runs_every_hook_but_the_local_test_hooks():
    # The local hooks run test files that the test workflows run; every other hook runs, black included.
    local = {
        hook["id"]
        for repo, hook in _hooks()
        if repo == "local" and hook.get("stages") != ["manual"]
    }
    assert local
    assert set(_hook_step()["env"]["SKIP"].split(",")) == local


def test_shared_workers_skip_every_automatic_hook():
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text())
    assert config["ci"]["autofix_prs"] is False
    assert set(config["ci"]["skip"]) == {
        hook["id"] for _, hook in _hooks() if hook.get("stages") != ["manual"]
    }


def test_lint_allows_full_runs_without_write_access():
    workflow = yaml.safe_load((ROOT / ".github/workflows/lint.yml").read_text())
    events = workflow[True]  # YAML 1.1 reads the key "on" as True.
    assert events["schedule"] and "workflow_dispatch" in events
    assert workflow["permissions"] == {"contents": "read"}


@pytest.mark.skipif(
    os.name == "nt" or not shutil.which("bash"), reason="Linux workflow step"
)
@pytest.mark.parametrize(
    "event, paths, expected",
    [
        ("pull_request", "source.py", "--from-ref HEAD^1 --to-ref HEAD"),
        ("merge_group", "source.py", "--from-ref HEAD^1 --to-ref HEAD"),
        (
            "pull_request",
            "other/.pre-commit-config.yaml",
            "--from-ref HEAD^1 --to-ref HEAD",
        ),
        ("pull_request", "file with spaces\0.pre-commit-config.yaml", "--all-files"),
        ("merge_group", ".pre-commit-config.yaml", "--all-files"),
        ("schedule", None, "--all-files"),
        ("workflow_dispatch", None, "--all-files"),
        ("pull_request", "", ""),
    ],
)
def test_lint_scope(tmp_path, event, paths, expected):
    # Feed the step Git's NUL-delimited paths without installing hooks. A full
    # audit needs no parent commit, so any call to git there must fail.
    step = _hook_step()
    setup = """
        git() {
          [ "$GITHUB_EVENT_NAME" = pull_request ] || [ "$GITHUB_EVENT_NAME" = merge_group ] || return 1
          [ "$*" = 'diff --name-only --diff-filter=d -z HEAD^1 HEAD' ] || return 1
          cat paths
        }
        python() { :; }
        pre-commit() { echo "$@"; }
    """
    (tmp_path / "paths").write_bytes((paths + "\0" if paths else "").encode())
    result = subprocess.run(
        ["bash", "-c", setup + step["run"]],
        cwd=tmp_path,
        env=dict(os.environ, GITHUB_EVENT_NAME=event, RUNNER_TEMP=str(tmp_path)),
        text=True,
        capture_output=True,
        check=True,
    )
    assert result.stdout.strip() == (
        f"run {expected} --show-diff-on-failure --color=always"
        if expected
        else "No files changed."
    )


def test_one_pass_of_the_hooks_leaves_nothing_for_a_second_pass():
    # pyupgrade can leave a typing import unused; autoflake removes it before isort and black lay out the rest.
    order = [hook["id"] for _, hook in _hooks()]
    assert (
        order.index("pyupgrade")
        < order.index("autoflake")
        < order.index("isort")
        < order.index("black")
    )
