"""Exercise the publication workflow against a local coverage branch, including concurrent updates."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

from tools.coverage import __main__ as cli

pytestmark = pytest.mark.skipif(
    os.name == "nt", reason="Publication runs in Bash on Linux"
)
WORKFLOW = Path(__file__).resolve().parents[2] / ".github/workflows/coverage.yml"
CURRENT = "a" * 40
ROWS = "b" * 40
MATRIX = "c" * 40
READ = "Read the published coverage"
PUSH = "Replace the coverage branch"
UPDATE = "Update the tracking and bug issues"


@pytest.fixture(scope="module")
def scripts():
    jobs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    return {
        (job, step["name"]): step["run"]
        for job, definition in jobs.items()
        for step in definition["steps"]
        if "run" in step and "name" in step
    }


class Publication:
    def __init__(self, root, scripts):
        self.scripts = scripts
        self.root = root
        self.remote = root / "origin.git"
        self.output = root / "output"
        self.env = {
            "PATH": os.environ["PATH"],
            "HOME": str(root),
            "RUNNER_TEMP": str(root),
            "GITHUB_REPOSITORY": "o/r",
            "GITHUB_SHA": CURRENT,
            "GITHUB_STEP_SUMMARY": str(root / "summary"),
            "GITHUB_OUTPUT": str(self.output),
            "GH_TOKEN": "test",
            # Even a workflow command using the production URL may only contact the temporary local repository.
            "GIT_ALLOW_PROTOCOL": "file",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": f"url.{self.remote.as_uri()}.insteadOf",
            "GIT_CONFIG_VALUE_0": "https://x-access-token:test@github.com/o/r.git",
        }
        self.git("init", "--bare", "--initial-branch=coverage", str(self.remote))
        self.git("init", "--initial-branch=main")
        self.git("remote", "add", "origin", str(self.remote))
        self.git("config", "user.name", "Coverage tests")
        self.git("config", "user.email", "coverage@example.invalid")

    def git(self, *args):
        return subprocess.check_output(
            ["git", *args], cwd=self.root, env=self.env, text=True
        ).strip()

    def seed(self, rows=ROWS, matrix=MATRIX):
        index = {"commit": rows, "matrix": {"commit": matrix}, "pairs": [{}]}
        (self.root / "coverage.json").write_text(json.dumps(index))
        (self.root / "history.csv").write_text("recorded")
        self.git("add", "coverage.json", "history.csv")
        self.git("commit", "-m", "Published coverage")
        self.git("push", "-q", "origin", "HEAD:coverage")
        return self.git("rev-parse", "HEAD")

    def run(self, step, *, job="publish", prelude="", folder=None, **env):
        self.output.write_text("")
        result = subprocess.run(
            ["bash", "-c", prelude + "\n" + self.scripts[job, step]],
            cwd=folder or self.root,
            env=self.env | env,
            capture_output=True,
            text=True,
        )
        outputs = dict(
            line.split("=", 1) for line in self.output.read_text().splitlines()
        )
        return result, outputs

    def read(self, rows="ahead", matrix="ahead", *, measured=True, prelude=""):
        index = {"commit": CURRENT}
        if measured:
            index["pairs"] = [{}]
        (self.root / "coverage.json").write_text(json.dumps(index))
        fake = """
        gh() {
          case "$2" in
            *"/compare/$ROWS...$GITHUB_SHA") answer=$ROW_STATUS ;;
            *"/compare/$MATRIX...$GITHUB_SHA") answer=$MATRIX_STATUS ;;
            *) return 1 ;;
          esac
          if [ "$answer" = error ]; then return 1; fi
          echo "$answer"
        }
        """
        return self.run(
            READ,
            prelude=prelude + "\n" + fake,
            ROWS=ROWS,
            MATRIX=MATRIX,
            ROW_STATUS=rows,
            MATRIX_STATUS=matrix,
        )


@pytest.fixture
def branch(tmp_path, scripts):
    return Publication(tmp_path, scripts)


@pytest.mark.parametrize(
    "rows,matrix,measured,expected",
    [
        ("ahead", "error", True, "true"),
        ("behind", "ahead", True, "matrix"),
        ("behind", "behind", True, "false"),
        ("behind", "error", False, "false"),
        ("diverged", "ahead", True, None),
        ("error", "ahead", True, None),
        ("behind", "diverged", True, None),
        ("behind", "error", True, None),
    ],
)
def test_order_the_measurements_before_replacing_the_branch(
    branch, rows, matrix, measured, expected
):
    original = branch.seed()
    result, outputs = branch.read(rows, matrix, measured=measured)
    assert outputs["base"] == original
    assert (result.returncode == 0) == (expected is not None), result.stderr
    assert outputs.get("publish") == expected


@pytest.mark.parametrize("operation", ["fetch", "archive"])
def test_a_failed_read_of_an_existing_publication_cannot_bootstrap_an_empty_one(
    branch, operation
):
    branch.seed()
    fail = (
        'git() { if [ "$1" = '
        + operation
        + ' ]; then return 1; fi; command git "$@"; }'
    )
    result, outputs = branch.read(prelude=fail)
    assert result.returncode and "publish" not in outputs
    for job in ("linux", "compute", "metal", "rust"):
        result, _ = branch.run("Measure the translation matrix", job=job, prelude=fail)
        assert result.returncode and "No published coverage" not in result.stdout


def test_the_incoming_artifact_must_match_the_workflow_commit(branch):
    branch.env["GITHUB_SHA"] = ROWS
    result, outputs = branch.read()
    assert result.returncode and "publish" not in outputs
    assert "another revision" in result.stdout


@pytest.mark.parametrize("rows,matrix", [("invalid", MATRIX), (ROWS, "../invalid")])
def test_a_malformed_published_revision_cannot_win_a_comparison(branch, rows, matrix):
    branch.seed(rows, matrix)
    result, outputs = branch.read("behind")
    assert result.returncode and "publish" not in outputs
    assert "valid" in result.stdout


def test_an_unreachable_remote_is_not_an_empty_repository(branch):
    branch.git("remote", "set-url", "origin", "missing")
    result, outputs = branch.read()
    assert result.returncode and "publish" not in outputs


def test_a_missing_branch_can_be_created_but_a_late_force_push_is_rejected(branch):
    result, outputs = branch.read()
    assert result.returncode == 0 and outputs == {"publish": "true"}
    accepted = []
    for index, mode in enumerate(("create", "stale", "replace", "stale")):
        site = branch.root / str(index)
        site.mkdir()
        for path in (
            "coverage.json",
            "features/a",
            "coverage.svg",
            "COVERAGE.md",
            "history.csv",
            "trend.svg",
            "languages/a",
        ):
            file = site / path
            file.parent.mkdir(exist_ok=True)
            file.write_text(str(index))
        expected = accepted[0] if index >= 2 else ""
        pushed, fields = branch.run(PUSH, folder=site, BASE=expected)
        actual = branch.git("ls-remote", "origin", "refs/heads/coverage").split()[0]
        if mode == "stale":
            assert pushed.returncode and not fields and actual == accepted[-1]
        else:
            assert (
                pushed.returncode == 0 and fields["revision"] == actual
            ), pushed.stderr
            accepted.append(actual)


def test_a_queued_issue_job_follows_only_its_own_publication(branch):
    revision = branch.seed()
    fake = 'python() { echo "called=$*" >> "$GITHUB_OUTPUT"; echo "$*"; }'
    result, output = branch.run(UPDATE, job="issues", prelude=fake, REVISION="")
    assert result.returncode and output == {}
    result, output = branch.run(UPDATE, job="issues", prelude=fake, REVISION=CURRENT)
    assert result.returncode == 0 and output == {}
    result, _ = branch.run(UPDATE, job="issues", prelude=fake, REVISION=revision)
    assert result.returncode == 0
    calls = [
        "-m tools.coverage issues published/coverage.json --repository o/r",
        "-m tools.tracker --repository o/r coverage-fixes published/coverage.json "
        f"--publication {revision} --apply",
    ]
    assert branch.output.read_text().splitlines() == [
        f"called={call}" for call in calls
    ]
    assert (branch.root / "changes.txt").read_text().splitlines() == calls


def test_a_failed_coverage_update_stops_reconciliation(branch):
    fake = 'python() { echo "called=$*" >> "$GITHUB_OUTPUT"; return 1; }'
    result, _ = branch.run(UPDATE, job="issues", prelude=fake, REVISION=branch.seed())
    assert result.returncode != 0
    assert branch.output.read_text().splitlines() == [
        "called=-m tools.coverage issues published/coverage.json --repository o/r"
    ]


def test_an_unreadable_previous_matrix_keeps_the_published_site_intact(
    tmp_path, capsys
):
    site = tmp_path / "previous"
    site.mkdir()
    previous = site / "coverage.json"
    previous.write_text(
        json.dumps(
            {
                "backends": [],
                "pairs": [
                    {
                        "source": "hlsl",
                        "target": "glsl",
                        "file": "features/pairs/hlsl-to-glsl.json",
                    }
                ],
            }
        )
    )
    current = tmp_path / "coverage.json"
    current.write_text(json.dumps({"commit": CURRENT, "backends": []}))
    result = cli.main(
        [
            "publish",
            str(current),
            "--previous",
            str(previous),
            "--output-dir",
            str(tmp_path / "site"),
        ]
    )
    assert result == 2 and "cannot read" in capsys.readouterr().err
    assert not (tmp_path / "site").exists()
