import json
import re
import subprocess
from fnmatch import fnmatch, fnmatchcase
from pathlib import Path

import pytest
import yaml

from tools import labels
from tools.coverage import ir, issues, runner
from tools.labels import Change, GitHub, Label, load, plan

ROOT = Path(__file__).resolve().parents[1]
TAXONOMY = {
    "bug",
    "regression",
    "enhancement",
    "performance",
    "question",
    "good first issue",
    "help wanted",
    *(
        f"backend:{name}"
        for name in (
            "glsl",
            "hlsl",
            "metal",
            "spirv",
            "wgsl",
            "webgl",
            "cuda",
            "hip",
            "slang",
            "rust",
            "mojo",
            "opencl",
            "crossgl",
        )
    ),
    "direction:input",
    "direction:output",
    *(f"area:{name}" for name in ("frontend", "codegen", "runtime", "ci", "docs")),
    *(f"priority:{level}" for level in ("high", "medium", "low")),
    *(f"effort:{size}" for size in ("small", "medium", "large")),
    "needs triage",
    "blocked",
    "limitation",
    "epic",
    "automated",
    "coverage",
    "corpus",
    "conformance",
    "fuzz",
    "ci-failure",
    "stale",
}


def _write(tmp_path, entries):
    path = tmp_path / "labels.yml"
    path.write_text(yaml.safe_dump(entries), encoding="utf-8")
    return path


def _many(count=labels.MINIMUM):
    return [{"name": f"label-{index}", "color": "ededed"} for index in range(count)]


def test_the_label_file_defines_the_taxonomy_and_little_else():
    names = {label.name for label in load()}
    assert TAXONOMY <= names
    assert len(names) <= len(TAXONOMY) + 3


def test_labels_that_workflows_and_dependabot_apply_are_defined():
    names = {label.name for label in load()}
    used = set()
    for path in (ROOT / ".github" / "workflows").glob("*.yml"):
        text = path.read_text(encoding="utf-8")
        used |= set(re.findall(r"labels\.\*\.name, '([^']+)'", text))
        used |= set(
            re.findall(r"^\s*stale-(?:pr|issue)-label:\s*(\S+)", text, re.MULTILINE)
        )
    for update in yaml.safe_load(
        (ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8")
    )["updates"]:
        used |= set(update["labels"])
    assert {"ci:full", "stale", "dependencies"} <= used
    assert used <= names


def test_labels_that_the_coverage_issues_apply_are_defined():
    # GitHub creates a missing label when an issue is given it, and the next sync deletes it again.
    rows = [
        {"language": language, "direction": direction}
        for direction, backends in (
            ("output", runner.OUTPUT_BACKENDS),
            ("input", runner.INPUT_BACKENDS),
        )
        for language in backends
    ]
    rows.append({"language": ir.LANGUAGE, "direction": "output"})
    used = {label for row in rows for label in issues.bug_labels(row)}
    used |= {
        label
        for source in issues.PAIR_LANGUAGES
        for target in issues.PAIR_LANGUAGES
        for label in issues.pair_labels({"source": source, "target": target})
    }
    assert used <= {label.name for label in load()}


def test_every_dependency_manifest_has_a_dependabot_entry():
    # Dependabot labels a pull request for an unlisted manifest with its own defaults,
    # such as ".NET", which the label sync then deletes again.
    ecosystems = {"pyproject.toml": "pip", ".csproj": "nuget", "Cargo.toml": "cargo"}
    ecosystems |= {"package.json": "npm", "go.mod": "gomod"}
    entries = yaml.safe_load(
        (ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8")
    )["updates"]
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    for path in map(Path, tracked):
        ecosystem = ecosystems.get(path.name) or ecosystems.get(path.suffix)
        if ecosystem is None:
            continue
        directory = "/" + path.parent.as_posix() if path.parent.parts else "/"
        patterns = [
            pattern.rstrip("/") or "/"
            for entry in entries
            if entry["package-ecosystem"] == ecosystem
            for pattern in entry.get("directories", [entry.get("directory")])
        ]
        assert any(fnmatch(directory, pattern) for pattern in patterns), path


def test_load_rejects_a_bad_color_a_duplicate_name_and_a_short_file(tmp_path):
    with pytest.raises(ValueError, match="six hex digits"):
        load(_write(tmp_path, [*_many(), {"name": "x", "color": "#fff"}]))
    with pytest.raises(ValueError, match="appears twice"):
        load(
            _write(
                tmp_path,
                [
                    *_many(),
                    {"name": "X", "color": "ffffff", "renamed-from": ["label-1"]},
                ],
            )
        )
    with pytest.raises(ValueError, match="at least"):
        load(_write(tmp_path, _many(3)))


def test_load_rejects_a_path_pattern_that_cannot_match(tmp_path):
    entry = {"name": "x", "color": "ffffff", "paths": ["crosstl/backend/Metal/*"]}
    with pytest.raises(ValueError, match="never match"):
        load(_write(tmp_path, [*_many(), entry]))


def test_every_path_pattern_matches_a_tracked_file():
    # A pattern that matches nothing has gone stale with a rename and labels nothing.
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.lower()
    files = tracked.splitlines()
    for label in load():
        for pattern in label.paths:
            assert any(fnmatchcase(name, pattern) for name in files), (
                label.name,
                pattern,
            )


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        (
            [
                "crosstl/backend/Metal/MetalParser.py",
                "tests/test_backend/test_metal/x.py",
            ],
            ["backend:metal", "direction:input", "area:frontend"],
        ),
        (
            ["crosstl/translator/codegen/GLSL_codegen.py"],
            ["backend:glsl", "direction:output", "area:codegen"],
        ),
        (
            ["crosstl/translator/codegen/directx_codegen.py"],
            ["backend:hlsl", "direction:output", "area:codegen"],
        ),
        (
            ["crosstl/translator/codegen/webgl_codegen.py"],
            ["backend:webgl", "direction:output", "area:codegen"],
        ),
        (["tests/test_translator/test_codegen/test_CUDA_codegen.py"], ["backend:cuda"]),
        (
            ["crosstl/translator/codegen/glsl_hlsl_matrix.py"],
            ["backend:glsl", "backend:hlsl", "direction:output", "area:codegen"],
        ),
        (["tests/test_translator/test_vulkan_bfloat16.py"], ["backend:spirv"]),
        (["crosstl/glsl_builtins.py"], ["backend:glsl"]),
        (["crosstl/project/metal_runtime.py"], ["backend:metal", "area:runtime"]),
        (["tests/coverage/test_rust.py"], ["backend:rust", "area:ci"]),
        (["tests/test_ownership.py", "crosstl/translator/trust.py"], []),
        (["crosstl/translator/parser.py"], ["backend:crossgl", "area:frontend"]),
        ([".github/workflows/coverage.yml", "tools/coverage/run.py"], ["area:ci"]),
        (["tools/pytest_shard.py", "tests/test_pytest_shard.py"], ["area:ci"]),
        (
            [
                "tests/conformance/fail_closed.py",
                "tests/conformance/docker/mesa/Dockerfile",
            ],
            ["area:ci"],
        ),
        ([".github/dependabot.yml"], ["area:ci"]),
        (["pyproject.toml"], ["area:ci"]),
        (["conftest.py", "tests/test_ci_workflows.py"], ["area:ci"]),
        (["docs/source/index.rst", "README.md"], ["area:docs"]),
        (["SECURITY.md", "CHANGELOG.md", "CITATION.cff"], ["area:docs"]),
        (
            [
                ".github/PULL_REQUEST_TEMPLATE.md",
                ".github/ISSUE_TEMPLATE/bug_report.yml",
            ],
            ["area:docs"],
        ),
        (["demos/integrations/mlx/README.md"], []),
    ],
)
def test_pull_requests_get_the_labels_their_paths_match(files, expected):
    assert labels.labels_for(files, load()) == expected


def test_only_pull_requests_without_labels_are_labelled():
    open_pulls = [
        {"number": 5, "labels": []},
        {"number": 6, "labels": [{"name": "bug"}]},
        {"number": 7, "labels": []},
    ]
    responses = {
        ("GET", "pulls?state=open&per_page=100&page=1"): open_pulls,
        ("GET", "pulls/5/files?per_page=100&page=1"): [
            {
                "filename": "crosstl/translator/codegen/wgsl_codegen.py",
                "previous_filename": "crosstl/backend/Metal/MetalLexer.py",
            }
        ],
        ("GET", "pulls/7/files?per_page=100&page=1"): [
            {"filename": "demos/integrations/mlx/README.md"}
        ],
    }
    dry = _Recorder(responses)
    labels.label_pull_requests(GitHub("CrossGL/crosstl", dry), load(), apply=False)
    assert [method for method, *_ in dry.calls] == ["GET", "GET", "GET"]

    recorder = _Recorder(responses)
    labels.label_pull_requests(GitHub("CrossGL/crosstl", recorder), load(), apply=True)
    assert [call for call in recorder.calls if call[0] == "POST"] == [
        (
            "POST",
            "issues/5/labels",
            {
                "labels": [
                    "backend:metal",
                    "backend:wgsl",
                    "direction:input",
                    "direction:output",
                    "area:frontend",
                    "area:codegen",
                ]
            },
        )
    ]
    assert not any(path.startswith("pulls/6/") for _, path, _ in recorder.calls)


def test_one_pull_request_github_cannot_read_does_not_stop_the_others(
    monkeypatch, capsys
):
    monkeypatch.setattr(labels, "RETRIES", (0, 0))
    recorder = _Recorder(
        {
            ("GET", "pulls?state=open&per_page=100&page=1"): [
                {"number": 5, "labels": []},
                {"number": 7, "labels": []},
            ],
            ("GET", "pulls/7/files?per_page=100&page=1"): [
                {"filename": "crosstl/translator/codegen/wgsl_codegen.py"}
            ],
        }
    )

    def run(command, **options):
        done = recorder(command, **options)
        if "/pulls/5/" in command[4]:
            return subprocess.CompletedProcess(
                command, 1, "", "gh: Server Error: diff unavailable (HTTP 500)"
            )
        return done

    github = GitHub("CrossGL/crosstl", run)
    assert labels.label_pull_requests(github, load(), apply=True) == 1
    assert [path for _, path, _ in recorder.calls] == [
        "pulls?state=open&per_page=100&page=1",
        *["pulls/5/files?per_page=100&page=1"] * 3,
        "pulls/7/files?per_page=100&page=1",
        "issues/7/labels",
    ]
    assert "cannot read #5" in capsys.readouterr().err


@pytest.mark.parametrize(
    "method, error, calls",
    [
        ("GET", "gh: You have exceeded a secondary rate limit (HTTP 429)", 3),
        ("GET", "gh: Not Found (HTTP 404)", 1),
        ("POST", "gh: Server Error (HTTP 502)", 1),
    ],
)
def test_only_a_read_that_can_succeed_later_is_tried_again(
    monkeypatch, method, error, calls
):
    monkeypatch.setattr(labels, "RETRIES", (0, 0))
    made = []

    def run(command, **_):
        made.append(command)
        return subprocess.CompletedProcess(command, 1, "", error)

    with pytest.raises(labels.GitHubError, match="gh api"):
        GitHub("CrossGL/crosstl", run)._api(method, "x")
    assert len(made) == calls


def _workflow(name):
    return yaml.safe_load(
        (ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")
    )


def test_the_pull_request_job_runs_only_main_code_with_a_narrow_token():
    workflow = _workflow("pull-request-labels.yml")
    # Scheduled runs start hours late here, so a pull request's Coverage run does
    # the work. Only events whose code is main's may hold the write token: a
    # workflow_run workflow runs main's version of itself.
    assert set(workflow[True]) == {"workflow_run", "schedule", "workflow_dispatch"}
    # A merge-queue rebuild requests one Coverage run per group. Those would each
    # take the concurrency group's pending place and drop a pull request's run.
    assert workflow[True]["workflow_run"] == {
        "workflows": ["Coverage"],
        "types": ["requested"],
        "branches-ignore": ["gh-readonly-queue/**"],
    }
    assert workflow[True]["schedule"]
    (job,) = workflow["jobs"].values()
    # Coverage also runs on pushes to main; only a pull request's run can bring a
    # new pull request.
    assert job["if"] == (
        "github.event_name != 'workflow_run'"
        " || github.event.workflow_run.event == 'pull_request'"
    )
    # Coverage runs on main skip the job. They get a concurrency group of their
    # own, so they cannot take the pending place of a run that labels.
    group = workflow["concurrency"]["group"]
    assert group == (
        f"${{{{ ({job['if']}) && 'pull-request-labels'"
        " || format('pull-request-labels-skip-{0}', github.run_id) }}"
    )
    assert workflow["concurrency"]["cancel-in-progress"] is False
    assert job["permissions"] == {"contents": "read", "pull-requests": "write"}
    checkout = job["steps"][0]
    assert checkout["uses"].startswith("actions/checkout@")
    assert checkout["with"] == {"persist-credentials": False}
    assert "--pull-requests --apply" in job["steps"][-1]["run"]


def test_label_set_changes_apply_only_from_main():
    workflow = _workflow("labels.yml")
    assert "schedule" not in workflow[True]
    assert set(workflow["jobs"]) == {"plan", "sync"}
    assert workflow["jobs"]["sync"]["if"] == (
        "github.event_name == 'push' || github.event_name == 'workflow_dispatch'"
    )
    assert "--apply" not in "".join(
        step.get("run", "") for step in workflow["jobs"]["plan"]["steps"]
    )


def test_plan_creates_updates_and_deletes_in_a_stable_order():
    wanted = [Label("bug", "d73a4a", "Wrong output"), Label("coverage", "0e8a16")]
    existing = [
        Label("zeta", "000000"),
        Label("Bug", "d73a4a", "Wrong output"),
        Label("alpha", "000000"),
    ]
    assert [change.describe() for change in plan(wanted, existing)] == [
        "rename 'Bug' to 'bug'",
        "create 'coverage'",
        "delete 'alpha'",
        "delete 'zeta'",
    ]


def test_plan_renames_an_old_label_so_its_issues_keep_it():
    wanted = [Label("backend:metal", "c5def5", "Metal", ("Metal backend",))]
    changes = plan(wanted, [Label("Metal backend", "f9d0c4")])
    assert changes == [Change("update", "Metal backend", wanted[0])]


def test_plan_merges_an_old_label_into_one_that_already_exists():
    wanted = [Label("area:frontend", "1d76db", "Parsers", ("Translator Frontend",))]
    existing = [
        Label("area:frontend", "1d76db", "Parsers"),
        Label("Translator Frontend", "ededed"),
    ]
    assert [change.describe() for change in plan(wanted, existing)] == [
        "merge 'Translator Frontend' into 'area:frontend'"
    ]


def test_plan_is_empty_once_github_matches_the_file():
    wanted = load()
    assert (
        plan(
            wanted,
            [Label(label.name, label.color, label.description) for label in wanted],
        )
        == []
    )


class _Recorder:
    def __init__(self, responses):
        self.calls = []
        self._responses = responses

    def __call__(self, command, input=None, **_):
        path = command[4].split("repos/CrossGL/crosstl/", 1)[1]
        self.calls.append(
            (command[3], path, None if input is None else json.loads(input))
        )
        body = self._responses.get((command[3], path), "")
        return subprocess.CompletedProcess(
            command, 0, json.dumps(body) if body != "" else "", ""
        )


def test_merge_adds_the_new_label_to_every_issue_before_deleting_the_old_one():
    issues = [{"number": 7}, {"number": 9}]
    recorder = _Recorder(
        {
            (
                "GET",
                "issues?state=all&labels=Translator%20Frontend&per_page=100&page=1",
            ): issues
        }
    )
    target = Label("area:frontend", "1d76db", "Parsers")
    GitHub("CrossGL/crosstl", recorder).apply(
        Change("merge", "Translator Frontend", target)
    )
    assert [call[:2] for call in recorder.calls[1:]] == [
        ("POST", "issues/7/labels"),
        ("POST", "issues/9/labels"),
        ("DELETE", "labels/Translator%20Frontend"),
    ]
    assert recorder.calls[1][2] == {"labels": ["area:frontend"]}


def test_update_renames_through_the_old_name():
    recorder = _Recorder({})
    label = Label("backend:glsl", "c5def5", "GLSL")
    GitHub("CrossGL/crosstl", recorder).apply(Change("update", "opengl backend", label))
    assert recorder.calls == [
        (
            "PATCH",
            "labels/opengl%20backend",
            {"new_name": "backend:glsl", "color": "c5def5", "description": "GLSL"},
        )
    ]


def test_the_command_line_only_prints_without_apply(monkeypatch, capsys):
    applied = []
    monkeypatch.setattr(GitHub, "labels", lambda self: [Label("old", "000000")])
    monkeypatch.setattr(GitHub, "apply", lambda self, change: applied.append(change))
    assert labels.main([]) == 0
    output = capsys.readouterr().out
    assert "would delete 'old'" in output
    assert applied == []
