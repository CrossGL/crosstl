"""Tests for how grouped heavy MLX jobs run only the legs the plan selects."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from demos.integrations.mlx import ci_conditions, ci_legs, ci_plan
from demos.integrations.mlx.ci_leg_guard import (
    CHECK_STEP,
    LEG_SELECTED,
    STEP_GUARD,
    UNSELECTED_PLATFORMS,
    UNSELECTED_RUNNER,
    guarded,
    leg_environment,
    leg_name,
    leg_runner,
    unguarded,
    unselected,
)

ROOT = Path(__file__).resolve().parents[4]
WORKFLOW = ROOT / ".github/workflows/demo-project-testing.yml"
_FORMAT = re.compile(r"format\('([^']*)', matrix\.group\)")


def _workflow():
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _grouped_jobs(workflow):
    """The jobs that run part of their groups when the plan selects part of them.

    The upstream op job is grouped too, but no queue group or push runs it, and
    the runs that do run every group (``ci_plan.UPSTREAM_JOB``).
    """
    names = {
        ci_legs.job_of(leg) for leg in ci_legs.workflow_legs(workflow) if "[" in leg
    }
    assert ci_plan.UPSTREAM_JOB in names
    names.remove(ci_plan.UPSTREAM_JOB)
    return {name: workflow["jobs"][name] for name in sorted(names)}


def _runs_only_elsewhere(condition):
    """A step limited to one platform other than the unselected runner's."""
    return condition in {f"runner.os == '{name}'" for name in UNSELECTED_PLATFORMS}


def test_grouped_jobs_select_their_legs_from_the_plan():
    jobs = _grouped_jobs(_workflow())
    assert len(jobs) == 3
    for name, job in jobs.items():
        assert job["env"][LEG_SELECTED] == leg_environment(name), name
        assert job["runs-on"] == leg_runner(name), name
        assert "os" in job["strategy"]["matrix"], name
        # The check runs in every leg; every later step skips an unselected one.
        assert job["steps"][0] == CHECK_STEP, name
        assert CHECK_STEP not in job["steps"][1:], name
        for step in job["steps"][1:]:
            condition = str(step.get("if", ""))
            assert condition.endswith(STEP_GUARD) or _runs_only_elsewhere(condition), (
                name,
                step.get("name"),
                condition,
            )


def test_the_workflow_test_helpers_spell_the_same_guard():
    from tests.ci_helpers import CURRENT_PARITY_JOBS, CURRENT_PARITY_LEG_GUARD

    assert CURRENT_PARITY_LEG_GUARD == STEP_GUARD
    assert set(CURRENT_PARITY_JOBS) == set(_grouped_jobs(_workflow()))


def test_unselected_runner_skips_the_unguarded_platform_steps():
    # A leg the plan did not select runs on Linux, where a step limited to
    # macOS or Windows skips without the guard.
    assert UNSELECTED_RUNNER == "ubuntu-latest"
    assert "Linux" not in UNSELECTED_PLATFORMS


def test_leg_selection_names_the_legs_the_plan_writes():
    workflow = _workflow()
    legs = ci_legs.workflow_legs(workflow)
    for name, job in _grouped_jobs(workflow).items():
        spelled = _FORMAT.findall(job["env"][LEG_SELECTED])
        assert spelled == _FORMAT.findall(job["runs-on"]) and len(spelled) == 1
        for group in job["strategy"]["matrix"]["group"]:
            leg = spelled[0].replace("{0}", group)
            assert leg == leg_name(name, group) and leg in legs, leg


def test_a_full_run_selects_every_grouped_leg():
    legs = ci_plan.plan_legs(WORKFLOW)
    for name, job in _grouped_jobs(_workflow()).items():
        for group in job["strategy"]["matrix"]["group"]:
            assert leg_name(name, group) in legs


@pytest.mark.parametrize(
    "condition",
    [
        "",
        "always()",
        "runner.os == 'Linux'",
        "matrix.group == 'elementwise'",
        "matrix.family == 'gemm' || matrix.family == 'conv'",
        "always() && steps.first.outcome == 'failure'",
        "(matrix.shard == '0' || matrix.shard == '1') && runner.os == 'Windows'",
        "!cancelled() && (matrix.family == 'a' || matrix.family == 'b')",
    ],
)
def test_the_step_guard_round_trips(condition):
    spelled = guarded(condition)
    assert spelled.endswith(STEP_GUARD)
    assert unguarded(spelled) == condition
    if "||" in condition:
        # ``&&`` binds tighter than ``||``: the guard must cover every branch.
        assert spelled == f"({condition}) && {STEP_GUARD}"


def test_unguarded_keeps_other_conditions():
    for condition in ["always()", f"{STEP_GUARD} && always()", "env.OTHER == 'true'"]:
        assert unguarded(condition) == condition


_JOB = {
    "if": ci_conditions.job_condition("native"),
    "needs": "ci-plan",
    "runs-on": "${{ matrix.os }}",
    "env": {"PIN": "abc"},
    "strategy": {
        "matrix": {
            "group": ["sort-0", "sort-1"],
            "os": ["ubuntu-latest", "macOS-latest"],
            "include": [
                {"group": "sort-0", "family": "sort", "shard": 0},
                {"group": "sort-1", "family": "sort", "shard": 1},
            ],
        }
    },
    "steps": [
        {"name": "Checkout", "uses": "actions/checkout@v7"},
        {"name": "Metal", "if": "runner.os == 'macOS'", "run": "metal"},
        {"name": "Sort 0", "if": "matrix.shard == '0'", "run": "sort 0"},
        {"name": "Sort", "if": "matrix.family == 'sort'", "run": "sort"},
        {"name": "Upload", "if": "always()", "run": "upload"},
    ],
}


def _guarded_job(name, job):
    job = dict(job)
    job["env"] = {LEG_SELECTED: leg_environment(name), **job["env"]}
    job["runs-on"] = leg_runner(name)
    job["steps"] = [CHECK_STEP] + [
        (
            step
            if _runs_only_elsewhere(step.get("if", ""))
            else {**step, "if": guarded(step.get("if"))}
        )
        for step in job["steps"]
    ]
    return job


def test_adding_the_leg_selection_changes_no_leg():
    before = {"on": {"push": {}}, "jobs": {"native": _JOB}}
    after = {"on": {"push": {}}, "jobs": {"native": _guarded_job("native", _JOB)}}
    assert ci_legs.workflow_legs(after) == ci_legs.workflow_legs(before)
    assert ci_legs.changed_legs(before, after) == set()
    assert unselected("native", after["jobs"]["native"]) == _JOB
    # A job spelled for another job keeps its selection, which is a change.
    assert ci_legs.changed_legs(
        before, {"on": {"push": {}}, "jobs": {"native": _guarded_job("other", _JOB)}}
    ) == {"native[sort-0]", "native[sort-1]"}


def test_a_step_change_under_the_guard_still_selects_its_legs():
    before = {"on": {"push": {}}, "jobs": {"native": _guarded_job("native", _JOB)}}
    job = _guarded_job("native", _JOB)
    job["steps"] = [dict(step) for step in job["steps"]]
    step = next(step for step in job["steps"] if step.get("name") == "Sort 0")
    step["run"] = "sort 0 --strict"
    after = {"on": {"push": {}}, "jobs": {"native": job}}
    assert ci_legs.changed_legs(before, after) == {"native[sort-0]"}


def test_another_runner_or_variable_reads_as_a_change():
    before = {"on": {"push": {}}, "jobs": {"native": _guarded_job("native", _JOB)}}
    job = _guarded_job("native", _JOB)
    job["runs-on"] = "${{ matrix.os == 'macOS-latest' && 'macos-15' || matrix.os }}"
    after = {"on": {"push": {}}, "jobs": {"native": job}}
    assert ci_legs.changed_legs(before, after) == {"native[sort-0]", "native[sort-1]"}
    job = _guarded_job("native", _JOB)
    job["env"] = {**job["env"], LEG_SELECTED: "true"}
    after = {"on": {"push": {}}, "jobs": {"native": job}}
    assert ci_legs.changed_legs(before, after) == {"native[sort-0]", "native[sort-1]"}


def test_the_check_runs_first_and_alone_without_the_guard():
    assert "if" not in CHECK_STEP
    assert CHECK_STEP["shell"] == "bash"
    run = CHECK_STEP["run"]
    assert run.startswith("set -euo pipefail\n") and run.endswith("esac\n")
    # A full run may not read a leg as unselected; another run accepts either
    # value and nothing else.
    assert "schedule:true | workflow_dispatch:true) ;;" in run
    assert "schedule:* | workflow_dispatch:*)" in run
    assert "*:true | *:false) ;;" in run
    assert run.count("exit 1") == 2


@pytest.mark.parametrize(
    "event,selected,status",
    [
        ("schedule", "true", 0),
        ("schedule", "false", 1),
        ("workflow_dispatch", "true", 0),
        ("workflow_dispatch", "false", 1),
        ("merge_group", "true", 0),
        ("merge_group", "false", 0),
        ("push", "false", 0),
        ("merge_group", "", 1),
        ("push", "True", 1),
        ("pull_request", None, 1),
    ],
)
def test_the_check_fails_a_leg_that_cannot_be_skipped(event, selected, status):
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is not installed")
    env = {"PATH": os.environ.get("PATH", ""), "GITHUB_EVENT_NAME": event}
    if selected is not None:
        env[LEG_SELECTED] = selected
    result = subprocess.run(
        [bash, "-c", CHECK_STEP["run"]],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == status, result.stderr


def test_an_action_description_names_no_file_its_legs_read():
    index = ci_legs.PathIndex(
        {"actions/upload/action.yml", "tests/test_upload.py", "tools/pack.py"}
    )
    action = """
name: Upload
description: >-
  Retries an upload. tests/test_upload.py checks that names are unique.
inputs:
  name:
    description: Artifact name, unique per leg (tests/test_upload.py).
runs:
  using: composite
  steps:
    - shell: bash
      # tests/test_upload.py
      run: python tools/pack.py "$NAME"
"""
    assert ci_legs.yaml_references(action, index) == {"tools/pack.py"}
    assert ci_legs.yaml_references("{unclosed", index) == set()
    assert ci_legs.yaml_references("a: [tools/pack.py", index) == {"tools/pack.py"}
