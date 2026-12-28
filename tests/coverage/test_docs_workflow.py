"""Guard publication of the Sphinx build and the generated language guides."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from tests.fake_commands import write_python_command

WORKFLOW = Path(__file__).resolve().parents[2] / ".github/workflows/docs.yml"
MAIN_ONLY = (
    "github.repository == 'CrossGL/crosstl' && github.ref == 'refs/heads/main' && "
    "(github.event_name == 'push' || github.event_name == 'workflow_dispatch')"
)


def _workflow():
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def test_only_main_can_publish_the_successful_documentation_build():
    workflow = _workflow()
    assert set(workflow[True]) == {"pull_request", "push", "workflow_dispatch"}
    assert workflow["permissions"] == {"contents": "read"}
    docs = workflow["jobs"]["docs"]
    assert "permissions" not in docs and "if" not in docs
    for step in docs["steps"]:
        if step.get("uses", "").startswith("actions/checkout@"):
            assert step["with"]["persist-credentials"] is False
    build, site, artifact = docs["steps"][-3:]
    assert build["run"] == "make -C docs html"
    assert build["env"]["CROSSTL_COVERAGE_REQUIRED"] == "1"
    assert artifact["uses"].startswith("actions/upload-pages-artifact@")
    assert artifact["with"] == {"path": "docs/_build/html"}
    assert site["id"] == "site" and site["if"] == MAIN_ONLY
    assert docs["outputs"] == {"pages": "${{ steps.site.outputs.enabled }}"}
    assert artifact["if"] == "steps.site.outputs.enabled == 'true'"

    deploy = workflow["jobs"]["deploy"]
    assert deploy["needs"] == "docs"
    assert deploy["if"] == "needs.docs.outputs.pages == 'true' && " + MAIN_ONLY
    assert deploy["permissions"] == {
        "contents": "read",
        "pages": "write",
        "id-token": "write",
    }
    assert deploy["environment"] == {
        "name": "github-pages",
        "url": "${{ steps.deployment.outputs.page_url }}",
    }
    assert deploy["concurrency"]["cancel-in-progress"] is False
    check, publish = deploy["steps"]
    assert check["id"] == "current"
    assert publish["if"] == "steps.current.outputs.publish == 'true'"
    assert publish["id"] == "deployment"
    assert publish["uses"].startswith("actions/deploy-pages@")


@pytest.mark.skipif(not shutil.which("bash"), reason="requires bash")
@pytest.mark.parametrize(
    "site,head,expected",
    [
        ("disabled", "current", "enabled=false"),
        ("actions", "current", "enabled=true\npublish=true"),
        ("actions", "older", "enabled=true"),
        ("branch", "current", "enabled=true"),
        ("custom", "current", "enabled=true"),
    ],
)
def test_pages_selection_and_current_head(tmp_path, site, head, expected):
    write_python_command(
        tmp_path / "gh",
        """import os, sys
site = os.environ["SITE"]
assert sys.argv[1] == "api" and sys.argv[3] == "--jq"
repo = "repos/CrossGL/crosstl"
if sys.argv[2] == repo:
    assert sys.argv[4] == ".has_pages"
    print("false" if site == "disabled" else "true")
elif sys.argv[2] == repo + "/git/ref/heads/main":
    assert sys.argv[4] == ".object.sha"
    print("current")
else:
    assert sys.argv[2] == repo + "/pages"
    assert sys.argv[4] == '.build_type == "workflow" and (.cname // "") == ""'
    print("true" if site == "actions" else "false")
""",
    )
    output = tmp_path / "outputs"
    jobs = _workflow()["jobs"]
    for step in (jobs["docs"]["steps"][-2], jobs["deploy"]["steps"][0]):
        subprocess.run(
            ["bash", "-eo", "pipefail", "-c", step["run"]],
            env=dict(
                os.environ,
                PATH=str(tmp_path) + os.pathsep + os.environ["PATH"],
                GITHUB_REPOSITORY="CrossGL/crosstl",
                GITHUB_SHA=head,
                GITHUB_OUTPUT=str(output),
                SITE=site,
            ),
            timeout=10,
            check=True,
        )
        if output.read_text(encoding="utf-8").strip() == "enabled=false":
            break
    assert output.read_text(encoding="utf-8").strip() == expected
