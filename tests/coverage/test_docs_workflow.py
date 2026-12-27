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
    build, artifact = docs["steps"][-2:]
    assert build["run"] == "make -C docs html"
    assert build["env"]["CROSSTL_COVERAGE_REQUIRED"] == "1"
    assert artifact["uses"].startswith("actions/upload-pages-artifact@")
    assert artifact["with"] == {"path": "docs/_build/html"}
    assert artifact["if"] == MAIN_ONLY

    deploy = workflow["jobs"]["deploy"]
    assert deploy["needs"] == "docs" and deploy["if"] == MAIN_ONLY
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
@pytest.mark.parametrize("head,expected", [("current", "publish=true"), ("older", "")])
def test_rerunning_outdated_docs_cannot_replace_the_site(tmp_path, head, expected):
    write_python_command(
        tmp_path / "gh",
        "import sys\n"
        "assert sys.argv[1:] == ['api', 'repos/CrossGL/crosstl/git/ref/heads/main', '--jq', '.object.sha']\n"
        "print('current')\n",
    )
    output = tmp_path / "outputs"
    output.touch()
    step = _workflow()["jobs"]["deploy"]["steps"][0]
    subprocess.run(
        ["bash", "-eo", "pipefail", "-c", step["run"]],
        env=dict(
            os.environ,
            PATH=str(tmp_path) + os.pathsep + os.environ["PATH"],
            GITHUB_REPOSITORY="CrossGL/crosstl",
            GITHUB_SHA=head,
            GITHUB_OUTPUT=str(output),
        ),
        timeout=10,
        check=True,
    )
    assert output.read_text(encoding="utf-8").strip() == expected
