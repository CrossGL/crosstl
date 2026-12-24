import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import crosstl

ROOT = Path(__file__).resolve().parents[1]
TOOLS = [
    "tools/compile_artifact_bundle.py",
    "tools/ensure_metal_toolchain.py",
    "tools/refresh_artifact_contract.py",
    "tools/pytest_failure_summary.py",
]


@pytest.mark.parametrize(
    ("args", "expected_stdout"),
    [
        (
            (),
            (
                "usage:",
                "translate",
                "scan",
                "translate-project",
                "validate-project",
                "inspect-report",
                "plan-runtime",
                "runtime-manifest",
                "runtime-test-manifest",
                "test-runner-plan",
                "inspect-test-runner-plan",
                "execute-test-runner",
                "package-runtime",
                "inspect-runtime-package",
                "plan-host-bindings",
                "plan-runtime-adapters",
                "materialize-runtime-adapters",
                "runtime-loader-manifest",
                "runtime-variant-registry",
                "scaffold-host-loaders",
                "inspect-host-loader-scaffolds",
                "plan-host-loader-consumption",
                "host-integration-handoff",
                "inspect-host-integration-handoff",
                "plan-host-integration-execution",
                "execute-host-integration",
                "report",
            ),
        ),
        (
            ("translate",),
            (
                "usage:",
                "--backend",
                "--output",
                "--source-backend",
                "--include-dir",
                "--define",
            ),
        ),
        (
            ("scan",),
            (
                "usage:",
                "--target",
                "--output",
                "--source-root",
                "--include-dir",
                "--source-override",
                "--dispatch-contract",
                "--variant",
            ),
        ),
        (
            ("report",),
            (
                "usage:",
                "--target",
                "--output",
                "--source-root",
                "--include-dir",
                "--source-override",
                "--dispatch-contract",
                "--variant",
            ),
        ),
        (
            ("translate-project",),
            (
                "usage:",
                "--target",
                "--output-dir",
                "--report",
                "--validate",
                "--run-toolchains",
                "--no-format",
                "--dispatch-contract",
                "--variant",
            ),
        ),
        (
            ("validate-project",),
            ("usage:", "--format", "--output", "--run-toolchains"),
        ),
        (
            ("inspect-report",),
            (
                "usage:",
                "--format",
                "--output",
                "--max-diagnostics",
                "--max-artifact-matrix-artifacts",
                "--max-runtime-references",
                "--run-toolchains",
            ),
        ),
        (
            ("plan-runtime",),
            (
                "usage:",
                "--format",
                "--output",
                "--max-runtime-references",
            ),
        ),
        (
            ("runtime-manifest",),
            (
                "usage:",
                "--format",
                "--output",
            ),
        ),
        (
            ("runtime-test-manifest",),
            (
                "usage:",
                "--project-root",
                "--format",
                "--output",
            ),
        ),
        (
            ("test-runner-plan",),
            (
                "usage:",
                "--runtime-test-manifest",
                "--handoff-package",
                "--target",
                "--test-config",
                "--expected-artifact",
                "--project-root",
                "--format",
                "--output",
            ),
        ),
        (
            ("inspect-test-runner-plan",),
            (
                "usage:",
                "--format",
                "--output",
            ),
        ),
        (
            ("execute-test-runner",),
            (
                "usage:",
                "--project-root",
                "--no-runtime-tests",
                "--runtime-executor",
                "--native-runtime-adapter",
                "--native-runtime-timeout",
                "--no-native-runtime-validation",
                "--format",
                "--output",
            ),
        ),
        (
            ("package-runtime",),
            (
                "usage:",
                "--package-dir",
                "--format",
                "--output",
            ),
        ),
        (
            ("inspect-runtime-package",),
            (
                "usage:",
                "--format",
                "--output",
            ),
        ),
        (
            ("plan-host-bindings",),
            (
                "usage:",
                "--format",
                "--output",
            ),
        ),
        (
            ("plan-runtime-adapters",),
            (
                "usage:",
                "--format",
                "--output",
            ),
        ),
        (
            ("materialize-runtime-adapters",),
            (
                "usage:",
                "--adapter-dir",
                "--format",
                "--output",
            ),
        ),
        (
            ("runtime-loader-manifest",),
            (
                "usage:",
                "--format",
                "--output",
            ),
        ),
        (
            ("runtime-variant-registry",),
            (
                "usage:",
                "--format",
                "--output",
            ),
        ),
        (
            ("scaffold-host-loaders",),
            (
                "usage:",
                "--scaffold-dir",
                "--format",
                "--output",
            ),
        ),
        (
            ("inspect-host-loader-scaffolds",),
            (
                "usage:",
                "--format",
                "--output",
            ),
        ),
        (
            ("plan-host-loader-consumption",),
            (
                "usage:",
                "--format",
                "--output",
            ),
        ),
        (
            ("host-integration-handoff",),
            (
                "usage:",
                "--handoff-dir",
                "--format",
                "--output",
            ),
        ),
        (
            ("inspect-host-integration-handoff",),
            (
                "usage:",
                "--format",
                "--output",
            ),
        ),
        (
            ("plan-host-integration-execution",),
            (
                "usage:",
                "--host-root",
                "--format",
                "--output",
            ),
        ),
        (
            ("execute-host-integration",),
            (
                "usage:",
                "--scaffold-root",
                "--package-root",
                "--adapter-root",
                "--format",
                "--output",
            ),
        ),
    ],
)
def test_crosstl_module_cli_help_surface(args, expected_stdout):
    result = subprocess.run(
        [sys.executable, "-m", "crosstl", *args, "--help"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert result.stderr == ""
    for text in expected_stdout:
        assert text in result.stdout


def test_tools_expose_cli_help():
    for tool in TOOLS:
        result = subprocess.run(
            [sys.executable, tool, "--help"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )

        assert "usage:" in result.stdout


def test_tools_keep_main_entrypoint():
    for tool in TOOLS:
        text = (ROOT / tool).read_text(encoding="utf-8")

        assert text.startswith("#!/usr/bin/env python3")
        assert 'if __name__ == "__main__":' in text
        assert "sys.exit(main())" in text


def test_pre_commit_config_keeps_repo_wide_formatters():
    text = (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")

    assert "end-of-file-fixer" in text
    assert "mixed-line-ending" in text
    assert "trailing-whitespace" in text
    assert "ruff critical Python checks" in text
    assert "https://github.com/asottile/pyupgrade" in text
    assert "https://github.com/PyCQA/isort" in text
    assert "stages: [manual]" in text


def test_local_temporary_worktrees_are_ignored_by_developer_tooling():
    # pre-commit only reads tracked files, so .gitignore covers it too.
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    pytest_options = tomllib.loads(
        (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )["tool"]["pytest"]["ini_options"]

    assert "worktrees/" in gitignore
    assert "worktrees" in pytest_options["norecursedirs"]


def test_public_docs_reference_project_porting_workflow():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    quickstart = (ROOT / "docs" / "source" / "quickstart.rst").read_text(
        encoding="utf-8"
    )

    for text in (readme, quickstart):
        assert "scan" in text
        assert "translate-project" in text
        assert "validate-project" in text
        assert "inspect-report" in text
        assert "--format text" in text
        assert "porting-guide" in text


def test_public_docs_use_root_package_cli_entrypoint():
    docs = {
        "README.md": (ROOT / "README.md").read_text(encoding="utf-8"),
        "docs/source/quickstart.rst": (
            (ROOT / "docs" / "source" / "quickstart.rst").read_text(encoding="utf-8")
        ),
        "docs/source/porting-guide.rst": (
            (ROOT / "docs" / "source" / "porting-guide.rst").read_text(encoding="utf-8")
        ),
        "docs/source/project-porting.rst": (
            (ROOT / "docs" / "source" / "project-porting.rst").read_text(
                encoding="utf-8"
            )
        ),
    }

    for path, text in docs.items():
        assert "python -m crosstl._crosstl" not in text, path
        assert "python -m crosstl " in text, path


def test_readme_quickstart_kernel_translates_to_the_backends_it_names(tmp_path):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    quickstart = readme.split("\n## Quickstart\n", 1)[1].split("\n## ", 1)[0]
    kernel = re.search(r"```glsl\n(.*?)```", quickstart, re.DOTALL).group(1)
    backends = re.findall(r'saxpy\.cgl"?,? (?:backend="|--backend )(\w+)', quickstart)
    source = tmp_path / "saxpy.cgl"
    source.write_text(kernel, encoding="utf-8")

    assert backends
    for backend in backends:
        assert crosstl.translate(str(source), backend=backend).strip(), backend


def test_readme_shows_the_metal_output_of_its_quickstart_kernel(tmp_path):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    kernel = re.search(r"```glsl\n(.*?)```", readme, re.DOTALL).group(1)
    shown = re.search(r"```cpp\n(.*?)```", readme, re.DOTALL).group(1)
    source = tmp_path / "saxpy.cgl"
    source.write_text(kernel, encoding="utf-8")

    # clang-format, where it is installed, only moves whitespace.
    metal = crosstl.translate(str(source), backend="metal")
    assert "".join(metal.split()) == "".join(shown.split())


def test_readme_language_table_matches_the_registered_backends_and_sources():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    rows = re.findall(
        r"^\| ([^|]+?) \| `(\w+)` \| (yes|early|no) \| (yes|early|no) \|",
        readme,
        re.MULTILINE,
    )
    outputs = {backend for _, backend, output, _ in rows if output != "no"}
    # A backend name that is a source alias, as webgl is of opengl, names the source it resolves to.
    sources = set(crosstl.supported_sources()) - {"cgl"}
    from crosstl.translator.source_registry import SOURCE_REGISTRY as registry

    inputs = {
        registry.resolve_name(backend)
        for _, backend, _, source in rows
        if source != "no"
    }

    assert outputs == set(crosstl.supported_backends())
    assert inputs == sources


def test_public_api_docs_include_project_api():
    public_api = (ROOT / "docs" / "source" / "api" / "public.rst").read_text(
        encoding="utf-8"
    )

    assert ".. automodule:: crosstl.project" in public_api


def test_project_porting_guide_references_python_project_api():
    guide = (ROOT / "docs" / "source" / "porting-guide.rst").read_text(encoding="utf-8")

    assert (
        "from crosstl.project import inspect_project_report, translate_project" in guide
    )
    assert "report.write_json(report_path)" in guide
    assert "inspect_project_report(report_path)" in guide


def test_project_porting_guide_documents_dispatch_artifact_generation():
    guide = (ROOT / "docs" / "source" / "porting-guide.rst").read_text(encoding="utf-8")
    normalized_guide = " ".join(guide.split())

    for field in (
        "project.dispatchArtifactCount",
        "project.dispatchArtifactPlan",
        "artifacts[*].dispatchArtifact",
        "artifacts[*].execution.provenance",
        "artifactMatrix.variantMode",
    ):
        assert field in guide
    assert "deterministic source-scoped artifact plan" in normalized_guide
    assert (
        "Import currently does not generate project translation variants" not in guide
    )
    assert "GitHub issue #1798" in guide
    assert "do not execute the host dispatch path" in normalized_guide
