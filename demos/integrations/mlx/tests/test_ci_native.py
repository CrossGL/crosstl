"""Check which merge-queue groups run the translator's native checks, and what they skip."""

import re
from pathlib import Path

import pytest
import yaml

from demos.integrations.mlx import ci_conditions, ci_legs, ci_native
from demos.integrations.mlx.ci_plan import native_legs

ROOT = Path(__file__).resolve().parents[4]
WORKFLOW = ROOT / ".github/workflows/demo-project-testing.yml"
JOBS = yaml.safe_load(WORKFLOW.read_text())["jobs"]
CODEGEN = "crosstl/translator/codegen"


@pytest.mark.parametrize(
    "path,runs",
    [
        (f"{CODEGEN}/directx_codegen.py", True),
        (f"{CODEGEN}/metal_codegen.py", True),
        (f"{CODEGEN}/resource_aggregates.py", True),
        ("crosstl/backend/Metal/MetalParser.py", True),
        ("crosstl/backend/common_ast.py", True),
        ("crosstl/project/runtime/adapters.py", True),
        ("tests/test_translator/test_metal_buffer_references.py", True),
        ("tests/runtime_helpers.py", True),
        ("tools/ensure_metal_toolchain.py", True),
        (".github/actions/install-linux-dxc/action.yml", True),
        (".github/workflows/demo-project-testing.yml", True),
        ("pyproject.toml", True),
        # The checks execute none of these languages.
        (f"{CODEGEN}/SPIRV_codegen.py", False),
        (f"{CODEGEN}/mojo_codegen.py", False),
        (f"{CODEGEN}/wgsl_codegen.py", False),
        ("crosstl/backend/CUDA/CudaParser.py", False),
        ("crosstl/backend/slang/SlangParser.py", False),
        ("tests/test_backend/test_CUDA/test_parser.py", False),
        ("tests/conformance/test_ci_tiers.py", False),
        ("tools/coverage/legs.py", False),
        ("docs/source/index.rst", False),
        ("changelog.d/example.fixed.md", False),
        ("demos/integrations/mlx/portable_host/runtime.py", False),
    ],
)
def test_a_group_runs_the_checks_its_change_can_alter(path, runs):
    expected = set(ci_native.NATIVE_JOBS) if runs else set()
    assert native_legs(WORKFLOW, [path]) == expected
    assert native_legs(WORKFLOW, ["README.md", path]) == expected


def test_one_shared_path_among_other_languages_runs_the_checks():
    others = [f"{CODEGEN}/mojo_codegen.py", "crosstl/backend/CUDA/CudaParser.py"]
    assert ci_native.native_jobs(others, ROOT) == ()
    changed = [*others, "crosstl/translator/parser.py"]
    assert ci_native.native_jobs(changed, ROOT) == ci_native.NATIVE_JOBS


def _tree(root, sources):
    for path, text in sources.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)


@pytest.mark.parametrize(
    "statement,runs",
    [
        ("from .wgsl_effects import order", True),
        ("from . import wgsl_effects", True),
        ("from . import (\n    names,\n    wgsl_effects,\n)", True),
        ("def order():\n    from crosstl.translator.codegen import wgsl_effects", True),
        ("import crosstl.translator.codegen.wgsl_effects", True),
        ("from ..semantics.wgsl_effects import order", False),
        ("from .wgsl_effects_table import ORDER", False),
        ("ORDER = 'wgsl_effects'", False),
    ],
)
def test_a_module_that_a_native_target_imports_runs_the_checks(
    tmp_path, statement, runs
):
    changed = f"{CODEGEN}/wgsl_effects.py"
    _tree(tmp_path, {changed: "", f"{CODEGEN}/metal_calls.py": statement + "\n"})
    assert bool(ci_native.native_jobs([changed], tmp_path)) is runs


def test_imports_through_other_languages_count_and_registries_do_not(tmp_path):
    changed = f"{CODEGEN}/wgsl_names.py"
    _tree(
        tmp_path,
        {
            changed: "from .wgsl_effects import order\n",
            f"{CODEGEN}/wgsl_effects.py": "from .wgsl_names import NAMES\n",
            f"{CODEGEN}/__init__.py": "from .wgsl_effects import order\n",
        },
    )
    assert ci_native.native_jobs([changed], tmp_path) == ()
    _tree(tmp_path, {f"{CODEGEN}/hlsl_calls.py": "from .wgsl_effects import order\n"})
    assert ci_native.native_jobs([changed], tmp_path) == ci_native.NATIVE_JOBS


def test_native_jobs_are_legs_of_the_workflow():
    legs = ci_legs.workflow_legs(yaml.safe_load(WORKFLOW.read_text()))
    assert set(ci_native.NATIVE_JOBS) <= set(legs)
    for name in ci_native.NATIVE_JOBS:
        # Neither the plan nor a job that builds MLX sources delays the checks.
        assert JOBS[name]["needs"] == "ci-plan"
        assert JOBS[name]["if"] == ci_conditions.job_condition(name)
        assert name in JOBS["result"]["needs"]


def test_a_group_without_the_full_tier_skips_every_step_that_reads_mlx():
    steps = JOBS["portable-host"]["steps"]
    prepare = next(step for step in steps if step.get("id") == "pinned-upstream")
    assert ci_native.FULL_TIER in prepare["if"]
    position = steps.index(prepare)
    assert "mlx-upstream" not in str(steps[:position])
    *pinned, evidence = steps[position + 1 :]
    needed = {"pinned-upstream"}
    for step in pinned:
        succeeded = set(
            re.findall(r"steps\.([\w-]+)\.outcome == 'success'", step["if"])
        )
        assert succeeded and succeeded <= needed, step["name"]
        assert "||" not in step["if"], step["name"]
        if "id" in step:
            needed.add(step["id"])
    assert evidence["if"] == "always()"


def test_the_porting_job_runs_no_step_that_only_tests_the_translator():
    """Keep these steps in ``translator-native``, which runs before a merge."""
    for step in JOBS["mlx-metal-porting"]["steps"]:
        files = re.findall(r"\S*tests/[\w/]+\.py", step.get("run", ""))
        reads_mlx = "MLX_ROOT" in str(step.get("env")) or "demos/" in str(files)
        assert not files or reads_mlx, step["name"]
    assert "fetch_upstream" not in str(JOBS["translator-native"]["steps"])
