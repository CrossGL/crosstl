import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

import crosstl.translator.codegen as codegen

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "examples" / "test.py"


def load_examples_test_module():
    spec = importlib.util.spec_from_file_location("examples_test_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_example_catalog_covers_all_committed_source_examples():
    module = load_examples_test_module()
    catalog_paths = {
        module.EXAMPLES_ROOT / category / example
        for category, examples in module.EXAMPLES_BY_CATEGORY.items()
        for example in examples
    }
    source_paths = {
        path
        for path in module.EXAMPLES_ROOT.glob("*/*.cgl")
        if path.parent.name != "output"
    }

    assert catalog_paths == source_paths


def test_backend_compatibility_and_rejections_reference_scheduled_examples():
    module = load_examples_test_module()

    assert set(module.BACKEND_COMPATIBILITY) == set(module.EXAMPLES_BY_CATEGORY)
    for category, backends in module.BACKEND_COMPATIBILITY.items():
        assert set(backends) <= set(module.BACKENDS), category
    assert set(module.EXPECTED_REJECTIONS) <= set(module.scheduled_cases())


def test_examples_runner_schedules_all_registered_backend_targets():
    module = load_examples_test_module()

    assert set(module.BACKENDS) == set(codegen.backend_names())


def test_validate_generated_output_rejects_internal_ast_repr(tmp_path):
    module = load_examples_test_module()
    output = tmp_path / "shader.mojo"
    output.write_text(
        "// generated\n"
        + ("x" * 120)
        + "\nvar tile: float[IdentifierNode(name=TILE_SIZE)]\n",
        encoding="utf-8",
    )

    assert (
        module.validate_generated_output(output)
        == "Output contains internal AST representation: IdentifierNode("
    )


def test_generic_pattern_matching_cli_reports_documented_generic_gaps():
    source = ROOT / "examples" / "advanced" / "GenericPatternMatching.cgl"
    expected_diagnostics = {
        # CUDA and HIP declare only kernels and refuse the example's vertex and fragment entries.
        "cuda": "CUDA target does not support shader stage(s): fragment, vertex",
        "hip": "HIP target does not support shader stage(s): fragment, vertex",
    }

    for backend, diagnostic in expected_diagnostics.items():
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "crosstl._crosstl",
                "translate",
                str(source),
                "--backend",
                backend,
                "--no-format",
                "--output",
                "-",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        combined_output = result.stdout + result.stderr

        assert result.returncode != 0
        assert diagnostic in combined_output


@pytest.fixture
def one_example(monkeypatch, tmp_path):
    """Point the runner at a single graphics example and the Metal backend."""
    module = load_examples_test_module()
    examples_root = tmp_path / "examples"
    source = examples_root / "graphics" / "SimpleShader.cgl"
    source.parent.mkdir(parents=True)
    source.write_text("shader SimpleShader {}", encoding="utf-8")

    monkeypatch.setattr(module, "EXAMPLES_ROOT", examples_root)
    monkeypatch.setattr(
        module, "EXAMPLES_BY_CATEGORY", {"graphics": ["SimpleShader.cgl"]}
    )
    monkeypatch.setattr(module, "BACKENDS", {"metal": ".metal"})
    monkeypatch.setattr(module, "BACKEND_COMPATIBILITY", {"graphics": ["metal"]})
    monkeypatch.setattr(module, "EXPECTED_REJECTIONS", {})
    return module


def write_valid_output(input_path, backend, save_shader=None):
    assert Path(input_path).is_absolute()
    assert backend == "metal"
    Path(save_shader).write_text("//" + ("x" * 120), encoding="utf-8")
    return "x" * 120


def refuse(*args, **kwargs):
    raise ValueError("forced rejection")


def test_main_is_independent_of_current_working_directory(
    one_example, monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(one_example.crosstl, "translate", write_valid_output)

    assert one_example.main([]) == 0
    assert (
        one_example.EXAMPLES_ROOT
        / "output"
        / "metal"
        / "graphics"
        / "SimpleShader.metal"
    ).exists()


def test_main_can_write_outputs_outside_committed_examples_tree(
    one_example, monkeypatch, tmp_path
):
    output_root = tmp_path / "generated"
    monkeypatch.setattr(one_example.crosstl, "translate", write_valid_output)

    assert one_example.main(["--output-root", str(output_root)]) == 0
    assert (output_root / "metal" / "graphics" / "SimpleShader.metal").exists()
    assert not (one_example.EXAMPLES_ROOT / "output").exists()


def test_main_fails_on_any_unexpected_rejection(one_example, monkeypatch, capsys):
    monkeypatch.setattr(one_example.crosstl, "translate", refuse)

    assert one_example.main([]) == 1
    captured = capsys.readouterr()
    assert "0 passed, 0 rejected as expected, 1 failed" in captured.out
    assert (
        "graphics/SimpleShader -> metal: ValueError: forced rejection" in captured.err
    )


def test_main_fails_on_output_that_does_not_validate(one_example, monkeypatch, capsys):
    def write_small_output(input_path, backend, save_shader=None):
        Path(save_shader).write_text("//", encoding="utf-8")

    monkeypatch.setattr(one_example.crosstl, "translate", write_small_output)

    assert one_example.main([]) == 1
    assert "Output file too small" in capsys.readouterr().err


@pytest.fixture
def listed_case(one_example):
    one_example.EXPECTED_REJECTIONS[("graphics", "SimpleShader", "metal")] = (
        "project.translate.metal-stage-unsupported"
    )
    return one_example


def test_main_accepts_a_listed_rejection(listed_case, monkeypatch, capsys):
    def refuse_stage(*args, **kwargs):
        error = ValueError("the target cannot express it")
        error.project_diagnostic_code = "project.translate.metal-stage-unsupported"
        raise error

    monkeypatch.setattr(listed_case.crosstl, "translate", refuse_stage)
    assert listed_case.main([]) == 0
    assert "0 passed, 1 rejected as expected, 0 failed" in capsys.readouterr().out


def test_main_fails_when_a_listed_rejection_translates(
    listed_case, monkeypatch, capsys
):
    monkeypatch.setattr(listed_case.crosstl, "translate", write_valid_output)
    assert listed_case.main([]) == 1
    assert "delete its EXPECTED_REJECTIONS entry" in capsys.readouterr().err


@pytest.mark.parametrize(
    "error,code",
    [
        (AssertionError("crash"), None),
        (PermissionError("save failed"), None),
        (ValueError("untyped"), None),
        (ValueError("wrong diagnostic"), "project.translate.unrelated"),
    ],
)
def test_listed_rejection_cannot_hide_a_failure(
    listed_case, monkeypatch, capsys, error, code
):
    if code:
        error.project_diagnostic_code = code

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(listed_case.crosstl, "translate", fail)
    assert listed_case.main([]) == 1
    report = capsys.readouterr()
    assert "0 rejected as expected, 1 failed" in report.out
    assert str(error) in report.err


def test_previous_output_cannot_stand_in_for_an_unwritten_shader(
    one_example, monkeypatch, tmp_path, capsys
):
    old = tmp_path / "metal/graphics/SimpleShader.metal"
    old.parent.mkdir(parents=True)
    old.write_text("x" * 120, encoding="utf-8")
    monkeypatch.setattr(one_example.crosstl, "translate", lambda *a, **kw: "returned")
    assert one_example.main(["--output-root", str(tmp_path)]) == 1
    assert "did not write SimpleShader.metal" in capsys.readouterr().err
    assert old.read_text(encoding="utf-8") == "x" * 120


@pytest.mark.parametrize(
    "names", [(), ("first",), ("first", "unexpected"), ("first", "second")]
)
def test_every_repeated_stage_needs_its_own_output(
    one_example, monkeypatch, tmp_path, names
):
    def split(*args, **kwargs):
        raise one_example.OpenGLRepeatedStageEntryError("compute", ("first", "second"))

    def translate_entries(source, backend, entries):
        assert entries == ["first", "second"]
        return {name: "x" * 120 for name in names}

    monkeypatch.setattr(one_example.crosstl, "translate", split)
    monkeypatch.setattr(one_example.crosstl, "translate_entries", translate_entries)
    monkeypatch.setattr(one_example, "BACKENDS", {"opengl": ".glsl"})
    monkeypatch.setattr(one_example, "BACKEND_COMPATIBILITY", {"graphics": ["opengl"]})
    complete = names == ("first", "second")
    assert one_example.main(["--output-root", str(tmp_path)]) == int(not complete)
    outputs = sorted((tmp_path / "opengl/graphics").glob("*.glsl"))
    assert [p.name for p in outputs] == (
        ["SimpleShader.first.glsl", "SimpleShader.second.glsl"] if complete else []
    )
