"""The public CrossGL front end shares diagnostics with ordinary translation."""

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic


def program(body, helpers="", globals_=""):
    return f"""shader Check {{
        {globals_}
        {helpers}
        compute {{
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            buffer float* fin;
            buffer vec3* outp;
            void main() {{ uint i = gl_GlobalInvocationID.x; {body} }}
        }}
    }}"""


def test_check_does_not_generate_a_shader(monkeypatch):
    from crosstl import _crosstl

    def unused(*args, **kwargs):
        pytest.fail("checking source must not run a target generator")

    monkeypatch.setattr(_crosstl, "_generate_target_code", unused)
    assert "check" in dir(crosstl) and "check" in crosstl.__all__
    assert crosstl.check(program("outp[i] = vec3(fin[i]);")) is None


@pytest.mark.parametrize(
    "body,code",
    [
        ("outp[i] = noSuchFunction(fin[i], true);", "undeclared-function"),
        ("Missing value;", "undeclared-type"),
        ("float x = vec3(1.0); outp[i] = vec3(x);", "crossgl-invalid-conversion"),
        ("float x; x = outp[i];", "crossgl-invalid-conversion"),
        ("vec2 x = outp[i];", "initializer-shape-mismatch"),
        ("let x = outp[i]; float f = x;", "crossgl-invalid-conversion"),
        ("float x = take(outp[i]);", "crossgl-invalid-argument"),
        ("float x = take(vec2(0.0));", "crossgl-invalid-argument"),
    ],
)
def test_checks_match_before_codegen(tmp_path, body, code, monkeypatch):
    from crosstl import _crosstl

    def unused(*args, **kwargs):
        pytest.fail("invalid CrossGL must be refused before generating target code")

    monkeypatch.setattr(_crosstl, "_generate_target_code", unused)
    source = program(body, "float take(float x) { return x; }")
    path = tmp_path / "bad.cgl"
    path.write_text(source)
    with pytest.raises(TranslationDiagnostic) as error:
        crosstl.check(source)
    expected = "project.translate." + code
    assert error.value.project_diagnostic_code == expected
    for backend in ("directx", "opengl", "vulkan", "metal", "rust", "wgsl"):
        with pytest.raises(TranslationDiagnostic) as refusal:
            crosstl.translate(path, backend=backend, format_output=False)
        assert refusal.value.project_diagnostic_code == expected, backend


@pytest.mark.parametrize(
    "source",
    [
        program("", "float wrong(vec4 v) { return v; }"),
        program("", globals_="float x = vec3(1.0);"),
        program("", globals_="const float x = vec3(1.0);"),
        program("float x = 1.0; { vec3 x = outp[i]; float y = x; }"),
        program("vec3 x; x = vec2(1.0);"),
        program("float x = v.xy;", globals_="vec3 v;"),
    ],
)
def test_bad_vector_conversion_identifies_both_shapes(source):
    with pytest.raises(TranslationDiagnostic, match="vec[234]") as error:
        crosstl.check(source)
    assert (
        error.value.project_diagnostic_code
        == "project.translate.crossgl-invalid-conversion"
    )


@pytest.mark.parametrize(
    "source",
    [
        program("float x = fin[i]; { vec3 x = outp[i]; outp[i] = x; } fin[i] = x;"),
        program("vec3 v = vec3(1.0); float x = v.x; outp[i] = vec3(x);"),
        program(
            "float x = pick(outp[i]);",
            "float pick(float a) { return a; } float pick(vec3 a) { return a.x; }",
        ),
        program(
            "vec3 v = twice(outp[i]);",
            "vec3 twice(vec3 x, float n = 2.0) { return x * n; }",
        ),
        program("vec3 v = vec3(fin[i]); outp[i] = v * 2.0;"),
        program("let v = outp[i]; fin[i] = dot(v, v);"),
        program("int x = 2; float f = x; outp[i] = vec3(f);"),
    ],
)
def test_valid_scalar_and_vector_expressions(source):
    crosstl.check(source)


def test_check_requires_source_text():
    with pytest.raises(TypeError, match="source"):
        crosstl.check(b"shader Bad {}")


@pytest.mark.parametrize(
    "body,helpers,globals_,position",
    [
        ("", "float pick(float x) { return x; }", "float x = pick(vec2(1.0));", 1),
        (
            "float x = pick(outp[i]);",
            "float pick(float x, int y=1) { return x; }",
            "",
            1,
        ),
        (
            "float x = pick(vec3(2.0), vec3(3.0));",
            "float pick(vec3 x, vec2 y) { return x.x; } float pick(vec2 x, vec3 y) { return y.x; }",
            "",
            2,
        ),
    ],
)
def test_an_overload_must_accept_the_whole_call(body, helpers, globals_, position):
    with pytest.raises(TranslationDiagnostic) as error:
        crosstl.check(program(body, helpers, globals_))
    assert (
        error.value.project_diagnostic_code
        == "project.translate.crossgl-invalid-argument"
    )
    assert error.value.function_name == "pick"
    assert error.value.argument_position == position


def test_selecting_one_entry_skips_dropped_helpers(tmp_path):
    shader = tmp_path / "selected.cgl"
    shader.write_text(
        program("outp[i] = vec3(1.0);", "float unused(vec3 x) { return x; }")
    )
    with pytest.raises(TranslationDiagnostic, match="vec3"):
        crosstl.check(shader.read_text())
    assert crosstl.translate(
        shader, backend="directx", entry_point="main", format_output=False
    )


def test_user_overload_does_not_hide_the_vector_builtin():
    crosstl.check(
        program(
            "fin[i] = dot(outp[i], outp[i]);",
            "float dot(float x, float y) { return x * y; }",
        )
    )


def test_crossgl_check_keeps_inferred_declarations_implicit():
    from crosstl.translator.semantics import check_crossgl_program
    from crosstl.translator.semantics.hub_types import iter_functions
    from crosstl.translator.source_registry import (
        SOURCE_REGISTRY,
        register_default_sources,
    )

    register_default_sources()
    tree = SOURCE_REGISTRY.get("cgl").parse(program("let a = outp[i]; outp[i] = a;"))
    main = next(fn for fn in iter_functions(tree) if fn.name == "main")
    declaration = next(
        node for node in main.body.statements if getattr(node, "name", None) == "a"
    )
    original = declaration.var_type
    check_crossgl_program(tree)
    assert declaration.var_type is original


def test_check_reports_an_undeclared_identifier_without_a_backend():
    with pytest.raises(TranslationDiagnostic) as error:
        crosstl.check(program("outp[i] = vec3(missing);"))
    assert (
        error.value.project_diagnostic_code == "project.translate.undeclared-identifier"
    )


def test_check_preserves_context_dependent_image_width():
    source = program("vec2 color = imageLoad(img, ivec2(0));", globals_="image2D img;")
    crosstl.check(source)


def test_existing_initializer_diagnostic_is_shared_for_matrix_shape(tmp_path):
    source = program("mat4 m = mat3(1.0);")
    shader = tmp_path / "matrix.cgl"
    shader.write_text(source)
    with pytest.raises(TranslationDiagnostic) as check:
        crosstl.check(source)
    with pytest.raises(TranslationDiagnostic) as translated:
        crosstl.translate(shader, backend="vulkan", format_output=False)
    assert (
        check.value.project_diagnostic_code
        == translated.value.project_diagnostic_code
        == "project.translate.initializer-shape-mismatch"
    )


def test_check_uses_only_the_requested_targets_builtins(monkeypatch):
    from crosstl import _crosstl

    def unused(*args, **kwargs):
        pytest.fail("target-aware checking must not generate a shader")

    monkeypatch.setattr(_crosstl, "_generate_target_code", unused)
    source = program("uint f = get_fence(&fin[i]);")
    for backend in ("opencl", " CL "):
        assert crosstl.check(source, backend=backend) is None
    for options in ({}, {"backend": "crossgl"}, {"backend": "spirv"}):
        with pytest.raises(TranslationDiagnostic) as caught:
            crosstl.check(source, **options)
        assert (
            caught.value.project_diagnostic_code
            == "project.translate.undeclared-function"
        )
    with pytest.raises(TranslationDiagnostic) as error:
        crosstl.check(program("float x = outp[i];"), backend="cl")
    assert (
        error.value.project_diagnostic_code
        == "project.translate.crossgl-invalid-conversion"
    )


def test_check_rejects_unrecognized_backend():
    with pytest.raises(ValueError, match="Unsupported backend"):
        crosstl.check(program(""), backend="opencl_typo")
    with pytest.raises(TypeError, match="backend"):
        crosstl.check(program(""), backend=3)
