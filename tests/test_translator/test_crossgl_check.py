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


@pytest.mark.parametrize(
    "arguments, count", [("", 0), ("1.0, 2.0", 2), ("1.0, 2.0, 3.0, 4.0, 5.0", 5)]
)
def test_call_must_fit_an_overload_before_generation(
    tmp_path, monkeypatch, arguments, count
):
    from crosstl import _crosstl

    def unexpected(*args, **kwargs):
        pytest.fail("the generator received an invalid call")

    monkeypatch.setattr(_crosstl, "_generate_target_code", unexpected)
    source = program(
        f"fin[i] = pick({arguments});",
        "float pick(float x) { return x; } "
        "float pick(float x, float y, float z, float w = 0.0) { return x+y+z+w; }",
    )
    path = tmp_path / "count.cgl"
    path.write_text(source)
    for action in (
        lambda: crosstl.check(source),
        lambda: crosstl.translate(path, "directx"),
        lambda: crosstl.translate(path, "opengl"),
    ):
        with pytest.raises(TranslationDiagnostic) as error:
            action()
        diagnostic = error.value
        assert (
            diagnostic.project_diagnostic_code
            == "project.translate.crossgl-argument-count"
        )
        assert diagnostic.function_name == "pick"
        assert diagnostic.argument_count == count
        assert diagnostic.accepted_counts == (1, 3, 4)


@pytest.mark.parametrize("arguments", ["", "1.0", "1.0, 2.0"])
def test_empty_call_and_trailing_defaults(arguments):
    crosstl.check(
        program(
            f"fin[i] = pick({arguments});",
            "float pick() { return 1.0; } "
            "float pick(float x, float y = 0.0) { return x+y; }",
        )
    )


def test_builtin_count_can_differ_from_user_overload():
    crosstl.check(
        program(
            "fin[i] = clamp(fin[i], 0.0, 1.0) + clamp(fin[i]);",
            "float clamp(float x) { return x; }",
        )
    )


@pytest.mark.parametrize(
    "expression, accepted",
    [
        ("abs()", (1,)),
        ("sqrt(1.0, 2.0)", (1,)),
        ("dot(outp[i])", (2,)),
        ("atan(1.0, 2.0, 3.0)", (1, 2)),
        ("mix(1.0, 2.0)", (3,)),
    ],
)
def test_math_calls_report_the_same_counts_before_generation(
    tmp_path, expression, accepted
):
    source = program(f"fin[i] = {expression};")
    path = tmp_path / "math.cgl"
    path.write_text(source)
    for action in (
        lambda: crosstl.check(source),
        lambda: crosstl.translate(path, "vulkan"),
        lambda: crosstl.translate(path, "metal"),
    ):
        with pytest.raises(TranslationDiagnostic) as error:
            action()
        assert (
            error.value.project_diagnostic_code
            == "project.translate.crossgl-argument-count"
        )
        assert error.value.accepted_counts == accepted
        assert error.value.function_name == expression.split("(")[0]


def test_atan_takes_one_or_two_arguments():
    crosstl.check(program("fin[i] = atan(fin[i]) + atan(fin[i], 1.0);"))


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_preserve_reflection_error_before_codegen(tmp_path, monkeypatch, target):
    from crosstl import _crosstl

    def unexpected(*args, **kwargs):
        pytest.fail("reflection arity should have been checked before generation")

    monkeypatch.setattr(_crosstl, "_generate_target_code", unexpected)
    path = tmp_path / "reflection.cgl"
    path.write_text(program("outp[i] = reflect(outp[i]);"))
    with pytest.raises(
        TranslationDiagnostic, match="reflect takes 2 arguments, got 1"
    ) as error:
        crosstl.translate(path, backend=target)
    assert error.value.code == f"project.translate.{target}-lowering-unsupported"


@pytest.mark.parametrize("arguments", ["", "fin[i], 1.0"])
def test_vulkan_still_checks_scalar_reference_counts(tmp_path, arguments):
    path = tmp_path / "reference.cgl"
    path.write_text(program(f"take({arguments});", "void take(float& x) { x = 1.0; }"))
    with pytest.raises(TranslationDiagnostic) as error:
        crosstl.translate(path, backend="vulkan")
    assert error.value.code == "project.translate.crossgl-argument-count"


@pytest.mark.parametrize(
    "arguments", ["", "keys, 2u", "keys, keys", "keys, (i + 2u)", "keys, i, 7u", "i, i"]
)
def test_vulkan_rejects_buffer_calls_without_enough_scratch_values(tmp_path, arguments):
    path = tmp_path / "reference.cgl"
    path.write_text(
        program(
            f"take({arguments});",
            "void take(StructuredBuffer<uint>& values) {uint n=values.Load(0u);}",
            "StructuredBuffer<uint> keys @binding(4);",
        )
    )
    with pytest.raises(TranslationDiagnostic) as error:
        crosstl.translate(path, backend="vulkan")
    assert error.value.code == "project.translate.crossgl-argument-count"


def test_vulkan_preserves_the_order_of_unbound_storage_call_effects(tmp_path):
    path = tmp_path / "effects.cgl"
    path.write_text("""
    shader Storage {
        RWStructuredBuffer<int> values @binding(0);
        void writeFixed(RWStructuredBuffer<int> data) { data.Store(0, 7); }
        compute { void main() {
            writeFixed(atomicAdd(values[1], 1), values, atomicAdd(values[2], 2));
        }}
    }
    """)
    code = crosstl.translate(path, backend="vulkan")
    constants = {
        line.split()[0]: line.split()[-1]
        for line in code.splitlines()
        if " = OpConstant " in line
    }
    adds = [line for line in code.splitlines() if "OpAtomicIAdd" in line]
    assert [constants[line.split()[-1]] for line in adds] == ["1", "2"]
    assert code.index(adds[-1]) < code.index("OpStore")


@pytest.mark.parametrize("target", ["vulkan", "directx"])
def test_only_vulkan_can_align_pointer_calls_with_scratch(tmp_path, target):
    path = tmp_path / "pointer.cgl"
    path.write_text("""
    shader Storage {
        compute {
            layout(set = 0, binding = 0) buffer float* values;
            void storeOne(float* data, uint index) { data[index] = 1.0; }
            void main() {
                uint scratch = 0u;
                storeOne(values, 1u, scratch);
            }
        }
    }
    """)
    if target == "vulkan":
        assert "OpStore" in crosstl.translate(path, backend=target)
    else:
        with pytest.raises(TranslationDiagnostic) as error:
            crosstl.translate(path, backend=target)
        assert error.value.code == "project.translate.crossgl-argument-count"


@pytest.mark.parametrize(
    "body, parameter, actual",
    [
        ("float x = pick(mat3(1.0));", "mat2", "mat3"),
        ("float x = pick(1.0);", "mat2", "float"),
        ("mat3x2 a; float x = pick(a);", "mat2x3", "mat3x2"),
        ("float x = pick(mat2(1.0));", "vec2", "mat2"),
        ("float x = pick(outp[i]);", "mat3", "vec3"),
        ("float x = pick(mat3(1.0));", "float", "mat3"),
        ("float x = pick(mat2x3(1.0) * mat4x2(1.0));", "mat2x3", "mat4x3"),
    ],
)
def test_call_rejects_incompatible_matrix_arguments_before_generation(
    tmp_path, body, parameter, actual
):
    source = program(body, f"float pick({parameter} x) {{ return 1.0; }}")
    path = tmp_path / "wrong_matrix.cgl"
    path.write_text(source)
    for check in (
        lambda: crosstl.check(source),
        lambda: crosstl.translate(str(path), backend="opengl"),
        lambda: crosstl.translate(str(path), backend="directx"),
    ):
        with pytest.raises(TranslationDiagnostic) as failure:
            check()
        error = failure.value
        assert (
            error.project_diagnostic_code
            == "project.translate.crossgl-invalid-argument"
        )
        assert error.argument_position == 1
        assert error.function_name == "pick"
        assert error.source_type == actual


def test_the_same_overload_must_match_matrix_and_vector_arguments():
    helpers = """
        float pick(mat2x3 x, vec3 y) { return y.x; }
        float pick(mat3x2 x, vec2 y) { return y.x; }
    """
    with pytest.raises(TranslationDiagnostic) as failure:
        crosstl.check(program("float x = pick(mat2x3(1.0), vec2(1.0));", helpers))
    assert (
        failure.value.project_diagnostic_code
        == "project.translate.crossgl-invalid-argument"
    )
    assert failure.value.argument_position == 2
    crosstl.check(program("float x = pick(mat3x2(1.0), vec2(1.0));", helpers))


def test_matrix_arguments_keep_constructors_products_and_scalar_splats():
    helpers = """
        float pick(mat2x3 x, vec3 y) { return y.x; }
        mat2x3 matrixValue() { return mat2x3(1.0); }
    """
    crosstl.check(
        program(
            """
        float a = pick(mat3(1.0) * mat2x3(1.0), 1.0);
        float b = pick(matrixValue(), vec3(1.0));
        float c = pick(mat2x3(1.0), vec3(2.0));
    """,
            helpers,
        )
    )


def test_global_matrix_argument_and_default_parameter():
    helpers = "float pick(mat2x3 x, float scale = 1.0) { return scale; }"
    crosstl.check(program("float x = pick(m);", helpers, "mat2x3 m;"))
    with pytest.raises(TranslationDiagnostic) as failure:
        crosstl.check(program("float x = pick(m);", helpers, "mat3x2 m;"))
    assert (
        failure.value.project_diagnostic_code
        == "project.translate.crossgl-invalid-argument"
    )
    assert failure.value.argument_position == 1
    assert failure.value.source_type == "mat3x2"


def test_overloads_with_different_shapes_can_return_a_matrix():
    helpers = """
        mat3 makeMatrix(float value) { return mat3(value); }
        mat2 makeMatrix(vec2 value) { return mat2(value.x); }
        float pick(mat3 x) { return 1.0; }
    """
    crosstl.check(program("float x = pick(makeMatrix(1.0));", helpers))


@pytest.mark.parametrize(
    "source, actual, expected",
    [
        (program("float f = mat2(1.0);"), "mat2", "float"),
        (program("", globals_="float f = mat3(1.0);"), "mat3", "float"),
        (program("mat3 m; float f; f = m;"), "mat3", "float"),
        (program("mat2 m; float f = -m;"), "mat2", "float"),
        (program("mat3 a[2]; float f = a[i];"), "mat3", "float"),
        (program("mat3 m; float f = i > 0u ? m : m;"), "mat3", "float"),
        (program("float f = transpose(mat3(1.0));"), "mat3", "float"),
        (
            program("mat2x3 m; mat2x3 n; n = transpose(m);"),
            "mat3x2",
            "mat2x3",
        ),
        (program("mat3 m; outp[i] = m;"), "mat3", "vec3"),
        (program("mat2 m; m = vec2(1.0);"), "vec2", "mat2"),
        (program("mat3x2 a; mat2x3 b; a = b;"), "mat2x3", "mat3x2"),
        (program("float f = mat2(1.0) * 2.0;"), "mat2", "float"),
        (
            program("mat3x4 m; m = mat2x3(1.0) * mat4x2(1.0);"),
            "mat4x3",
            "mat3x4",
        ),
        (program("", "float bad(mat2 m) { return m; }"), "mat2", "float"),
        (program("", "vec2 bad() { return mat2(1.0); }"), "mat2", "vec2"),
        (program("", "mat2 bad() { return vec2(1.0); }"), "vec2", "mat2"),
        (program("", "mat2 bad() { return mat3(1.0); }"), "mat3", "mat2"),
        (
            program("float f = get();", "mat3 get() { return mat3(1.0); }"),
            "mat3",
            "float",
        ),
    ],
)
def test_implicit_matrix_conversion_fails_before_generation(
    tmp_path, monkeypatch, source, actual, expected
):
    from crosstl import _crosstl

    def unused(*args, **kwargs):
        pytest.fail("invalid matrix conversion reached the generator")

    monkeypatch.setattr(_crosstl, "_generate_target_code", unused)
    path = tmp_path / "bad_conversion.cgl"
    path.write_text(source)
    for check in (
        lambda: crosstl.check(source),
        lambda: crosstl.translate(path, backend="opengl"),
        lambda: crosstl.translate(path, backend="directx"),
        lambda: crosstl.translate(path, backend="vulkan"),
    ):
        with pytest.raises(TranslationDiagnostic) as failure:
            check()
        error = failure.value
        assert (
            error.project_diagnostic_code
            == "project.translate.crossgl-invalid-conversion"
        )
        assert error.conversion_reason == "matrix-shape-mismatch"
        assert (error.source_type, error.target_type) == (actual, expected)


@pytest.mark.parametrize(
    "body",
    [
        "mat2 m; vec2 v; v *= m; v = m * v;",
        "mat2x3 a; mat4x2 b; mat4x3 c; c = a * b;",
        "mat2 m; m *= 2.0; m += m; mat2 n; n = m;",
        "mat3 m; float f = m[1][1]; vec3 v; v = m[1];",
        "vec2 v; float f = (mat2(1.0) * v).x;",
        "mat3 m; { float m = 1.0; fin[i] = m; } outp[i] = m * outp[i];",
        "mat2 m; m = get();",
        "mat2x3 m; mat3x2 n; n = transpose(m);",
        "mat2x3 m; vec2 v; v = transpose(m) * outp[i];",
    ],
)
def test_matrix_conversions_follow_the_result_shape(body):
    assert crosstl.check(program(body, "mat2 get() { return mat2(1.0); }")) is None


def test_transpose_overload_keeps_its_declared_result():
    source = program(
        "mat2 m; float f = transpose(m);",
        "float transpose(mat2 value) { return value[0][0]; }",
    )
    assert crosstl.check(source) is None


@pytest.mark.parametrize(
    "expression, count",
    [
        ("determinant(m, m)", 1),
        ("inverse()", 1),
        ("transpose(m, m)", 1),
        ("matrixCompMult(m)", 2),
        ("outerProduct(v)", 2),
    ],
)
def test_matrix_builtin_argument_count(expression, count):
    source = program(f"mat2 m; vec2 v; let result = {expression};")
    with pytest.raises(TranslationDiagnostic) as error:
        crosstl.check(source)
    assert (
        error.value.project_diagnostic_code
        == "project.translate.crossgl-argument-count"
    )
    assert error.value.accepted_counts == (count,)
    assert error.value.function_name == expression.split("(")[0]


@pytest.mark.parametrize(
    "expression, position, expected",
    [
        ("determinant(m)", 1, "a square matrix"),
        ("inverse(transpose(m))", 1, "a square matrix"),
        ("determinant(m + m)", 1, "a square matrix"),
        ("inverse(v)", 1, "a square matrix"),
        ("determinant(1.0)", 1, "a square matrix"),
        ("transpose(v)", 1, "a matrix"),
        ("matrixCompMult(m, n)", 2, "mat2x3"),
        ("matrixCompMult(m, v)", 2, "a matrix"),
        ("outerProduct(m, v)", 1, "a vector"),
        ("outerProduct(v, 1.0)", 2, "a vector"),
        ("determinant(outerProduct(v, v.xy))", 1, "a square matrix"),
        ("inverse(matrixCompMult(m, m))", 1, "a square matrix"),
        ("determinant(transpose(matrixCompMult(n, n)))", 1, "a square matrix"),
        ("matrixCompMult(n, outerProduct(v, v.xy))", 2, "mat3x2"),
        ("transpose(determinant(m * n))", 1, "a matrix"),
        ("outerProduct(v, inverse(n * m))", 2, "a vector"),
    ],
)
def test_matrix_builtin_requires_compatible_shapes_before_codegen(
    tmp_path, monkeypatch, expression, position, expected
):
    from crosstl import _crosstl

    def unused(*args, **kwargs):
        pytest.fail("invalid matrix operands reached code generation")

    monkeypatch.setattr(_crosstl, "_generate_target_code", unused)
    source = program(f"mat2x3 m; mat3x2 n; vec3 v; let result = {expression};")
    path = tmp_path / "bad_matrix_call.cgl"
    path.write_text(source)
    for action in (
        lambda: crosstl.check(source),
        lambda: crosstl.translate(path, backend="opengl"),
        lambda: crosstl.translate(path, backend="directx"),
        lambda: crosstl.translate(path, backend="vulkan"),
    ):
        with pytest.raises(TranslationDiagnostic, match=expected) as error:
            action()
        assert (
            error.value.project_diagnostic_code
            == "project.translate.crossgl-invalid-argument"
        )
        assert error.value.function_name == expression.split("(")[0]
        assert error.value.argument_position == position


def test_matrix_builtins_allow_rectangular_shapes_and_square_products():
    source = program("""
        mat2x3 m; mat3x2 n; vec3 v;
        mat3x2 t = transpose(m);
        mat2x3 p = matrixCompMult(m, transpose(n));
        mat2x3 q = outerProduct(v, v.xy);
        float d = determinant(m * n);
        mat2 r = inverse(n * m);
        mat2x3 h = matrixCompMult(m, outerProduct(v, v.xy));
        float a = determinant(transpose(outerProduct(v.xy, v.xy)));
        mat2 b = inverse(matrixCompMult(n * m, n * m));
    """)
    assert crosstl.check(source) is None


def test_matrix_builtin_checks_defer_to_source_overloads():
    helpers = """
        float determinant(mat2x3 m) { return m[0].x; }
        float inverse(float x, float y) { return x / y; }
    """
    source = program("mat2x3 m; float x = determinant(m) + inverse(1.0, 2.0);", helpers)
    assert crosstl.check(source) is None
