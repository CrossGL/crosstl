"""Namespace-scope Metal variables: qualified references and same-named members of different namespaces."""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.backend.Metal.namespace_scope_variables import MetalNamespaceLookupError
from tests.kernel_value_helpers import kernel_values

KERNEL_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""


def _translate(tmp_path, body, backend="opengl"):
    source = tmp_path / "unit.metal"
    source.write_text(KERNEL_HEADER + body, encoding="utf-8")
    return crosstl.translate(str(source), backend=backend, format_output=False)


def _compile_glsl(tmp_path, glsl):
    glslang = shutil.which("glslangValidator")
    if glslang is None:
        pytest.skip("glslangValidator is not installed")
    shader = tmp_path / "unit.comp"
    shader.write_text(glsl, encoding="utf-8")
    result = subprocess.run(
        [glslang, "-S", "comp", str(shader)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_qualified_reference_binds_to_namespace_constant(tmp_path):
    glsl = _translate(
        tmp_path,
        """
        namespace outer { namespace inner {
        constant constexpr uint COUNT = 4;
        } }
        struct Params { uint sizes[outer::inner::COUNT]; };
        kernel void k(device uint* o [[buffer(0)]], constant Params& p [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
            uint total = 0;
            for (uint d = 0; d < outer::inner::COUNT; ++d) total += p.sizes[d];
            o[i] = total + ::outer::inner::COUNT;
        }
        """,
    )
    assert "u3a" not in glsl
    assert "uint sizes[4];" in glsl
    assert "(d < COUNT)" in glsl
    _compile_glsl(tmp_path, glsl)


def test_namespace_alias_and_relative_qualification_bind(tmp_path):
    glsl = _translate(
        tmp_path,
        """
        namespace outer { namespace inner { constant constexpr int COUNT = 4; } }
        namespace short_name = outer::inner;
        namespace outer { inline int twice() { return 2 * inner::COUNT; } }
        kernel void k(device int* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
            o[i] = short_name::COUNT + outer::twice();
        }
        """,
    )
    assert "u3a" not in glsl
    assert "return (2 * COUNT);" in glsl
    assert "(COUNT + twice())" in glsl


def test_same_named_constants_of_different_namespaces_stay_distinct(tmp_path):
    glsl = _translate(
        tmp_path,
        """
        namespace first { constant constexpr int COUNT = 2; inline int scaled(int x) { return x * COUNT; } }
        namespace second { constant constexpr int COUNT = 3; constant constexpr int TWICE = 2 * COUNT; }
        constant constexpr int COUNT = 5;
        kernel void k(device int* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
            o[i] = first::scaled(1) + first::COUNT + second::COUNT + second::TWICE + COUNT;
        }
        """,
    )
    assert "const int first_COUNT = 2;" in glsl
    assert "const int second_COUNT = 3;" in glsl
    assert "const int COUNT = 5;" in glsl
    assert "const int TWICE = (2 * second_COUNT);" in glsl
    assert "return (x * first_COUNT);" in glsl
    assert "((((scaled(1) + first_COUNT) + second_COUNT) + TWICE) + COUNT)" in glsl
    _compile_glsl(tmp_path, glsl)


def test_local_declaration_hides_same_named_namespace_constants(tmp_path):
    glsl = _translate(
        tmp_path,
        """
        namespace first { constant constexpr int COUNT = 2; }
        namespace second { constant constexpr int COUNT = 3; }
        inline int pick(int COUNT) { return COUNT + 1; }
        kernel void k(device int* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
            int COUNT = first::COUNT;
            for (int COUNT_2 = 0; COUNT_2 < 1; ++COUNT_2) { COUNT += second::COUNT; }
            o[i] = pick(COUNT);
        }
        """,
    )
    assert "return (COUNT + 1);" in glsl
    assert "int COUNT = first_COUNT;" in glsl
    assert "COUNT += second_COUNT;" in glsl
    _compile_glsl(tmp_path, glsl)


def test_using_directive_selects_namespace_for_unqualified_use(tmp_path):
    glsl = _translate(
        tmp_path,
        """
        namespace first { constant constexpr int COUNT = 2; }
        namespace second { constant constexpr int COUNT = 3; }
        using namespace second;
        kernel void k(device int* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
            o[i] = COUNT;
        }
        """,
    )
    assert "o[i] = second_COUNT;" in glsl


def test_generated_name_avoids_existing_identifier(tmp_path):
    glsl = _translate(
        tmp_path,
        """
        namespace first { constant constexpr int COUNT = 2; }
        constant constexpr int COUNT = 5;
        constant constexpr int first_COUNT = 7;
        kernel void k(device int* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
            o[i] = first::COUNT + first_COUNT + COUNT;
        }
        """,
    )
    assert "const int first_COUNT_2 = 2;" in glsl
    assert "((first_COUNT_2 + first_COUNT) + COUNT)" in glsl


def test_ambiguous_unqualified_use_is_refused(tmp_path):
    with pytest.raises(MetalNamespaceLookupError) as exc_info:
        _translate(
            tmp_path,
            """
            namespace first { constant constexpr int COUNT = 2; }
            namespace second { constant constexpr int COUNT = 3; }
            using namespace first;
            using namespace second;
            kernel void k(device int* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
                o[i] = COUNT;
            }
            """,
            backend="cgl",
        )
    assert exc_info.value.candidates == ("first::COUNT", "second::COUNT")


def test_constant_import_is_visible_only_inside_its_block(tmp_path):
    glsl = _translate(
        tmp_path,
        """
        namespace outer { constant constexpr float K = 17.0f; }
        using namespace outer;
        namespace box {
            namespace inner { constant constexpr float K = 3.0f; }
            inline float pick() {
                float before = K;
                float inside;
                { using namespace inner; inside = K; }
                return before + inside + K;
            }
        }
        kernel void k(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
            o[i] = box::pick();
        }
        """,
    )
    assert "float before = outer_K;" in glsl
    assert "inside = box_inner_K;" in glsl
    assert "return ((before + inside) + outer_K);" in glsl
    _compile_glsl(tmp_path, glsl)


def test_later_directive_does_not_change_an_earlier_constant_reference(tmp_path):
    glsl = _translate(
        tmp_path,
        """
        namespace outer { constant constexpr int COUNT = 17; }
        using namespace outer;
        namespace box {
            namespace inner { constant constexpr int COUNT = 3; }
            inline int first() { return COUNT; }
            using namespace inner;
            inline int last() { return COUNT; }
        }
        kernel void k(device int* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
            o[i] = box::first() * 100 + box::last();
        }
        """,
    )
    assert "return outer_COUNT;" in glsl
    assert "return box_inner_COUNT;" in glsl
    _compile_glsl(tmp_path, glsl)


def test_sibling_blocks_can_import_different_constants_of_the_same_name(tmp_path):
    glsl = _translate(
        tmp_path,
        """
        namespace first { constant constexpr int COUNT = 2; }
        namespace second { constant constexpr int COUNT = 3; }
        kernel void k(device int* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
            int a, b;
            { using namespace first; a = COUNT; }
            { using namespace second; b = COUNT; }
            o[i] = a * 100 + b;
        }
        """,
    )
    assert "a = first_COUNT;" in glsl
    assert "b = second_COUNT;" in glsl
    _compile_glsl(tmp_path, glsl)


@pytest.mark.parametrize(
    "body",
    [
        "o[i] = COUNT; using namespace first;",
        "{ using namespace first; } o[i] = COUNT;",
        "using namespace first; using namespace second; o[i] = COUNT;",
    ],
    ids=["before", "outside", "ambiguous"],
)
def test_constant_lookup_requires_one_visible_import(tmp_path, body):
    with pytest.raises(MetalNamespaceLookupError) as exc_info:
        _translate(
            tmp_path,
            f"""
            namespace first {{ constant constexpr int COUNT = 2; }}
            namespace second {{ constant constexpr int COUNT = 3; }}
            kernel void k(device int* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {{
                {body}
            }}
            """,
            backend="cgl",
        )
    assert exc_info.value.candidates == ("first::COUNT", "second::COUNT")


@pytest.mark.parametrize("target", ["vulkan", "opengl", "directx"])
def test_qualified_objects_ignore_local_names_and_later_namespaces(tmp_path, target):
    source = KERNEL_HEADER + """
    constant constexpr uint token = 29u;
    namespace source { constant constexpr uint token = 17u; }
    namespace box {
        inline float before() { return float(source::token); }
        namespace source { constant constexpr ushort token = 9u; }
        inline float pick(uint token) {
            return 10000 * float(::source::token) + 1000 * float(source::token)
                 + 100 * float(token) + 10 * float(sizeof(::source::token))
                 + float(sizeof(source::token));
        }
        inline float init() {
            uint token = ::token + 2u;
            return float(token);
        }
    }
    kernel void probe(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
        out[i] = box::before();
        out[i + 1u] = box::pick(3u);
        out[i + 2u] = box::init();
    }
    """
    (values,) = kernel_values(
        tmp_path, source, target, [("f", [-1.0, -1.0, -1.0, 41.0])], 1
    )
    assert values == [17.0, 179342.0, 31.0, 41.0]


def test_an_imported_constant_keeps_its_binding_inside_and_outside_a_block(tmp_path):
    glsl = _translate(
        tmp_path,
        """
        namespace source { constant constexpr uint token = 17u; }
        using source::token;
        inline uint before() { return token; }
        kernel void k(device uint* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
            uint source_token = 1u;
            uint sum = before();
            {
                uint token = 3u;
                sum += source::token + token;
            }
            o[i] = sum + token + source_token;
        }
        """,
    )
    assert "const uint source_token_2 = 17u;" in glsl
    assert "return source_token_2;" in glsl
    assert "sum += (source_token_2 + token);" in glsl
    assert "((sum + source_token_2) + source_token)" in glsl
    _compile_glsl(tmp_path, glsl)


def test_a_nearer_type_hides_an_outer_object_in_a_layout_query(tmp_path):
    glsl = _translate(
        tmp_path,
        """
        namespace source { constant constexpr uint token = 17u; }
        namespace box {
            namespace source { using token = ushort; }
            inline float pick() { return float(sizeof(source::token)); }
        }
        kernel void k(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
            o[i] = box::pick();
        }
        """,
    )
    assert "return float(2);" in glsl
    _compile_glsl(tmp_path, glsl)


def test_a_shadowed_qualified_use_does_not_resolve_an_ambiguous_import(tmp_path):
    with pytest.raises(MetalNamespaceLookupError) as caught:
        _translate(
            tmp_path,
            """
            namespace first { constant constexpr uint token = 1u; }
            namespace second { constant constexpr uint token = 2u; }
            using namespace first;
            using namespace second;
            inline uint pick(uint token) { return first::token + token; }
            kernel void k(device uint* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
                o[i] = token + pick(3u);
            }
            """,
            backend="cgl",
        )
    assert caught.value.candidates == ("first::token", "second::token")


def test_relative_and_global_aliases_reach_different_objects(tmp_path):
    glsl = _translate(
        tmp_path,
        """
        namespace library { constant constexpr uint token = 17u; }
        namespace choice = library;
        namespace box {
            namespace library { constant constexpr uint token = 9u; }
            namespace choice = library;
            inline uint pick() { return ::choice::token * 100u + choice::token; }
        }
        kernel void k(device uint* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
            o[i] = box::pick();
        }
        """,
    )
    assert "((library_token * 100u) + box_library_token)" in glsl
    _compile_glsl(tmp_path, glsl)
