"""Typedefs with several declarators, a tag or an array type, and second names of enumerations."""

import pytest

import crosstl
from crosstl.backend.Metal.typedef_declarators import (
    MetalArrayAliasUnsupportedError,
    normalize_typedef_declarators,
)

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"


def _translate(tmp_path, source, backend="metal"):
    path = tmp_path / "typedefs.metal"
    path.write_text(HEADER + source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def test_structure_with_several_names_and_a_tag(tmp_path):
    output = _translate(
        tmp_path,
        """
typedef struct RayTag { float t; } *RayPointer, Ray, Hit, Pair[2];
kernel void go(device float* o [[buffer(0)]], constant RayTag* rays [[buffer(1)]],
               constant struct RayTag& first [[buffer(2)]]) {
  RayTag r; r.t = 1;
  Hit h = r;
  thread RayPointer p = &h;
  Pair both; both[1] = r;
  o[0] = p->t + rays[1].t + first.t + both[1].t;
}
""",
    )
    assert output.count("struct ") == 1 and "struct Ray {" in output
    assert "constant Ray* rays" in output and "constant Ray& first" in output
    assert "Ray h = r;" in output
    assert "thread Ray* p = &h;" in output
    assert "Ray both[2];" in output


def test_variable_that_hides_the_tag_keeps_its_name(tmp_path):
    output = _translate(
        tmp_path,
        """
typedef struct light { float t; } Light;
kernel void go(device float* o [[buffer(0)]]) { Light light; light.t = 1; o[0] = 2 * light.t; }
""",
    )
    assert "Light light;" in output and "2 * light.t" in output


def test_scalar_typedef_with_several_names(tmp_path):
    output = _translate(
        tmp_path,
        """
typedef float Real, Weights[4], Grid[2][3];
typedef vec<float, 2> Pair;
kernel void go(device Real* o [[buffer(0)]], device Pair* p [[buffer(1)]]) {
  Weights w; Grid g; w[3] = p[0].x; g[1][2] = 1; o[0] = w[3] + g[1][2];
}
""",
    )
    assert "device float* o" in output and "device float2* p" in output
    assert "float w[4];" in output and "float g[2][3];" in output


def test_array_name_becomes_the_declarator_it_stands_for(tmp_path):
    output = _translate(
        tmp_path,
        """
using Row = float[3];
typedef Row Grid[2];
struct Block { Grid one, two[4]; };
inline float corner(thread const Grid& g, thread Row r) { return g[1][2] + r[0]; }
kernel void go(device float* o [[buffer(0)]], constant Block& b [[buffer(1)]]) {
  const Row start = {1, 2, 3};
  Grid g, many[5];
  g[1][2] = start[1];
  many[4][1][2] = b.two[3][1][0];
  o[0] = corner(g, many[4][1]) + float(sizeof(Grid));
}
""",
    )
    assert "float one[2][3];" in output and "float two[4][2][3];" in output
    assert "float g[2][3], float r[3])" in output.replace("thread ", "").replace(
        "const ", ""
    )
    assert "const float start[3] = {1, 2, 3};" in output
    assert "float many[5][2][3];" in output


def test_array_name_inside_a_class_template_follows_its_parameters(tmp_path):
    output = _translate(
        tmp_path,
        """
template <typename T, int N> struct Buffer {
  typedef T Storage[N];
  Storage values;
  T first() thread { Storage copy; copy[0] = values[0]; return copy[0]; }
};
kernel void go(device float* o [[buffer(0)]]) {
  Buffer<float, 6> b; b.values[0] = 2; o[1] = b.first();
}
""",
    )
    assert "float values[6];" in output and "float copy[6];" in output


@pytest.mark.parametrize(
    "use, expected",
    (
        ("device Weights* o [[buffer(0)]]) { o[1][0] = 1; }", "o[4] = 1;"),
        (
            "device float* o [[buffer(0)]]) { Weights a = {}, *b = &a; o[0] = (*b)[1]; }",
            "thread float* b = &a[0];",
        ),
        (
            "device float* o [[buffer(0)]]) { o[0] = (*(device Weights*)o)[1]; }",
            "(reinterpret_cast<device float*>(o))[1]",
        ),
    ),
)
def test_pointer_to_an_array_name_points_to_its_elements(tmp_path, use, expected):
    output = _translate(tmp_path, f"typedef float Weights[4];\nkernel void go({use}\n")
    assert expected in output


def test_unused_alias_of_an_array_type_is_dropped(tmp_path):
    output = _translate(
        tmp_path,
        "using Grid = int[2][3];\nkernel void go(device float* o [[buffer(0)]]) { o[0] = 1; }\n",
    )
    assert "o[0] = 1" in output


@pytest.mark.parametrize(
    "use",
    (
        "device float* o [[buffer(0)]]) { thread Weights** b; o[0] = (**b)[1]; }",
        "device float* o [[buffer(0)]]) { o[0] = (*reinterpret_cast<device Weights*>(o))[1]; }",
    ),
)
def test_array_name_without_a_declarator_for_its_extents_is_refused(tmp_path, use):
    with pytest.raises(MetalArrayAliasUnsupportedError, match="'Weights'"):
        _translate(tmp_path, f"typedef float Weights[4];\nkernel void go({use}\n")


@pytest.mark.parametrize(
    "declaration",
    (
        "typedef enum { Off, On } Mode, State;",
        "typedef enum State { Off, On } Mode;",
        "enum Mode { Off, On }; typedef Mode State;",
        "enum Mode { Off, On }; using State = Mode;",
    ),
)
def test_second_name_of_an_enumeration(tmp_path, declaration):
    output = _translate(
        tmp_path,
        declaration + """
inline float weight(State s) { return s == On ? 1 : 2; }
kernel void go(device float* o [[buffer(0)]]) { Mode m = Off; State s = On; o[0] = weight(s) + weight(m); }
""",
    )
    assert "int s = Mode_On;" in output and "int m = Mode_Off;" in output
    assert "State" not in output


def test_scoped_enumeration_through_its_second_name(tmp_path):
    output = _translate(
        tmp_path,
        """
enum class Mode : uint { Off, On }; using State = Mode;
kernel void go(device float* o [[buffer(0)]]) { State s = State::On; o[0] = uint(s); }
""",
    )
    assert "s = Mode_On;" in output


def test_source_with_plain_typedefs_is_unchanged():
    source = (
        "typedef float Real;\ntypedef struct { float a, b; } P;\n// typedef float V[4];\n"
        "typedef metal::vec<float, 2> V;\nusing R = Real;\n"
    )
    assert normalize_typedef_declarators(source) == source


@pytest.mark.parametrize(
    "declaration",
    [
        "using Word = unsigned int;",
        "typedef unsigned int Word;",
        "template<typename T> using Id = T; using Word = Id<uint>;",
    ],
)
def test_keep_an_alias_across_an_import_of_a_same_named_enum(declaration):
    code = normalize_typedef_declarators(f"""
        namespace base {{ {declaration} }}
        using namespace base;
        namespace box {{
            namespace child {{ enum class Word : ushort {{ item = 1 }}; }}
            inline float pick() {{
                using Saved = Word;
                using namespace child;
                return float(sizeof(Saved));
            }}
        }}
    """)
    assert "using Saved = Word;" in code
    assert "sizeof(Saved)" in code


def test_an_import_outside_the_scope_does_not_block_an_enum_alias_rewrite():
    code = normalize_typedef_declarators("""
        namespace base { enum class Word : uint { item = 17 }; }
        using namespace base;
        namespace child { using Word = ushort; }
        inline float pick() { using Saved = Word; return float(uint(Saved::item)); }
        namespace elsewhere { using namespace child; }
    """)
    assert "Word::item" in code
    assert "Saved" not in code
