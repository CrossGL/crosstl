"""Types of the arguments of a call to a Metal function template.

``scale(p->count, 2)`` instantiates ``scale<int>``, so the argument's type has to be known from its spelling. Members,
elements, library calls and most operators had no type, and names declared by ``int a = 3;``, by ``uint a, b;``, by a
``for`` or after a comparison were not found, so every target refused the program. Two shapes had a wrong type:
``static_cast<int>(i) * x`` was an ``int`` and ``float2(x, y).x`` a ``float2``.
"""

import shutil
import subprocess
import textwrap

import pytest

import crosstl
from crosstl.backend.Metal.preprocessor import MetalPreprocessor
from crosstl.project.metal_declaration_scopes import (
    scoped_statement_spans,
    statement_spans,
)
from crosstl.project.metal_expression_types import (
    MetalSourceTypes,
    MetalTypeEnvironment,
    metal_expression_type,
)
from tests.test_translator.test_slang_value_resizes import run_compute, run_tool

DECLARATIONS = """
#include <metal_stdlib>
using namespace metal;
struct Light { float4 color; float weights[4]; half3 tint; };
struct Params { int count; uint flags; Light key; Light lights[2]; float3x4 view; };
constant int TABLE[4] = {1, 2, 3, 4};
constant float2 CENTER = float2(0.5f, 0.5f);
float area(float2 size) { return size.x * size.y; }
Light make(float value);
"""
PARAMETERS = {
    "p": "constant Params*",
    "c": "constant Params&",
    "lights": "device const Light*",
    "data": "device const float*",
    "colors": "device float4*",
    "counters": "device atomic_uint*",
    "tex": "texture2d<half>",
    "shadow": "depth2d<float>",
    "s": "sampler",
    "i": "uint",
    "n": "int",
    "narrow": "ushort",
    "x": "float",
    "h": "half",
    "v": "float3",
    "q": "int3",
    "m": "float4x4",
    "local": "float[4]",
}
STRUCT_FIELDS = {
    "Light": {"color": "float4", "weights": "float[4]", "tint": "half3"},
    "Params": {
        "count": "int",
        "flags": "uint",
        "key": "Light",
        "lights": "Light[2]",
        "view": "float3x4",
    },
}
TYPES = {
    # Members and elements
    "p->count": "int",
    "p[0].flags": "uint",
    "(*p).count": "int",
    "c.key.color.x": "float",
    "c.key.color.zyx": "float3",
    "c.lights[1].weights[2]": "float",
    "lights[i].tint.rg": "half2",
    "lights[i + 1].color": "float4",
    "(lights + i)->color.w": "float",
    "colors[i][1]": "float",
    "m[2]": "float4",
    "p->view[1]": "float4",
    "m[2].xy": "float2",
    "*data": "float",
    "*(data + i)": "float",
    "local[2]": "float",
    "TABLE[i]": "int",
    "CENTER.y": "float",
    # Operators
    "x = n": "float",
    "x += n": "float",
    "n > 2 ? x : 1.0f": "float",
    "i > 2 && x < 1.0f": "bool",
    "v < 1.0f": "bool3",
    "!(v < x)": "bool3",
    "i == 1u": "bool",
    "data == data + 1": "bool",
    "c.flags >> 2": "uint",
    "narrow << 1": "int",
    "~narrow": "int",
    "q >> 1": "int3",
    "-narrow": "int",
    "i & 3u": "uint",
    "i++": "uint",
    "--n": "int",
    "n * x + 1": "float",
    "h * 2": "half",
    "h * x": "float",
    "x * v": "float3",
    "n - 1 < 3": "bool",
    "m * float4(v, 1.0f)": "float4",
    "p->view * v": "float4",
    "m * m": "float4x4",
    "x, n": "int",
    # Casts and constructions
    "static_cast<int>(i) * x": "float",
    "static_cast<int>(x)": "int",
    "(int)x": "int",
    "(uint)x + 1u": "uint",
    "(int)x * h": "half",
    "as_type<uint>(x)": "uint",
    "float2(x, 1).x": "float",
    "float2(x, 1)": "float2",
    "uint(x) % 4": "uint",
    "sizeof(Light)": "ulong",
    # Calls
    "area(CENTER)": "float",
    "area(CENTER) * v": "float3",
    "make(x).color.x": "float",
    "make(x)": "Light",
    "max(x, 2.0f)": "float",
    "metal::min(n, 3)": "int",
    "clamp(v, 0.0f, 1.0f)": "float3",
    "mix(v, v, x)": "float3",
    "fast::normalize(v)": "float3",
    "dot(v, v)": "float",
    "length(v.xy)": "float",
    "cross(v, v).z": "float",
    "any(v < x)": "bool",
    "isnan(v)": "bool3",
    "select(x, 1.0f, i > 2)": "float",
    "transpose(p->view)": "float4x3",
    "abs(n)": "int",
    "absdiff(n, 2)": "uint",
    "popcount(i)": "uint",
    "simd_sum(x)": "float",
    "atomic_load_explicit(&counters[i], memory_order_relaxed)": "uint",
    "atomic_fetch_add_explicit(counters + i, 1u, memory_order_relaxed)": "uint",
    "tex.read(uint2(0))": "half4",
    "tex.sample(s, CENTER).r": "half",
    "shadow.sample(s, CENTER)": "float",
    "tex.get_width()": "uint",
    # Literals
    "1": "int",
    "3u": "uint",
    "1.5": "float",
    "1e-3f": "float",
    "0.5h": "half",
    "4294967296": "long",
    "M_PI_F": "float",
}
# No exact type follows from the operands, or a target could not keep the conversion.
UNTYPED = (
    "unknown",
    "unknown.x",
    "p.count",
    "c->count",
    "c.missing",
    "v.w",
    "n[0]",
    "max(h, x)",
    "max(x, unknown)",
    "x << 1",
    "v * m",
    "v + q",
    "h ? unknown : x",
    "helper(x)",
    "Owner<int>::value",
    "tex.write(x, uint2(0))",
    "data - unknown",
)


def _environment():
    return MetalTypeEnvironment(
        PARAMETERS, MetalSourceTypes(DECLARATIONS, STRUCT_FIELDS)
    )


def _type(expression):
    return metal_expression_type(
        MetalPreprocessor(),
        expression,
        _environment(),
        {"area": "float", "make": "Light"},
    )


@pytest.mark.parametrize("expression,expected", TYPES.items(), ids=list(TYPES))
def test_the_type_of_an_expression(expression, expected):
    assert _type(expression) == expected


@pytest.mark.parametrize("expression", UNTYPED)
def test_an_expression_without_one_known_type_stays_untyped(expression):
    assert _type(expression) is None


@pytest.mark.parametrize(
    "expression,expected",
    [
        ("&data[i]", "const device float*"),
        ("&lights[i].color", "const device float4*"),
        ("&p->key.color", "constant float4*"),
        ("&c.count", "constant int*"),
        ("&local[1]", "thread float*"),
        ("data + i", "device const float*"),
        ("local + 1", "thread float*"),
    ],
)
def test_an_address_keeps_the_space_of_the_object(expression, expected):
    assert _type(expression) == expected


def test_a_source_function_hides_the_library_function():
    source = DECLARATIONS + "template <typename T> int dot(T a, T b) { return 1; }"
    environment = MetalTypeEnvironment(
        PARAMETERS, MetalSourceTypes(source, STRUCT_FIELDS)
    )

    assert metal_expression_type(MetalPreprocessor(), "dot(v, v)", environment, {}) is (
        None
    )


@pytest.mark.skipif(not shutil.which("xcrun"), reason="needs the Metal compiler")
def test_the_metal_compiler_gives_each_expression_the_same_type(tmp_path):
    # The type of a member of a returned structure is an rvalue reference ([dcl.type.decltype]), so it is copied.
    checks = "\n".join(
        f"  static_assert(is_same_v<remove_cvref_t<decltype({copied})>, {expected}>);"
        for expression, expected in TYPES.items()
        if "=" not in expression.replace("==", "")
        for copied in (f"value_of({expression})" if ")." in expression else expression,)
    )
    source = DECLARATIONS + textwrap.dedent("""
        template <typename T> struct unqualified { using type = T; };
        template <typename T> struct unqualified<thread T&> { using type = T; };
        template <typename T> struct unqualified<device T&> { using type = T; };
        template <typename T> struct unqualified<constant T&> { using type = T; };
        template <typename T>
        using remove_cvref_t = remove_cv_t<typename unqualified<T>::type>;
        template <typename T> T value_of(T value) { return value; }
        kernel void k(constant Params* p [[buffer(0)]], constant Params& c [[buffer(1)]],
                      device const Light* lights [[buffer(2)]], device const float* data [[buffer(3)]],
                      device float4* colors [[buffer(4)]], device atomic_uint* counters [[buffer(5)]],
                      texture2d<half> tex [[texture(0)]], depth2d<float> shadow [[texture(1)]],
                      sampler s [[sampler(0)]], uint i [[thread_position_in_grid]]) {
          int n = 1; ushort narrow = 2; float x = 1; half h = 1; float3 v = 1; int3 q = 1;
          float4x4 m = float4x4(1); float local[4] = {};
        """) + checks + "\n}\n"
    path = tmp_path / "types.metal"
    path.write_text(source)

    result = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", "-std=metal3.1", "-fsyntax-only", path],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


KERNEL = """
#include <metal_stdlib>
using namespace metal;
struct Params { int count; float weights[2]; };
template <typename T> T twice(T value) { return value * T(2); }
kernel void k(device float* out [[buffer(0)]], device const float* data [[buffer(1)]],
              constant Params& params [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  float total = 0;
  %s
  out[i] = total;
}
"""
DATA = [1.5, 2.5, 3.5, 4.5]
STATEMENTS = {
    "initialized-constant": ("int a = 3; total = twice(a) / 4;", [1.0] * 4),
    "later-declarator": (
        "uint a = 1, b = i + 1; float w[2] = {1, 2}, e = data[i]; total = twice(b) + twice(e);",
        [5.0, 9.0, 13.0, 17.0],
    ),
    "loop-counter": (
        "for (int j = 0, last = params.count; j < last; ++j) total += twice(j);",
        [6.0] * 4,
    ),
    "loop-body": (
        "for (int j = 0; j < 2; ++j) { float e = data[j]; total += twice(e) * twice(j); }",
        [10.0] * 4,
    ),
    "after-comparison": (
        "bool low = i < 2; float e = data[i]; total = low ? twice(e) : e;",
        [3.0, 5.0, 3.5, 4.5],
    ),
    "after-block": (
        "if (i < 2) { total = 1; } float e = data[i]; total += twice(e);",
        [4.0, 6.0, 7.0, 9.0],
    ),
    "shadowed": (
        "int e = 1; { float e = data[i]; total = twice(e); } total += twice(e);",
        [5.0, 7.0, 9.0, 11.0],
    ),
    "member": (
        "total = twice(params.weights[i & 1]) + twice(params.count);",
        [7.0, 7.5, 7.0, 7.5],
    ),
    "converted-operand": (
        "total = twice(static_cast<int>(i) * data[i]);",
        [0.0, 5.0, 14.0, 27.0],
    ),
}


@pytest.mark.parametrize("statements,expected", STATEMENTS.values(), ids=STATEMENTS)
@pytest.mark.parametrize("target", ["directx", "opengl"])
def test_a_call_finds_the_declarations_in_scope(tmp_path, target, statements, expected):
    path = tmp_path / "k.metal"
    path.write_text(KERNEL % statements)

    code = crosstl.translate(str(path), target)

    assert "twice_" in code
    if target == "opengl" and shutil.which("glslang"):
        shader = tmp_path / "k.comp"
        shader.write_text(code)
        binary = tmp_path / "k.spv"
        run_tool(
            [
                "glslang",
                "--target-env",
                "vulkan1.2",
                "-e",
                "main",
                str(shader),
                "-o",
                binary,
            ]
        )
        params = [int.from_bytes(b"\x03\0\0\0", "little"), 0x3F000000, 0x3F400000, 0]
        buffers = [("f", [0.0] * 4), ("f", DATA), ("I", params)]
        assert run_compute(tmp_path, binary, buffers)[0] == expected


def test_a_first_clause_is_in_scope_in_the_controlled_statement_only():
    source = textwrap.dedent("""\
        {
          // for (int no = 0;
          for (int a = 0; a < 2; ++a)
            for (int b = a; b < 4; ++b) { use(";)", b); }
          for (int c = 0; c < 2; ++c) { inner(c); if (int d = c; d) use(d); else other(d); }
          last();
        }""")
    preprocessor = MetalPreprocessor()

    def names(marker):
        position = source.index(marker)
        spans = scoped_statement_spans(
            preprocessor, source, 1, len(source) - 1, position
        )
        return [source[start:end] for start, end in spans]

    assert names('use(";') == ["int a = 0;", "int b = a;"]
    assert names("inner(") == ["int c = 0;"]
    assert names("other(") == [
        "int c = 0;",
        "inner(c);",
        "if (int d = c; d) use(d);",
        "int d = c;",
    ]
    assert names("last(") == []
    outer = [source[a:b] for a, b in statement_spans(source, 1, len(source) - 1)]
    assert outer == ["last();"]


@pytest.mark.parametrize(
    "expression,expected",
    [
        ("Max", "Mode"),
        ("+Max", "int"),
        ("-mode", "int"),
        ("~Max", "int"),
        ("Max >> 1u", "int"),
        ("Max + 1u", "uint"),
        ("i ? Max : Sum", "Mode"),
        ("i ? Max : 1.f", "float"),
        ("-Flag", "uint"),
        ("+Tiny", "int"),
        ("+High", "uint"),
        ("-Top", "uint"),
        ("+Last", "int"),
        ("+Unknown", None),
        ("-Kind::A", None),
        ("+conflict", None),
    ],
)
def test_arithmetic_on_enumerations(expression, expected):
    source = """
    enum Mode { Sum, Max };
    enum Bits : uint { Flag };
    enum Small : uchar { Tiny };
    enum Large { High = 0x80000000u };
    enum LargeComputed { Top = 1u << 31 };
    enum Computed { FirstValue = 1, Last = FirstValue + 1 };
    enum Unresolved { Unknown = SOME_CONSTANT };
    enum class Kind : uint { A };
    namespace a { enum Again { First }; }
    namespace b { enum Again : uint { Second }; }
    """
    environment = MetalTypeEnvironment(
        {"mode": "Mode", "i": "int", "conflict": "Again"}, MetalSourceTypes(source)
    )
    assert (
        metal_expression_type(MetalPreprocessor(), expression, environment, {})
        == expected
    )
