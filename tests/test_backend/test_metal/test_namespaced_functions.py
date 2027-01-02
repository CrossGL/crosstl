"""Metal free functions of one name declared in several namespaces keep their identity in flattened CrossGL."""

import re
import shutil
import struct
import subprocess

import pytest

import crosstl
from crosstl.backend.Metal.MetalParser import MetalParserError
from crosstl.backend.Metal.namespaced_functions import (
    declared_in_several_namespaces,
    nominated_namespaces_in_scope,
)

HEADER = """
#include <metal_stdlib>
using namespace metal;
"""

SAME_SIGNATURE = HEADER + """
namespace a { inline float f(float x) { return x + 1.0f; } }
namespace b { inline float f(float x) { return x * 2.0f; } }
inline float f(float x) { return x - 3.0f; }
namespace b { inline float g(float x) { return f(x) + a::f(x) + ::f(x); } }
kernel void k(device float* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    float v = float(tid);
    out[tid] = a::f(v) + b::f(v) + f(v) + b::g(v);
}
"""

# ``a::f`` hides ``::f`` inside ``a`` although ``f(int)`` matches ``f(1)`` better. In ``b`` the using-directive
# makes ``a::f`` appear in the global namespace next to ``::f``, so ``f(2)`` takes the exact match ``::f(int)``.
HIDING = HEADER + """
inline float f(int x) { return float(x) * 100.0f; }
namespace a {
inline float f(float x) { return x + 0.5f; }
inline float g() { return f(1); }
}
namespace b {
using namespace a;
inline float h() { return f(2); }
}
kernel void k(device float* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    out[tid] = a::g() + f(3) + b::h();
}
"""


# User overloads of a Metal library function in ``metal`` and in the global namespace extend the library overload
# set: ``simd_shuffle_down(v, 1)`` and ``metal::simd_shuffle_down(uint2, 1)`` still bind to the library function.
LIBRARY_OVERLOADS = HEADER + """
struct pair2 { float a; float b; };
struct wide { uint lo; uint hi; };
namespace metal {
inline pair2 simd_shuffle_down(pair2 data, ushort delta) {
    return pair2{simd_shuffle_down(data.a, delta), simd_shuffle_down(data.b, delta)};
}
}
inline wide simd_shuffle_down(wide data, ushort delta) {
    uint2 bits = metal::simd_shuffle_down(uint2(data.lo, data.hi), delta);
    return wide{bits.x, bits.y};
}
kernel void k(device float* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    float v = float(tid);
    pair2 p = simd_shuffle_down(pair2{v, v * 2.0f}, ushort(1));
    wide w = simd_shuffle_down(wide{tid, tid + 7u}, ushort(1));
    out[tid] = simd_shuffle_down(v, ushort(1)) + p.a + p.b + float(w.lo) + float(w.hi);
}
"""

# Standard-library wrappers of a pass-through library math function for another element type in ``metal``,
# ``metal::fast`` and ``metal::precise`` (the shape of a bfloat math header) extend the library overload set, so
# ``ldexp(float, int)`` still binds to the library function.
LIBRARY_MATH_OVERLOADS = HEADER + """
#define define_ldexp(mfast)                                                         \\
  METAL_FUNC bfloat ldexp(bfloat x, int k) {                                        \\
    return static_cast<bfloat>(__metal_ldexp(static_cast<float>(x), k, mfast));     \\
  }
namespace metal {
define_ldexp(false)
namespace fast {
define_ldexp(true)
}
namespace precise {
define_ldexp(false)
}
}
inline float scaled(float s, int e) { return ldexp(s, e); }
kernel void k(device float* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    out[tid] = scaled(float(tid) + 0.5f, int(tid % 5u) - 2);
}
"""


def _translate(tmp_path, source, backend):
    path = tmp_path / "unit.metal"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _definition_name(crossgl, signature, body):
    match = re.search(
        rf"float (\w+)\({re.escape(signature)}\) @metal_inline \{{\s*return {re.escape(body)};",
        crossgl,
    )
    assert match, crossgl
    return match.group(1)


def _body(crossgl, function):
    match = re.search(
        rf"float {function}\([^)]*\) @metal_inline \{{\s*return ([^;]*);", crossgl
    )
    assert match, crossgl
    return match.group(1)


def _run(tool, *args):
    executable = shutil.which(tool)
    if executable is None:
        pytest.skip(f"{tool} is not installed")
    result = subprocess.run([executable, *args], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def _run_metal_kernel(source, count, group=1):
    metal = pytest.importorskip("Metal")
    device = metal.MTLCreateSystemDefaultDevice()
    if device is None:
        pytest.skip("no Metal device")
    library, error = device.newLibraryWithSource_options_error_(source, None, None)
    assert library is not None, error
    pipeline, error = device.newComputePipelineStateWithFunction_error_(
        library.newFunctionWithName_("k"), None
    )
    assert pipeline is not None, error
    buffer = device.newBufferWithLength_options_(4 * count, 0)
    commands = device.newCommandQueue().commandBuffer()
    encoder = commands.computeCommandEncoder()
    encoder.setComputePipelineState_(pipeline)
    encoder.setBuffer_offset_atIndex_(buffer, 0, 0)
    encoder.dispatchThreads_threadsPerThreadgroup_(
        metal.MTLSizeMake(count, 1, 1), metal.MTLSizeMake(group, 1, 1)
    )
    encoder.endEncoding()
    commands.commit()
    commands.waitUntilCompleted()
    return struct.unpack(f"{count}f", buffer.contents().as_buffer(4 * count))


def test_same_signature_functions_get_distinct_names_and_bind_by_lookup(tmp_path):
    crossgl = _translate(tmp_path, SAME_SIGNATURE, "cgl")
    in_a = _definition_name(crossgl, "float x", "x + 1.0f")
    in_b = _definition_name(crossgl, "float x", "x * 2.0f")
    in_global = _definition_name(crossgl, "float x", "x - 3.0f")
    assert len({in_a, in_b, in_global}) == 3
    assert _body(crossgl, "g") == f"{in_b}(x) + {in_a}(x) + {in_global}(x)"
    assert f"{in_a}(v) + {in_b}(v) + {in_global}(v) + g(v)" in crossgl


def test_same_signature_functions_compile_on_every_target(tmp_path):
    shader = tmp_path / "unit.comp"
    shader.write_text(_translate(tmp_path, SAME_SIGNATURE, "opengl"), encoding="utf-8")
    _run("glslangValidator", "-S", "comp", str(shader))
    assembly = tmp_path / "unit.spvasm"
    assembly.write_text(
        _translate(tmp_path, SAME_SIGNATURE, "vulkan"), encoding="utf-8"
    )
    binary = tmp_path / "unit.spv"
    _run("spirv-as", "--target-env", "vulkan1.1", str(assembly), "-o", str(binary))
    _run("spirv-val", "--target-env", "vulkan1.1", str(binary))
    hlsl = _translate(tmp_path, SAME_SIGNATURE, "directx")
    definitions = re.findall(r"^float (\w+)\(float x\) \{", hlsl, re.MULTILINE)
    assert len(set(definitions) - {"g"}) == 3


_LOCAL_LIBRARY = "namespace lib { inline float scale(float x) { return x + 3.0f; } }"


def _check_using_namespace_call(tmp_path, before, inside, offset):
    source = HEADER + f"""
namespace lib {{ inline float scale(float x) {{ return x + 17.0f; }} }}
{before}
namespace area {{
    {inside}
    inline float pick(float x) {{ return scale(x); }}
}}
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {{
    out[i] = area::pick(float(i));
}}
"""
    crossgl = _translate(tmp_path, source, "cgl")
    expected = _definition_name(crossgl, "float x", f"x + {offset}.0f")
    assert _body(crossgl, "pick") == f"{expected}(x)"


@pytest.mark.parametrize(
    ("before", "inside", "offset"),
    [
        ("", _LOCAL_LIBRARY + " using namespace lib;", 3),
        ("namespace area { " + _LOCAL_LIBRARY + " }", "using namespace lib;", 3),
        (
            "",
            "using namespace lib; namespace lib { struct Later { float value; }; } "
            + _LOCAL_LIBRARY,
            17,
        ),
        ("", _LOCAL_LIBRARY + " namespace chosen = lib; using namespace chosen;", 3),
        (
            "namespace root { namespace nest { namespace chosen = ::lib; } } "
            "namespace first = root;",
            _LOCAL_LIBRARY + " using namespace first::nest::chosen;",
            17,
        ),
        (
            "namespace other { inline float scale(float x) { return x + 3.0f; } } "
            "namespace sibling { namespace lib = other; }",
            "using namespace lib;",
            17,
        ),
    ],
    ids=[
        "local",
        "reopened",
        "declared-later",
        "alias",
        "alias-chain",
        "sibling-alias",
    ],
)
def test_using_directive_binds_the_namespace_visible_at_the_directive(
    tmp_path, before, inside, offset
):
    _check_using_namespace_call(tmp_path, before, inside, offset)


@pytest.mark.parametrize(
    ("before", "inside"),
    [
        ("", _LOCAL_LIBRARY + " using namespace ::lib;"),
        (
            "namespace chosen = lib;",
            "namespace chosen = other; using namespace ::chosen;",
        ),
        ("", "namespace lib = other; using namespace ::lib;"),
        (
            "namespace names { namespace chosen = ::lib; }",
            _LOCAL_LIBRARY + " using namespace ::names::chosen;",
        ),
    ],
    ids=["namespace", "alias", "local-alias", "qualified-alias"],
)
def test_global_using_directive_ignores_shadowing(tmp_path, before, inside):
    other = "namespace other { inline float scale(float x) { return x + 5.0f; } }"
    _check_using_namespace_call(tmp_path, other + before, inside, 17)


def test_globally_qualified_metal_import_keeps_the_library_overloads(tmp_path):
    source = LIBRARY_OVERLOADS.replace(
        "using namespace metal;", "using namespace ::metal;"
    )
    assert _translate(tmp_path, source, "cgl") == _translate(
        tmp_path, LIBRARY_OVERLOADS, "cgl"
    )


@pytest.mark.parametrize(
    "target", ["::", "::::metal", "::lib::", "::5", "::lib extra", "::lib<int>"]
)
def test_invalid_global_namespace_targets_are_refused(tmp_path, target):
    source = HEADER + f"namespace lib {{}} using namespace {target};"
    with pytest.raises(MetalParserError):
        _translate(tmp_path, source, "cgl")


def test_namespace_member_hides_better_global_overload(tmp_path):
    crossgl = _translate(tmp_path, HIDING, "cgl")
    in_a = _definition_name(crossgl, "float x", "x + 0.5f")
    in_global = _definition_name(crossgl, "int x", "float(x) * 100.0f")
    assert in_a != in_global
    assert _body(crossgl, "g") == f"{in_a}(1)"
    assert _body(crossgl, "h") == f"{in_global}(2)"
    assert f"g() + {in_global}(3) + h()" in crossgl


@pytest.mark.parametrize(
    "source", [SAME_SIGNATURE, HIDING], ids=["same-signature", "hiding"]
)
def test_metal_round_trip_computes_the_source_results(tmp_path, source):
    expected = _run_metal_kernel(source, 4)
    assert _run_metal_kernel(_translate(tmp_path, source, "metal"), 4) == expected


def test_declared_in_several_namespaces():
    class Function:
        def __init__(self, namespace):
            self.namespace = namespace

    assert declared_in_several_namespaces([Function("a"), Function("")])
    assert not declared_in_several_namespaces([Function("a"), Function("a")])
    assert not declared_in_several_namespaces([Function(None), Function("")])


def test_using_directive_members_appear_in_nearest_common_namespace():
    directives = {
        "outer::b": ["outer::a"],
        "outer::a": ["c"],
        "": ["metal"],
    }

    def nominated(scope):
        return directives.get(scope, [])

    # From ``outer::b``: ``outer::a`` appears in ``outer``; ``c`` (nominated transitively) and ``metal`` globally.
    assert nominated_namespaces_in_scope("outer::b", "outer::b", nominated) == []
    assert nominated_namespaces_in_scope("outer::b", "outer", nominated) == ["outer::a"]
    assert nominated_namespaces_in_scope("outer::b", "", nominated) == ["c", "metal"]
    # A directive of ``outer::b`` plays no part in lookups from other namespaces.
    assert nominated_namespaces_in_scope("outer", "outer", nominated) == []
    assert nominated_namespaces_in_scope("", "", nominated) == ["metal"]


def test_library_function_overloads_in_several_namespaces_keep_library_calls(tmp_path):
    crossgl = _translate(tmp_path, LIBRARY_OVERLOADS, "cgl")
    assert "WaveShuffleDown(v, " in crossgl
    assert "WaveShuffleDown(uvec2(data.lo, data.hi), " in crossgl
    assert re.search(r"pair2 p = \w+\(pair2\(v, v \* 2\.0f\)", crossgl)
    assert re.search(r"wide w = \w+\(wide\(tid, tid \+ 7u\)", crossgl)
    shader = tmp_path / "unit.comp"
    shader.write_text(
        crosstl.translate(
            str(tmp_path / "unit.metal"),
            backend="opengl",
            format_output=False,
            source_options={"threadgroup_size": (32, 1, 1)},
        ),
        encoding="utf-8",
    )
    _run(
        "glslangValidator",
        "--target-env",
        "vulkan1.1",
        "-S",
        "comp",
        "-o",
        str(tmp_path / "unit.spv"),
        str(shader),
    )


def test_library_function_overloads_round_trip_through_metal(tmp_path):
    expected = _run_metal_kernel(LIBRARY_OVERLOADS, 32, group=32)
    translated = _translate(tmp_path, LIBRARY_OVERLOADS, "metal")
    assert _run_metal_kernel(translated, 32, group=32) == expected


@pytest.mark.parametrize("backend", ("cgl", "metal", "opengl", "directx"))
def test_library_math_wrappers_in_several_namespaces_keep_library_calls(
    tmp_path, backend
):
    translated = _translate(tmp_path, LIBRARY_MATH_OVERLOADS, backend)
    assert re.search(r"return ldexp\(s, e\);", translated), translated
    if backend == "metal":
        shader = tmp_path / "roundtrip.metal"
        shader.write_text(translated, encoding="utf-8")
        _run(
            "xcrun",
            "-sdk",
            "macosx",
            "metal",
            "-c",
            str(shader),
            "-o",
            str(tmp_path / "unit.air"),
        )
    elif backend == "opengl":
        shader = tmp_path / "unit.comp"
        shader.write_text(translated, encoding="utf-8")
        _run("glslangValidator", "-S", "comp", str(shader))


def test_library_math_wrappers_round_trip_through_metal(tmp_path):
    expected = _run_metal_kernel(LIBRARY_MATH_OVERLOADS, 8)
    assert expected[:3] == (0.125, 0.75, 2.5)
    translated = _translate(tmp_path, LIBRARY_MATH_OVERLOADS, "metal")
    assert _run_metal_kernel(translated, 8) == expected


@pytest.mark.parametrize(
    ("body", "lookups"),
    [
        (
            "float a = scale(x); using namespace small; return a + scale(x);",
            ["global", "small"],
        ),
        (
            "float a; { using namespace small; a = scale(x); } "
            "{ using namespace other; a += scale(x); } return a + scale(x);",
            ["small", "other", "global"],
        ),
        (
            "using namespace small; float a; { a = scale(x); } "
            "return a + ::scale(x) + scale(x);",
            ["small", "global", "small"],
        ),
        (
            "float a; switch (int(x)) { case 0: using namespace small; "
            "a = scale(x); break; default: a = 0.0f; break; } return a + scale(x);",
            ["small", "global"],
        ),
        ("if (x < 1.0f) using namespace small; return scale(x);", ["global"]),
    ],
    ids=["before", "siblings", "nested", "switch", "unbraced"],
)
def test_local_directives_bind_calls_in_source_order(tmp_path, body, lookups):
    source = HEADER + f"""
namespace small {{ inline float scale(float x) {{ return x + 3.0f; }} }}
namespace other {{ inline float scale(float x) {{ return x + 5.0f; }} }}
inline float scale(int x) {{ return float(x) + 17.0f; }}
inline float pick(float x) {{ {body} }}
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {{
    out[i] = pick(float(i));
}}
"""
    crossgl = _translate(tmp_path, source, "cgl")
    names = {
        "small": _definition_name(crossgl, "float x", "x + 3.0f"),
        "other": _definition_name(crossgl, "float x", "x + 5.0f"),
        "global": _definition_name(crossgl, "int x", "float(x) + 17.0f"),
    }
    _, marker, pick = crossgl.partition("float pick(float x) @metal_inline {")
    assert marker, crossgl
    calls = re.findall(r"\b(\w+)\(x\)", pick)
    assert [name for name in calls if name in names.values()] == [
        names[key] for key in lookups
    ]


def test_calls_without_arguments_use_the_directives_of_their_own_overload(tmp_path):
    source = HEADER + """
namespace small { inline float value() { return 3.0f; } }
namespace other { inline float value() { return 5.0f; } }
namespace helpers { using namespace small; }
inline float pick() { using namespace helpers; return value(); }
inline float pick(int x) { using namespace other; return value(); }
kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = 10.0f * pick() + pick(int(i));
}
"""
    crossgl = _translate(tmp_path, source, "cgl")
    assert re.findall(r"return (\w+)\(\);", crossgl) == [
        _definition_name(crossgl, "", "3.0f"),
        _definition_name(crossgl, "", "5.0f"),
    ]
