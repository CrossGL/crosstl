"""The Metal importer predefines __METAL_VERSION__ and __METAL__, as the Metal compiler does.

Headers shared between host and shader code hide host-only declarations with ``#ifndef __METAL_VERSION__`` and choose
language features with ``#if __METAL_VERSION__ >= 230``. The importer defined neither macro, so it translated the
host branches: a host ``struct packed_float3`` that redefines Metal's type, or the older of two shader variants. It
now reads sources as MSL 3.1 (``__METAL_VERSION__`` 310) unless the caller defines another version.
"""

import pytest

import crosstl
from crosstl.backend.Metal.preprocessor import METAL_PREDEFINED_MACROS

SOURCE = """
#include <metal_stdlib>
using namespace metal;

#ifndef __METAL_VERSION__
struct packed_float3 { float x; float y; float z; };
#endif

#if __METAL_VERSION__ >= 300
#define SCALE 3u
#elif defined(__METAL_VERSION__)
#define SCALE 2u
#else
#define SCALE 1u
#endif

#ifdef __METAL__
#define FROM_METAL 1u
#else
#define FROM_METAL 0u
#endif

kernel void scale(device uint *out [[buffer(0)]],
                  uint tid [[thread_position_in_grid]]) {
    out[tid] = tid * SCALE + FROM_METAL;
}
"""


def _translate(tmp_path, **options):
    path = tmp_path / "scale.metal"
    path.write_text(SOURCE, encoding="utf-8")
    return crosstl.translate(str(path), backend="cgl", **options)


def test_the_macros_are_those_of_msl_3_1():
    assert METAL_PREDEFINED_MACROS == {"__METAL_VERSION__": "310", "__METAL__": "1"}


def test_sources_take_their_metal_branches(tmp_path):
    crossgl = _translate(tmp_path)
    assert "packed_float3" not in crossgl
    assert "tid * 3u + 1u" in crossgl


def test_a_caller_defined_version_wins(tmp_path):
    crossgl = _translate(tmp_path, defines={"__METAL_VERSION__": "220"})
    assert "tid * 2u + 1u" in crossgl


@pytest.mark.parametrize(
    "version, native", [(None, True), ("320", True), ("300", False)]
)
def test_metal_3_1_has_a_bfloat(tmp_path, version, native):
    path = tmp_path / "bfloat.metal"
    path.write_text("""#include <metal_stdlib>
#if defined(__HAVE_BFLOAT__)
typedef bfloat brain;
#else
struct brain { ushort bits; };
#endif
kernel void k(device brain *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = o[i + 1]; }
""")
    defines = {"defines": {"__METAL_VERSION__": version}} if version else {}
    metal = crosstl.translate(str(path), backend="metal", **defines)
    assert ("device bfloat" in metal) == native


PLATFORM = """
#include <metal_stdlib>
using namespace metal;
#if defined(__METAL_MACOS__)
#define PLATFORM 1u
#elif defined(__METAL_IOS__)
#define PLATFORM 2u
#else
#error "Can't identify the compiler"
#endif
kernel void k(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[i] = i + PLATFORM; }
"""


@pytest.mark.parametrize("defines, number", [(None, 1), ({"__METAL_IOS__": "1"}, 2)])
def test_a_source_is_compiled_for_a_mac_unless_the_caller_says_ios(
    tmp_path, defines, number
):
    path = tmp_path / "platform.metal"
    path.write_text(PLATFORM)
    options = {"defines": defines} if defines else {}
    for target in ("cgl", "metal", "opengl"):
        code = crosstl.translate(str(path), backend=target, **options)
        assert f"i + {number}u" in code


@pytest.mark.parametrize("target", ["opengl", "directx", "vulkan", "metal"])
def test_a_source_that_requires_a_macro_of_the_host(tmp_path, target):
    """Every target but Metal was refused with the source's own ``#error``."""
    path = tmp_path / "host.metal"
    path.write_text("""#include <metal_stdlib>
#ifndef WIDTH
#error "define WIDTH"
#endif
template <typename T, int N> T scaled(T x) { return x * T(N); }
kernel void k(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = scaled<float, WIDTH>(out[i]);
}
""")
    with pytest.raises(SyntaxError, match="define WIDTH"):
        crosstl.translate(str(path), backend=target)
    code = crosstl.translate(str(path), backend=target, defines={"WIDTH": "48"})
    assert "WIDTH" not in code and "48" in code
