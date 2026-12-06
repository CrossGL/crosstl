"""CUDA and HIP input of references to the program's own namespace members (issue #3559).

The importers declare every namespace member at program scope under its own name, since CrossGL has no namespaces,
but kept the qualifier on each reference (``cfg::scale(x)``, ``cfg::bias[i]``, ``cfg::inner::KM``), which no target
declares. A qualifier that names a namespace the program declares is now dropped; two namespaces that declare the
same name are refused with a typed diagnostic instead of declaring it twice.
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl
from crosstl.backend.CUDA.namespace_qualifiers import NamespaceMemberCollisionError

SOURCES = ("cuda", "hip")
SUFFIX = {"cuda": "cu", "hip": "hip"}

MEMBERS = """
namespace cfg {
struct Params { float gain; int count; };
enum class Mode { Slow = 1, Fast = 2 };
__device__ float scale(float x) { return x * 2.0f; }
__constant__ float bias[4] = {1.0f, 2.0f, 3.0f, 4.0f};
constexpr int KN = 3;
__device__ float later(float x);
namespace inner {
constexpr int KM = 5;
__device__ float twice(float x) { return x + x; }
}
__device__ float relative(float x) { return inner::twice(x) + inner::KM; }
}
namespace cfg {
__device__ float reopened(float x) { return scale(x) + KN; }
}
namespace ci = cfg::inner;
__device__ float cfg::later(float x) { return x - 1.0f; }
extern "C" __global__ void k(float* values) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    cfg::Params p;
    p.gain = 0.5f;
    p.count = static_cast<int>(cfg::Mode::Fast);
    values[i] = cfg::scale(values[i]) + cfg::bias[i % 4] + cfg::KN + cfg::inner::KM
        + ::cfg::inner::twice(1.0f) + cfg::relative(2.0f) + cfg::reopened(1.0f) + ci::KM
        + cfg::later(3.0f) + p.gain * p.count;
}
"""

TWO_NAMESPACES = """
namespace a { __device__ float f(float x) { return x; } }
namespace b { __device__ float f(float x) { return x + 1.0f; } }
extern "C" __global__ void k(float* v) { v[0] = a::f(v[0]) + b::f(v[1]); }
"""

NAMESPACE_AND_GLOBAL = """
__device__ float f(float x) { return x; }
namespace a { constexpr float f = 2.0f; }
extern "C" __global__ void k(float* v) { v[0] = f(v[0]) + a::f; }
"""

REDECLARED = """
namespace a { __device__ float f(float x); }
namespace a { __device__ float f(float x) { return x; } }
__device__ float g(float x);
__device__ float g(float x) { return a::f(x); }
extern "C" __global__ void k(float* v) { v[0] = g(v[0]); }
"""


def _import(tmp_path, source, code):
    path = tmp_path / f"kernel.{SUFFIX[source]}"
    path.write_text(code)
    return crosstl.translate(str(path), backend="cgl", format_output=False)


def _compile(tmp_path, code, backend):
    """Compile ``code`` with the target's own compiler when it is installed."""
    if backend == "cuda" and shutil.which("nvcc"):
        (tmp_path / "out.cu").write_text(code)
        command = [shutil.which("nvcc"), "-std=c++17", "-arch=sm_80", "-c", "out.cu"]
    elif backend == "hip" and shutil.which("hipcc"):
        (tmp_path / "out.hip").write_text(code)
        command = [
            shutil.which("hipcc"),
            "-std=c++17",
            "--offload-arch=gfx1100",
            "-c",
            "out.hip",
        ]
    elif backend == "metal" and shutil.which("xcrun"):
        (tmp_path / "out.metal").write_text(code)
        command = ["xcrun", "-sdk", "macosx", "metal", "-c", "out.metal"]
    else:
        return
    result = subprocess.run(
        command, cwd=tmp_path, capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stderr[-2000:]


@pytest.mark.parametrize("source", SOURCES)
def test_member_references_drop_the_namespace_qualifier(tmp_path, source):
    cgl = _import(tmp_path, source, MEMBERS)
    assert "cfg" not in cgl and "ci::" not in cgl and "inner::" not in cgl
    assert (
        "scale(values[i]) + bias[(i % 4)]) + KN) + KM) + twice(1.0f)) + relative(2.0f))"
        " + reopened(1.0f)) + KM) + later(3.0f))" in cgl
    )
    assert "return (twice(x) + KM);" in cgl
    assert "var p: Params;" in cgl and "Mode::Fast" in cgl
    assert cgl.count("f32 later(f32 x)") == 1


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("backend", ["cuda", "hip", "metal", "directx", "opengl"])
def test_namespace_members_translate_to_each_target(tmp_path, source, backend):
    (tmp_path / "kernel.cgl").write_text(_import(tmp_path, source, MEMBERS))
    code = crosstl.translate(str(tmp_path / "kernel.cgl"), backend=backend)
    assert "cfg" not in code
    _compile(tmp_path, code, backend)


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize(
    ("code", "owners"),
    [
        (TWO_NAMESPACES, "namespace 'a' and namespace 'b'"),
        (NAMESPACE_AND_GLOBAL, "the global namespace and namespace 'a'"),
    ],
)
def test_one_name_in_two_namespaces_is_refused(tmp_path, source, code, owners):
    with pytest.raises(
        NamespaceMemberCollisionError, match=f"'f' is declared in {owners}"
    ):
        _import(tmp_path, source, code)


@pytest.mark.parametrize("source", SOURCES)
def test_redeclarations_in_one_namespace_are_one_member(tmp_path, source):
    cgl = _import(tmp_path, source, REDECLARED)
    assert "return f(x);" in cgl and "a::" not in cgl


@pytest.mark.parametrize("source", SOURCES)
def test_library_qualifiers_stay(tmp_path, source):
    code = """
namespace cfg { constexpr float KH = 0.5f; }
namespace cg = cooperative_groups;
extern "C" __global__ void k(float* v) {
    cg::thread_block block = cg::this_thread_block();
    block.sync();
    v[threadIdx.x] = cfg::KH;
}
"""
    if source == "cuda":
        code = "#include <cooperative_groups.h>\n" + code
    cgl = _import(tmp_path, source, code)
    assert "] = KH;" in cgl and "workgroupBarrier();" in cgl
