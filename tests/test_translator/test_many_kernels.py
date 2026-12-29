"""A file of many kernels: the work and the output grow with their number, not with its square.

Kernel libraries (MLX, PyTorch, candle) put hundreds of kernels in one Metal file, each with functions and structures of
its own. Whatever a pass or a generator asks of every function for every kernel makes such a file unusable, so the tests
count what a translation does for a file and for one with twice and four times its kernels.
"""

import cProfile
import re

import pytest

import crosstl

KERNEL = """
struct Scale# {{ float operator()(float x) const {{ return x * {i}.0f + kTable[{i} % 4]; }} }};
struct Pair# {{ float low; uint count; }};
static float apply#(float x, constant Params& p) {{
  Pair# pair = {{ Scale#{{}}(x), p.n }};
  if (pair.low > p.a) {{ pair.low -= p.a; }}
  return pair.low + float(pair.count);
}}
kernel void k#(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],
               constant Params& p [[buffer(2)]], uint2 id [[thread_position_in_grid]],
               uint t [[thread_index_in_threadgroup]]) {{
  threadgroup float scratch[4];
  uint at = id.y * p.n + id.x;
  scratch[t % 4] = in[at];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float v = scratch[(t + 1) % 4];
  for (uint j = 0; j < 4; j++) {{ v = apply#(v, p) + float(j); }}
  out[at] = v + float(t) * p.b.x;
}}
"""


def library(kernels):
    return (
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "struct Params { uint n; float a; float2 b; };\n"
        "constant float kTable[4] = {1, 2, 3, 4};\n"
        + "".join(
            KERNEL.replace("#", str(i)).format(i=i) for i in range(1, kernels + 1)
        )
    )


def calls(path, target):
    """How many functions a translation of ``path`` calls, Python's own and generator steps included."""
    profile = cProfile.Profile()
    profile.runcall(
        crosstl.translate_artifacts,
        str(path),
        target,
        source_backend="metal",
        format_output=False,
    )
    return sum(entry.callcount for entry in profile.getstats())


@pytest.mark.parametrize("target", ("directx", "opengl", "wgsl"))
def test_the_work_grows_with_the_number_of_kernels(tmp_path, target):
    counts = []
    # The first translation fills the caches of the process.
    for kernels in (2, 3, 6, 12):
        path = tmp_path / f"library{kernels}.metal"
        path.write_text(library(kernels))
        counts.append(calls(path, target))
    _, small, middle, large = counts
    # Six more kernels cost twice as much as three more. Work for every pair of kernels made it 2.11 in OpenGL and
    # 2.14 in WGSL, and minutes for a library of 800.
    assert large - middle < 2.03 * (middle - small), counts


def test_a_kernel_of_an_opengl_library_declares_the_structures_it_uses(tmp_path):
    path = tmp_path / "library.metal"
    path.write_text(library(5))
    artifacts = crosstl.translate_artifacts(
        str(path), "opengl", source_backend="metal", format_output=False
    )
    assert len(artifacts) == 5
    for artifact in artifacts:
        number = re.search(r"\d+", artifact.entry_point)[0]
        structures = set(re.findall(r"^struct (\w+)", artifact.code, re.M))
        assert structures == {"Params", f"Scale{number}", f"Pair{number}"}
