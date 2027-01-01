"""Invocations that return before a workgroup barrier reach it in every target that needs them to."""

import re
import shutil
import struct
import subprocess

import pytest

import crosstl
from tests.conformance.runtimes import provision
from tests.kernel_value_helpers import (
    VALUE_TARGETS,
    kernel_values,
    link_workgroup_tile,
    run_code,
    vulkan_environment,
)
from tests.test_translator.test_memory_views import _results
from tools.coverage import execution, lowering, tint

TARGETS = ("directx", "opengl", "vulkan", "wgsl", "slang", "rust", "opencl")
FLAG = "still_running"

KERNEL = """
shader Exits {
    struct Params { uint count; uint rounds; uint mode; uint pad; };
    @binding(0) StructuredBuffer<float> values;
    @binding(1) ConstantBuffer<Params> params;
    @binding(2) RWStructuredBuffer<float> results;
    shared float lanes[8];
    %(functions)s
    compute {
        layout(local_size_x = 8, local_size_y = 1, local_size_z = 1) in;
        void main() {
            uint id = gl_GlobalInvocationID.x;
            uint lane = gl_LocalInvocationID.x;
            %(body)s
        }
    }
}
"""


def _translate(tmp_path, body, target, functions=""):
    path = tmp_path / "exits.cgl"
    path.write_text(KERNEL % {"body": body, "functions": functions})
    return crosstl.translate(str(path), backend=target, format_output=False)


def _lines(code):
    return [" ".join(line.split()) for line in code.splitlines()]


def _between(code, first, last):
    lines = _lines(code)
    start = lines.index(first)
    return lines[start : lines.index(last, start) + 1]


SMOOTH = """
lanes[lane] = 0.0;
if (id >= params.count) {
    return;
}
float value = values[id];
lanes[lane] = value;
barrier();
uint steps = params.rounds * 2u;
for (uint step = 0u; step < steps; ++step) {
    if (step == 5u) {
        break;
    }
    float next = lanes[(lane + 1u) % 8u];
    if (next > 40.0) {
        results[id] = 0.0 - next;
        return;
    }
    barrier();
    value += next;
    lanes[lane] = value;
    barrier();
}
if (lane == 0u) {
    value += 0.5;
}
results[id] = value;
"""


def test_an_early_return_clears_a_flag_and_the_barriers_stay_outside(tmp_path):
    code = _translate(tmp_path, SMOOTH, "directx")
    assert _between(code, "bool still_running = !(id >= params.count);", "}") == [
        "bool still_running = !(id >= params.count);",
        "float value = 0.0;",
        "if (still_running) {",
        "value = values[id];",
        "lanes[lane] = value;",
        "}",
    ]
    loop = _between(
        code, "for (uint step = 0u; (step < steps); ++step) {", "value += next;"
    )
    assert loop == [
        "for (uint step = 0u; (step < steps); ++step) {",
        "if (step == 5u) {",
        "break;",
        "}",
        "float next = 0.0;",
        "if (still_running) {",
        "next = lanes[((lane + 1u) % 8u)];",
        "if (next > 40.0) {",
        "results[id] = (0.0 - next);",
        "still_running = false;",
        "}",
        "}",
        "GroupMemoryBarrierWithGroupSync();",
        "if (still_running) {",
        "value += next;",
    ]
    # After the last barrier the invocations that left leave for good, and the source goes on as it was.
    tail = _lines(code)[_lines(code).index("if (!still_running) {") :]
    assert tail[:6] == [
        "if (!still_running) {",
        "return;",
        "}",
        "if (lane == 0u) {",
        "value += 0.5;",
        "}",
    ]


METAL = """#include <metal_stdlib>
using namespace metal;
kernel void halve(device float* values [[buffer(0)]], constant uint& count [[buffer(1)]],
                  uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    values[id] *= 0.5f;
    threadgroup_barrier(mem_flags::mem_device);
    values[id] += values[0];
}
"""
OPENCL = """
__kernel void halve(__global float* values, __constant uint* count) {
    size_t id = get_global_id(0);
    if (id >= count[0]) return;
    values[id] *= 0.5f;
    barrier(CLK_LOCAL_MEM_FENCE);
    values[id] += values[0];
}
"""


@pytest.mark.parametrize(
    "target, guarded",
    [
        *((target, True) for target in TARGETS),
        # Their barrier waits for the threads that have not returned.
        *((target, False) for target in ("metal", "cuda", "hip")),
    ],
)
def test_the_targets_whose_barrier_needs_every_invocation(tmp_path, target, guarded):
    # OpenCL C output takes no kernel parameters yet, which its own reader turns into resources.
    name, source = (
        ("halve.cl", OPENCL) if target == "opencl" else ("halve.metal", METAL)
    )
    path = tmp_path / name
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert (FLAG in code) == guarded, code


@pytest.mark.parametrize(
    "body",
    [
        # Every invocation of the workgroup leaves, or none does.
        "if (params.count == 0u) { return; } barrier(); results[id] = lanes[0];",
        "uint group = gl_WorkGroupID.x; if (group > params.count) { return; } barrier(); results[id] = 1.0;",
        # No barrier follows the return.
        "lanes[lane] = 1.0; barrier(); if (id >= params.count) { return; } results[id] = lanes[0];",
        # A workgroup that left as a whole would never leave this loop when `rounds` is 0.
        "if (lane >= params.rounds) { return; } for (uint i = 0u; i < 9u; i += params.rounds) { barrier(); }",
    ],
    ids=("uniform-parameter uniform-group after-the-barrier endless-loop").split(),
)
@pytest.mark.parametrize("target", ["opengl", "wgsl"])
def test_other_returns_stay(tmp_path, body, target):
    assert FLAG not in _translate(tmp_path, body, target)


VARYING_LOOP = "if (lane == 1u) { return; } for (uint i = 0u; i < lane; ++i) { barrier(); } results[id] = 1.0;"


def test_only_the_converged_loop_needs_the_early_return_guard(tmp_path):
    assert FLAG not in _translate(tmp_path, VARYING_LOOP, "opengl")
    code = _translate(tmp_path, VARYING_LOOP, "wgsl")
    assert FLAG in code
    assert "workgroupUniformLoad(" in code


def test_return_before_an_uneven_loop_keeps_the_inactive_lane_out_of_the_store(
    tmp_path,
):
    code = _translate(tmp_path, VARYING_LOOP, "wgsl")
    guard = -99.0
    buffers = [("f", [0.0] * 8), ("I", [0] * 4), ("f", [guard] * 8)]
    _, _, results = run_code(tmp_path, "wgsl", code, buffers, 1)
    assert results == [1.0, guard, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]


@pytest.mark.parametrize("target, changes", [("directx", False), ("wgsl", True)])
def test_software_subgroups_converge_exits_themselves(tmp_path, target, changes):
    body = "if (lane == 1u) { return; } barrier(); results[id] = WaveActiveSum(values[id]);"
    assert (FLAG in _translate(tmp_path, body, target)) is changes


def test_values_that_later_statements_read_are_declared_before_the_guard(tmp_path):
    body = """
    if (lane > 4u) { lanes[lane] = -1.0; return; }
    const float scale = values[id] * 2.0;
    vec3 point = vec3(scale, 1.0, 2.0);
    float pair[2] = {scale, 3.0};
    float unused = scale + 1.0;
    lanes[lane] = unused;
    barrier();
    results[id] = point.x + pair[lane & 1u] + scale;
    """
    code = _translate(tmp_path, body, "opengl")
    assert _between(code, "float scale = 0.0;", "barrier();") == [
        "float scale = 0.0;",
        "vec3 point = vec3(0.0);",
        "float pair[2];",
        "if (still_running) {",
        "scale = (values[id] * 2.0);",
        "point = vec3(scale, 1.0, 2.0);",
        "pair[0] = scale;",
        "pair[1] = 3.0;",
        "float unused = (scale + 1.0);",
        "lanes[lane] = unused;",
        "}",
        "barrier();",
    ]


PASSES = """
void pass_once(uint lane, float value) {
    lanes[lane] = value;
    barrier();
}
void pass_all(uint lane, inout float value, uint rounds) {
    for (uint i = 0u; i < rounds; ++i) {
        pass_once(lane, value);
        value += lanes[(lane + 1u) % 8u];
        barrier();
    }
}
"""
CALLS = """
if (lane == 2u) { return; }
float value = values[id];
pass_all(lane, value, params.rounds);
results[id] = value;
"""


GROUP_EXIT = """
shader ExitTile {
    @binding(0) RWStructuredBuffer<uint> results;
    shared uint tile[8];
    compute {
        layout(local_size_x = 8, local_size_y = 1, local_size_z = 1) in;
        void main() {
            uint id = gl_GlobalInvocationID.x;
            uint lane = gl_LocalInvocationID.x;
            if (gl_WorkGroupID.x == 0u) {
                for (uint j = lane; j < 16u; j += 8u) {
                    if (j >= 13u) { return; }
                    results[id] += j + 1u;
                }
                return;
            }
            tile[lane] = id;
            barrier();
            results[id] = tile[(lane + 1u) % 8u];
        }
    }
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_whole_workgroup_returns_before_the_other_path_uses_shared_memory(
    tmp_path, target
):
    path = tmp_path / "tile.cgl"
    path.write_text(GROUP_EXIT)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert FLAG not in code
    if target == "vulkan":
        assert code.count("OpControlBarrier") == 1
    # Lanes 5 through 7 of the first group leave after one column.
    # The second group exchanges all eight values. Keep two guard words.
    (words,) = run_code(tmp_path, VALUE_TARGETS[target], code, [("I", [10] * 18)], 2)
    assert words[:8] == [20, 22, 24, 26, 28, 16, 17, 18]
    assert words[8:16] == [9, 10, 11, 12, 13, 14, 15, 8]
    assert words[16:] == [10, 10]


@pytest.mark.parametrize(
    "body",
    [
        "if (lane > 0u) { if (lane >= params.count) { return; } return; }",
        "uint mode = params.mode; mode += lane; if (mode > 0u) { if (lane >= params.count) { return; } return; }",
        "if (params.mode > 0u) { if (lane >= params.count) { return; } }",
        "if (params.mode > 0u) { if (lane >= params.count) { return; } barrier(); return; }",
        "if (params.mode > 0u) { if (lane >= params.count) { return; } pass_once(lane, 1.0); return; }",
        *(
            "for (uint i = 0u; i < 2u; ++i) { if (params.mode > 0u) { "
            "if (lane >= params.count) { return; } "
            f"if (params.rounds > 0u) {{ {jump}; }} return; }} }}"
            for jump in ("break", "continue")
        ),
    ],
    ids=[
        "divergent",
        "reassigned",
        "fallthrough",
        "inner-barrier",
        "helper-barrier",
        "break",
        "continue",
    ],
)
def test_a_path_can_still_reach_the_barrier(tmp_path, body):
    code = _translate(
        tmp_path,
        "lanes[lane] = 1.0; " + body + " barrier(); results[id] = lanes[0];",
        "vulkan",
        PASSES if "pass_once" in body else "",
    )
    assert FLAG in code
    assert "OpControlBarrier" in code


def test_functions_with_barriers_are_told_which_invocations_still_run(tmp_path):
    code = _translate(tmp_path, CALLS, "wgsl", PASSES)
    lines = _lines(code)
    assert "fn pass_once_in_step(lane: u32, value: f32, still_running: bool) {" in lines
    assert "pass_once_in_step(lane, (*value), still_running);" in lines
    call = "pass_all_in_step(lane, &value, _params_block.params.rounds, still_running);"
    assert call in lines
    # The functions they copy have no calls left.
    assert "fn pass_all(" not in code and "fn pass_once(" not in code


@pytest.mark.parametrize(
    "body, functions",
    [(SMOOTH, ""), (CALLS, PASSES), (VARYING_LOOP, "")],
    ids=["exits", "calls", "uneven-loop"],
)
def test_tint_accepts_the_barriers(tmp_path, body, functions):
    """Tint refuses a module whose barrier not every invocation can be shown to reach (WGSL section 15.2)."""
    command = tint.command()
    if not command:
        pytest.skip("Node.js or the webgpu package is not installed")
    module = tmp_path / "exits.wgsl"
    module.write_text(_translate(tmp_path, body, "wgsl", functions))
    ran = subprocess.run([*command, str(module)], capture_output=True, text=True)
    assert ran.returncode == 0, ran.stdout + ran.stderr


@pytest.mark.parametrize("target", ("vulkan", "wgsl"))
def test_a_function_nothing_calls_may_hold_a_barrier(tmp_path, target):
    code = _translate(tmp_path, "results[id] = 1.0;", target, PASSES)
    assert "Barrier" in code


def _expected(values, count, rounds, groups):
    """What ``SMOOTH`` computes when a barrier waits for the invocations that still run."""
    results = [-7.0] * len(values)
    for group in range(groups):
        ids = [group * 8 + lane for lane in range(8)]
        running = [index < count for index in ids]
        value = [values[index] if on else 0.0 for index, on in zip(ids, running)]
        lanes = list(value)
        for _ in range(min(rounds * 2, 5)):
            following = [lanes[(lane + 1) % 8] for lane in range(8)]
            for lane in range(8):
                if running[lane] and following[lane] > 40.0:
                    results[ids[lane]] = -following[lane]
                    running[lane] = False
            for lane in range(8):
                if running[lane]:
                    value[lane] += following[lane]
                    lanes[lane] = value[lane]
        for lane in range(8):
            if running[lane]:
                results[ids[lane]] = value[lane] + (0.5 if lane == 0 else 0.0)
    return results


def _vulkan_runtime():
    for runtime in ("vulkan-lavapipe", "vulkan-moltenvk"):
        provisioned = provision(runtime)
        if provisioned.available and provisioned.mode == "host":
            env = dict(provisioned.env)
            if env.get("CROSSTL_CONFORMANCE_VKRUN"):
                return env
    return None


LANGUAGES = {"directx": "hlsl", "opengl": "glsl", "wgsl": "wgsl", "vulkan": None}


@pytest.mark.parametrize("target", LANGUAGES)
def test_the_invocations_that_stay_compute_what_they_did(tmp_path, target):
    language = LANGUAGES[target]
    if not shutil.which("spirv-as") or language and not lowering.can_lower(language):
        pytest.skip(f"the {target} compiler or spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    assembly = _translate(tmp_path, SMOOTH, target)
    if language:
        assembly = execution.as_spirv(language, assembly)
    if language == "wgsl":
        assembly = link_workgroup_tile(tmp_path, assembly)
    source, binary = tmp_path / "out.spvasm", tmp_path / "out.spv"
    source.write_text(assembly)
    # An assembled module takes the version it was disassembled from: 1.6 has rules that 1.3 does not.
    version = re.search(r"; Version: 1\.(\d)", assembly)
    recent = version is not None and int(version[1]) > 3
    environment = "vulkan1.3" if recent else "vulkan1.1"
    subprocess.run(
        ["spirv-as", "--target-env", environment, str(source), "-o", str(binary)],
        check=True,
    )
    entry = re.search(r'OpEntryPoint GLCompute %\S+ "([^"]+)"', assembly).group(1)
    values = [float((index * 7) % 5) for index in range(24)]
    files = [tmp_path / f"buffer{index}.bin" for index in range(3)]
    for count, rounds in ((24, 2), (13, 2), (21, 4), (3, 1), (0, 3)):
        files[0].write_bytes(struct.pack("<24f", *values))
        files[1].write_bytes(struct.pack("<4I", count, rounds, 0, 0))
        files[2].write_bytes(struct.pack("<24f", *[-7.0] * 24))
        kinds = ("in", "uniform", "inout")
        ran = subprocess.run(
            [
                env["CROSSTL_CONFORMANCE_VKRUN"],
                *(str(binary), entry, "3", "1", "1"),
                *(f"{i}:{kind}:{files[i]}" for i, kind in enumerate(kinds)),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            env=vulkan_environment(env),
        )
        assert ran.stdout.startswith("ok"), ran.stdout + ran.stderr
        results = list(struct.unpack("<24f", files[2].read_bytes()))
        assert results == _expected(values, count, rounds, 3), (count, rounds)


# Read from Metal, HLSL and GLSL output keep the pointer as an offset of their own.
POINTERS = """#include <metal_stdlib>
using namespace metal;
template <typename T> void raise(threadgroup T* part, const int n) {
  for (int k = 0; k < n; ++k) part[k] += k;
}
float ends(threadgroup float* part) { return part[0] * 100 + part[7]; }
kernel void k(const device float* in [[buffer(0)]], device float* out [[buffer(1)]],
              constant uint& count [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  threadgroup float lanes[16];
  if (i >= count) return;
  int half_ = i % 2;
  int first = half_ * 8;
  threadgroup float* part = &lanes[first];
  for (int k = 0; k < 8; ++k) part[k] = in[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int start = HALF * 8;
  threadgroup float* same = &lanes[start];
  raise(same, 8);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  out[i] = ENDS;
}
"""


@pytest.mark.parametrize(
    "index, ends",
    [
        # Every invocation computes this index, whose range HLSL and GLSL output need for a helper's literal indices.
        ("(i % 2)", "ends(same)"),
        # Only the invocations that stay may read the buffer.
        ("(int(in[i]) - 1) % 2", "same[0] * 100 + lanes[start + 7]"),
    ],
    ids=["computed", "read"],
)
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_pointers_formed_after_an_early_return_follow_their_index(
    tmp_path, target, index, ends
):
    source = POINTERS.replace("HALF", index).replace("ENDS", ends)
    buffers = [("f", [1.0, 2.0, 3.0, 4.0]), ("f", [-1.0] * 4), ("I", [3])]
    values = kernel_values(tmp_path, source, target, buffers, 4)
    assert values[1] == [108.0, 209.0, 310.0, -1.0]


COLUMNS = """
#include <metal_stdlib>
using namespace metal;
kernel void columns(device const float* data [[buffer(0)]],
                    device float* sums [[buffer(1)]],
                    constant uint2& shape [[buffer(2)]],
                    uint3 group [[threadgroup_position_in_grid]],
                    uint3 lid [[thread_position_in_threadgroup]],
                    uint3 size [[threads_per_threadgroup]]) {
    threadgroup float scratch[256];
    uint column = 4 * (group.x * size.x + lid.x);
    if (column >= shape.x) return;
    float total = 0;
    for (uint row = lid.y; row < shape.y; row += size.y)
        total += data[row * shape.x + column];
    if (size.y > 1) {
        scratch[lid.y * size.x + lid.x] = total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid.y == 0) {
            for (uint y = 1; y < size.y; ++y)
                total += scratch[y * size.x + lid.x];
        }
    }
    if (lid.y == 0) sums[column] = total;
}
"""


@pytest.mark.parametrize("rows,columns,width,height", [(2, 33, 9, 2), (31, 129, 32, 8)])
@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_partial_columns_keep_the_entire_group_at_the_barrier(
    tmp_path, target, rows, columns, width, height
):
    """Check one sum per four-column tile of the small reduction in #2021."""
    # Every lane stays for 33 columns. In the second group for 129 columns only
    # the eight lanes with lid.x == 0 contribute, but all 256 must synchronize.
    path = tmp_path / "columns.metal"
    path.write_text(COLUMNS)
    code = crosstl.translate(
        str(path),
        backend=target,
        format_output=False,
        source_options={"threadgroup_size": [width, height, 1]},
    )
    # A driver can produce the right answer even when lanes return before
    # the barrier. Check the original two targets before dispatch as well.
    if target in ("directx", "opengl"):
        barrier = (
            "GroupMemoryBarrierWithGroupSync();"
            if target == "directx"
            else "barrier();"
        )
        before, sync, _ = code.partition(barrier)
        assert sync and not re.search(r"\breturn\b", before), code

    groups = (columns + width * 4 - 1) // (width * 4)
    extent = groups * width * 4
    guard = -99.0
    data = [float(1 + (i * 7) % 127) for i in range(rows * columns)]
    expected = [guard] * extent
    for column in range(0, columns, 4):
        expected[column] = sum(data[column::columns])
    # Even an incorrectly active lane has storage. Its write would replace a guard.
    data.extend([guard] * (extent - columns))
    shape = [columns, rows, 0, 0]
    buffers = [("f", data), ("f", [guard] * extent), ("I", shape)]
    source, sums, params = run_code(
        tmp_path, VALUE_TARGETS[target], code, buffers, groups
    )
    assert source == data
    assert params == shape
    assert sums == expected


RETURNS = """shader main { shared bool marks[8];
  compute { layout(local_size_x = 8) in; buffer int* o; void main() {
    int id = int(gl_LocalInvocationID.x);
    if (o[id] > 7) { return; }
    if (o[id] == 0) { marks[id] = false; barrier(); return; }
    marks[id] = true;
    barrier();
    int n = 0;
    for (int i = 0; i < 8; i++) { if (marks[i]) n += 1; }
    o[id] = n;
  } }
}"""


@pytest.mark.parametrize("target", ["slang", "vulkan", "wgsl"])
def test_a_branch_that_returns_behind_its_barrier(tmp_path, target):
    buffers = [[0, 1, 2, 3, 0, 5, 6, 7]]
    (counts,) = _results(tmp_path, target, RETURNS, ".cgl", buffers)
    assert counts == [0, 6, 6, 6, 0, 6, 6, 6]
