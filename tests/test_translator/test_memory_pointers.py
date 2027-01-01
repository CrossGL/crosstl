"""Slang, WGSL and Rust output write a pointer as the memory it points into and the indices that lead there.

Slang's structured buffers have no address a ``T*`` could hold, a WGSL pointer can be neither stored nor moved, and
rust-gpu's logical addressing has no pointer arithmetic. ``semantics.memory_pointers`` therefore names the memory
where a pointer is dereferenced and passes its index to helper functions (#3078, #5486).
"""

from __future__ import annotations

import re
import shutil
import struct
import subprocess

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic
from tests.conformance import vulkan_resources
from tests.conformance.runtimes import provision
from tests.kernel_value_helpers import implicit_tile_layout, vulkan_environment
from tools.coverage import execution, lowering, validators

LOCAL = """shader Probe {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* fin;
        buffer float* outp;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            float* p = &outp[i];
            *p = fin[i] * 2.0;
            *p += *p * 4.0 + 1.0;
        }
    }
}
"""

ARITHMETIC = """shader Probe {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* fin;
        buffer float* outp;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            float* p = outp + i;
            *p = fin[i];
            float* q = p - i;
            q[i] = *(q + i) * 4.0;
            q = q + i;
            *q += 1.0;
        }
    }
}
"""

# #3078: a helper's pointer parameter receives the buffer and a view of it.
HELPER = """shader Views {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* data;
        void store(float* p, uint i) { p[i] = 1.0; }
        void main() {
            float* p = data + 1;
            p[0] = 1.0;
            store(data, 0u);
            store(p, 2u);
        }
    }
}
"""

STRUCTS = """struct Particle { vec4 pos; float mass; };
shader Walk {
    compute {
        layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
        buffer Particle* parts;
        buffer float* other;
        uniform uint count;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            Particle* p = &parts[i];
            Particle* end = parts + count;
            p->mass = p->mass * 2.0;
            (*p).pos.x += 1.0;
            for (Particle* it = parts; it < end; it++) {
                it->mass += 1.0;
            }
            float* f = i > 3u ? &other[1] : other + 2;
            *f = float(end - p);
        }
    }
}
"""

# Slang input: the importer keeps the buffers as RWStructuredBuffer<T> declarations.
SLANG_SOURCE = """RWStructuredBuffer<float> fin;
RWStructuredBuffer<float> outp;
[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    float* p = &outp[0] + i;
    *p = fin[i];
    float* q = p - i;
    q[i] = *(q + i) * 4.0f;
    q = q + i;
    *q += 1.0f;
}
"""


def _translate(tmp_path, source, suffix=".cgl"):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend="slang")


def _lines(code):
    return [" ".join(line.split()) for line in code.splitlines() if line.strip()]


def _compile(tmp_path, code):
    """Compile ``code`` to SPIR-V with slangc and check it with spirv-val, where both are installed."""
    slangc, spirv_val = shutil.which("slangc"), shutil.which("spirv-val")
    if not slangc:
        return
    source, binary = tmp_path / "out.slang", tmp_path / "out.spv"
    source.write_text(code)
    compiled = subprocess.run(
        [slangc, str(source), "-target", "spirv", "-o", str(binary)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert compiled.returncode == 0, compiled.stderr + code
    if spirv_val:
        checked = subprocess.run(
            [spirv_val, "--target-env", "vulkan1.2", str(binary)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert checked.returncode == 0, checked.stderr + code


def test_a_pointer_to_a_buffer_element_is_its_offset(tmp_path):
    code = _translate(tmp_path, LOCAL)
    lines = _lines(code)
    assert "int p = int(i);" in lines
    assert "outp[uint(p)] = fin[i] * 2.0;" in lines
    assert "outp[uint(p)] += outp[uint(p)] * 4.0 + 1.0;" in lines
    assert "float*" not in code and "*p" not in code
    _compile(tmp_path, code)


def test_pointer_definition_does_not_resolve_the_address_twice(tmp_path, monkeypatch):
    from unittest.mock import call, patch

    from crosstl.translator.semantics.memory_pointers import PointerLowering

    resolutions = []
    defined = PointerLowering.defined

    def track(self, instance, name, value):
        # Both settling and rewriting a definition need its address. Neither
        # should walk the initializer again just to find out if it is null.
        with patch.object(self, "pointer", wraps=self.pointer) as pointer:
            place = defined(self, instance, name, value)
        if name == "p":
            resolutions.append(pointer.call_args_list.count(call(instance, value)))
        return place

    monkeypatch.setattr(PointerLowering, "defined", track)
    code = _translate(tmp_path, LOCAL)
    assert "int p = int(i);" in _lines(code)
    assert resolutions and set(resolutions) == {1}


def test_pointer_arithmetic_moves_the_offset(tmp_path):
    code = _translate(tmp_path, ARITHMETIC)
    lines = _lines(code)
    for line in (
        "int p = int(i);",
        "outp[uint(p)] = fin[i];",
        "int q = p - int(i);",
        "outp[uint(q + int(i))] = outp[uint(q + int(i))] * 4.0;",
        "q = q + int(i);",
        "outp[uint(q)] += 1.0;",
    ):
        assert line in lines, code
    _compile(tmp_path, code)


def test_a_helper_pointer_parameter_takes_the_offset(tmp_path):
    code = _translate(tmp_path, HELPER)
    lines = _lines(code)
    assert "void store(int p, uint i)" in lines
    assert "data[uint(p + int(i))] = 1.0;" in lines
    assert "int p = 1;" in lines
    assert "data[uint(p)] = 1.0;" in lines
    assert "store(0, 0u);" in lines
    assert "store(p, 2u);" in lines
    _compile(tmp_path, code)


def test_members_loops_conditionals_and_differences(tmp_path):
    code = _translate(tmp_path, STRUCTS)
    lines = _lines(code)
    for line in (
        "int p = int(i);",
        "int end = int(count);",
        "parts[uint(p)].mass = parts[uint(p)].mass * 2.0;",
        "parts[uint(p)].pos.x += 1.0;",
        "for (int it = 0; it < end; it++)",
        "parts[uint(it)].mass += 1.0;",
        "int f = (i > 3u ? 1 : 2);",
        "other[uint(f)] = float(end - p);",
    ):
        assert line in lines, code
    _compile(tmp_path, code)


def test_imported_slang_pointers_into_structured_buffers(tmp_path):
    code = _translate(tmp_path, SLANG_SOURCE, ".slang")
    lines = _lines(code)
    assert "int p = int(i);" in lines
    assert "outp[uint(q + int(i))] = outp[uint(q + int(i))] * 4.0;" in lines
    _compile(tmp_path, code)


def test_a_pointer_that_a_function_moves_and_returns_is_its_offset(tmp_path):
    source = """shader S {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* a;
        float* pick(float* p) { while (p[0] > 1.0) { p++; } return p; }
        void main() { float* p = pick(a); *p = 1.0; }
    }
}
"""
    code = _translate(tmp_path, source)
    lines = _lines(code)
    assert "while (a[uint(p)] > 1.0)" in lines, code
    assert "int p = int(pick());" in lines, code
    assert "a[uint(p)] = 1.0;" in lines, code
    _compile(tmp_path, code)


def test_a_pointer_into_a_local_array_is_its_index(tmp_path):
    source = """shader S {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* a;
        void main() {
            float arr[4];
            float* p = &arr[1];
            *p = 1.0;
            p[1] = 2.0;
            a[0] = arr[1] + arr[2];
        }
    }
}
"""
    code = _translate(tmp_path, source)
    lines = _lines(code)
    assert "int p = 1;" in lines
    assert "arr[uint(p)] = 1.0;" in lines
    assert "arr[uint(p + 1)] = 2.0;" in lines
    _compile(tmp_path, code)


def test_a_helper_called_with_two_buffers_is_written_for_each(tmp_path):
    source = """shader S {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* a;
        buffer float* b;
        void store(float* p) { *p = 1.0; }
        void main() { store(a); store(b); }
    }
}
"""
    code = _translate(tmp_path, source)
    lines = _lines(code)
    assert "void store_a()" in lines and "a[0] = 1.0;" in lines
    assert "void store_b()" in lines and "b[0] = 1.0;" in lines
    assert "store_a();" in lines and "store_b();" in lines
    _compile(tmp_path, code)


# An OpenCL C kernel whose helpers take pointers into every kind of memory.
KERNEL = """typedef struct { float4 pos; float mass; int hits[4]; } Part;
void bump(__global int* c, int n) { atomic_add(c, n); }
void count(volatile __local int* c) { atomic_inc(c); }
void move_one(__global Part* p, float d) { p->pos.x += d; (*p).hits[1] = 3; }
float sum(__global const float* v, int n) {
    float s = 0.0f;
    __global const float* end = v + n;
    while (v < end) { s += *v++; }
    return s;
}
void fill(float* a, int n) { for (int i = 0; i < n; ++i) a[i] = (float)i; }
void exchange(float* a, float* b) { float t = *a; *a = *b; *b = t; }
void adjust(float* a, float* b, float* c) { *a += 1.0f; *b *= 3.0f; c[0] = c[1] + *a; }
float tail(__local const float* t, int k) { __local const float* q = &t[k]; return *q + q[0]; }
__kernel __attribute__((reqd_work_group_size(1, 1, 1)))
void run(__global Part* parts, __global float* data, __global int* counters, __global float* outp) {
    int i = get_global_id(0);
    __local int seen;
    __local float tile[8];
    float a[8];
    float x = 1.0f, y = 2.0f;
    fill(a, 8);
    fill(a + 2, 3);
    exchange(&a[0], &a[1]);
    exchange(&x, &y);
    seen = 0;
    count(&seen);
    count(&seen);
    bump(&counters[1], 5);
    bump(counters, 2);
    move_one(&parts[1], x);
    bump(&parts[1].hits[2], 4);
    tile[1] = 2.0f;
    tile[5] = x;
    outp[0] = (float)seen + sum(data + 4, 4) * 10.0f + sum(data, 3) * 1000.0f;
    outp[1] = tail(tile + 4, 1) + tail(tile, 1);
    exchange(&outp[2], &a[3]);
    adjust(&a[1], &a[1], a + 2);
    outp[3] = a[1] + a[2] * 10.0f + a[3] * 100.0f + x * 1000.0f + y * 10000.0f;
}
"""
TARGETS = ("slang", "wgsl", "rust")
_PARTS = [float(value) for value in range(1, 25)]
_BUFFERS = [
    ("f", _PARTS),
    ("f", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
    ("i", [0, 0]),
    ("f", [0.0, 0.0, 50.0, 0.0]),
]


@pytest.mark.parametrize("target", TARGETS)
def test_kernel_helpers_name_the_memory_their_pointers_point_into(tmp_path, target):
    path = tmp_path / "kernel.cl"
    path.write_text(KERNEL)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    lines = _lines(code)
    expected = {
        "slang": [
            "void bump_counters(int c, int n)",
            "void bump_parts(int c_index0, int c, int n)",
            "void count()",
            "InterlockedAdd(seen, 1);",
            "void move_one(int p, float d)",
            "parts[uint(p)].pos.x += d;",
            "void fill(inout float a[8], int a_offset, int n)",
            "fill(a, 2, 3);",
            "s += data[uint(v++)];",
        ],
        "wgsl": [
            "fn count() {",
            "fn fill(a: ptr<function, array<f32, 8>>, a_offset: i32, n: i32) {",
            "fill(&a, 2, 3);",
        ],
        "rust": [
            "pub fn fill(a_ref: &mut [f32; 8], a_offset: i32, n: i32) -> () {",
            "fill(&mut a, 2, 3);",
        ],
    }[target]
    for line in expected:
        assert line in lines, code
    assert "ptr<f32>" not in code


def _vulkan_runtime():
    for runtime in ("vulkan-lavapipe", "vulkan-moltenvk"):
        provisioned = provision(runtime)
        if provisioned.available and provisioned.mode == "host":
            env = dict(provisioned.env)
            if env.get("CROSSTL_CONFORMANCE_VKRUN"):
                return env
    return None


def _buffer_arguments(assembly, files):
    """Bind fixture buffers in descriptor order, including gaps left by source constants."""
    slots = vulkan_resources.buffer_bindings(assembly)
    if len(slots) < len(files) and "OpTypeImage" not in assembly:
        # A compiler may have removed an unused input. Keep its place in a dense fixture.
        for i in range(len(files)):
            slots.setdefault((0, i), "inout")
    assert len(slots) == len(
        files
    ), f"Cannot match {len(files)} buffers to {sorted(slots)}"
    return [
        f"{group}.{binding}:{mode}:{path}"
        for ((group, binding), mode), path in zip(sorted(slots.items()), files)
    ]


def test_fixture_buffers_follow_the_spirv_slots_and_modes():
    assembly = """
OpDecorate %table DescriptorSet 2
OpDecorate %table Binding 4
OpDecorate %weights DescriptorSet 0
OpDecorate %weights Binding 4
OpDecorate %params DescriptorSet 0
OpDecorate %params Binding 1
%s = OpTypePointer StorageBuffer %B
%u = OpTypePointer Uniform %C
%table = OpVariable %s StorageBuffer
%weights = OpVariable %s StorageBuffer
%params = OpVariable %u Uniform
"""
    assert _buffer_arguments(assembly, ["constants", "input", "output"]) == [
        "0.1:uniform:constants",
        "0.4:inout:input",
        "2.4:inout:output",
    ]
    with pytest.raises(AssertionError, match="Cannot match"):
        _buffer_arguments(assembly, ["a", "b"])


def test_a_folded_constant_can_leave_the_first_buffer_binding_empty():
    assembly = """
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 1
%p = OpTypePointer StorageBuffer %B
%out = OpVariable %p StorageBuffer
"""
    assert _buffer_arguments(assembly, ["out"]) == ["0.1:inout:out"]
    # A dense fixture may also include an unused input removed by the compiler.
    assert _buffer_arguments(assembly, ["in", "out"]) == [
        "0.0:inout:in",
        "0.1:inout:out",
    ]
    with pytest.raises(AssertionError, match="Cannot match"):
        _buffer_arguments(assembly.replace("Binding 1", "Binding 7"), ["in", "out"])


def _run(tmp_path, env, assembly, buffers, groups=1):
    """The contents of ``buffers`` after ``groups`` workgroups of the compute ``assembly``."""
    source, binary = tmp_path / "out.spvasm", tmp_path / "out.spv"
    source.write_text(assembly)
    subprocess.run(["spirv-as", str(source), "-o", str(binary)], check=True)
    files = [tmp_path / f"buffer{index}.bin" for index in range(len(buffers))]
    for path, (kind, values) in zip(files, buffers):
        path.write_bytes(struct.pack(f"<{len(values)}{kind}", *values))
    entry = re.search(r'OpEntryPoint GLCompute %\S+ "([^"]+)"', assembly).group(1)
    images = []
    if "OpTypeImage" in assembly:
        records = vulkan_resources.declarations(assembly)
        images = [f"res:{vulkan_resources.manifest(records, tmp_path)}"]
    ran = subprocess.run(
        [
            env["CROSSTL_CONFORMANCE_VKRUN"],
            str(binary),
            entry,
            *(str(groups), "1", "1"),
            *_buffer_arguments(assembly, files),
            *images,
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env=vulkan_environment(env),
    )
    assert ran.returncode == 0 and ran.stdout.startswith("ok"), ran.stdout + ran.stderr
    return [
        list(struct.unpack(f"<{len(values)}{kind}", path.read_bytes()))
        for path, (kind, values) in zip(files, buffers)
    ]


def _link_workgroup_tile(tmp_path, assembly):
    """Check Naga's original SPIR-V first and the linked module under Vulkan rules."""
    linked = implicit_tile_layout(assembly)
    if validator := shutil.which("spirv-val"):
        vulkan = validators.spirv_environment([linked])
        for name, source, flags in (
            ("naga", assembly, []),
            ("linked", linked, ["--target-env", vulkan]),
        ):
            path = tmp_path / f"{name}.spv"
            subprocess.run(
                ["spirv-as", "-o", str(path), "-"], input=source, text=True, check=True
            )
            subprocess.run([validator, *flags, str(path)], check=True)
    return linked


@pytest.mark.parametrize("target", TARGETS)
def test_kernel_pointers_reach_the_memory_they_reach_in_c(tmp_path, target):
    if not shutil.which("spirv-as") or not lowering.can_lower(target):
        pytest.skip(f"the {target} compiler or spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    path = tmp_path / "kernel.cl"
    path.write_text(KERNEL)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assembly = execution.as_spirv(target, code)
    assert assembly, code
    if target == "wgsl":
        assembly = _link_workgroup_tile(tmp_path, assembly)
    parts, data, counters, outp = _run(tmp_path, env, assembly, _BUFFERS)
    assert parts[12] == _PARTS[12] + 2.0  # parts[1].pos.x
    assert struct.pack("<f", parts[18]) == struct.pack("<i", 3)  # parts[1].hits[1]
    # The next field receives an atomic increment through a pointer.
    before = struct.unpack("<i", struct.pack("<f", _PARTS[19]))[0]
    assert struct.pack("<f", parts[19]) == struct.pack("<i", before + 4)
    for index, original in enumerate(_PARTS):
        if index not in (12, 18, 19):
            assert parts[index] == original
    assert data == _BUFFERS[1][1]
    assert counters == [2, 5]
    assert outp == [6262.0, 8.0, 1.0, 17533.0]


METAL = """#include <metal_stdlib>
using namespace metal;
void bump(threadgroup atomic_int& c) { atomic_fetch_add_explicit(&c, 1, memory_order_relaxed); }
float load(device const float* v, uint i) { return v[i]; }
void grow(device float& x, float by) { x = x * 2.0 + by; }
kernel void run(device float* source [[buffer(0)]], device float* out [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
    threadgroup atomic_int seen;
    bump(seen);
    out[i] = load(source, i) + load(source + 4, i);
    grow(out[i], 1.0);
}
"""


@pytest.mark.parametrize(
    "target, expected",
    [
        (
            "slang",
            [
                "groupshared int seen;",
                "InterlockedAdd(seen, 1);",
                "float load(int v, uint i)",
                "out_[i] = load(0, i) + load(4, i);",
            ],
        ),
        (
            "wgsl",
            [
                "var<workgroup> seen: atomic<i32>;",
                "atomicAdd(&seen, 1);",
                "fn load(v: i32, i: u32) -> f32 {",
                "out_[i] = (load(0, i) + load(4, i));",
            ],
        ),
    ],
)
def test_metal_references_and_pointers_name_the_entry_points_memory(
    tmp_path, target, expected
):
    path = tmp_path / "kernel.metal"
    path.write_text(METAL)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    lines = _lines(code)
    for line in expected:
        assert line in lines, code


def test_a_pointer_local_into_an_entry_points_buffer_is_its_index_in_wgsl(tmp_path):
    path = tmp_path / "kernel.metal"
    path.write_text("""#include <metal_stdlib>
using namespace metal;
kernel void run(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    device float* p = &out[i];
    *p += *p * 4.0f + 1.0f;
    float x = 1.0f;
    thread float* q = &x;
    *q = 2.0f;
    out[0] = x;
}
""")
    code = crosstl.translate(str(path), backend="wgsl", format_output=False)
    lines = _lines(code)
    assert "out_[u32(p)] += ((out_[u32(p)] * 4.0) + 1.0);" in lines, code
    assert "let q = &x;" in lines and "*q = 2.0;" in lines, code


def test_a_kernels_pointer_to_a_private_variable_is_the_variable(tmp_path):
    path = tmp_path / "kernel.cl"
    path.write_text("""__kernel __attribute__((reqd_work_group_size(1, 1, 1)))
void run(__global float* a) {
    float x = 1.0f;
    float* q = &x;
    *q += 2.0f;
    a[0] = x;
}
""")
    code = crosstl.translate(str(path), backend="wgsl", format_output=False)
    assert "x += 2.0;" in _lines(code), code


RUST_SLICES = """#![no_std]
use spirv_std::glam::*;
use spirv_std::spirv;
fn fetch(values: &[i32], j: usize) -> f32 { values[j] as f32 * 0.25 }
fn put(out: &mut [f32], j: usize, x: f32) { out[j] = x; }
#[spirv(compute(threads(1)))]
pub fn run(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] values: &[i32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] sums: &mut [f32],
) {
    let i = id.x as usize;
    put(sums, i, fetch(values, i));
}
"""


def test_slices_a_rust_helper_takes_are_the_buffers(tmp_path):
    path = tmp_path / "kernel.rs"
    path.write_text(RUST_SLICES)
    slang = _lines(crosstl.translate(str(path), backend="slang", format_output=False))
    assert "float fetch(StructuredBuffer<int> values, uint j)" in slang
    assert "put(sums, i, fetch(values, i));" in slang
    wgsl = _lines(crosstl.translate(str(path), backend="wgsl", format_output=False))
    assert "fn fetch(j: u32) -> f32 {" in wgsl
    assert "put(i, fetch(i));" in wgsl


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "helper, call",
    [
        # An atomic operation on memory of another type.
        ("void f(__global int* p) { atomic_inc(p); }", "f((__global int*)a);"),
        # A pointer that moves over a scalar.
        ("void f(float* p) { p[1] = 1.0f; }", "float x; f(&x); a[0] = x;"),
    ],
)
def test_pointers_without_one_memory_are_refused(tmp_path, helper, call, target):
    path = tmp_path / "kernel.cl"
    path.write_text(
        f"{helper}\n__kernel __attribute__((reqd_work_group_size(1, 1, 1)))\n"
        "void k(__global float* a, __global float* b) {\n"
        f"    int i = get_global_id(0);\n    {call}\n}}\n"
    )
    with pytest.raises((TranslationDiagnostic, ValueError)):
        crosstl.translate(str(path), backend=target, format_output=False)


def test_a_local_that_shares_the_name_of_the_memory_keeps_its_value(tmp_path):
    source = """shader S {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* data;
        void store(float* p, float data, int n) { p[n] = data; }
        void main() { store(data, 2.0, 1); }
    }
}
"""
    code = _translate(tmp_path, source)
    lines = _lines(code)
    assert "void store(float data_value, int n)" in lines
    assert "data[n] = data_value;" in lines
    _compile(tmp_path, code)
