"""OpenCL C kernels in CUDA, HIP and Mojo output keep their argument list.

The kernels of those languages take buffers, images and plain values as arguments, as OpenCL C kernels do, and declare
their ``__local`` arguments. A helper's pointer names the memory it points into where the target's pointer types do.
"""

from __future__ import annotations

import re

import pytest

import crosstl
from crosstl.backend.OpenCL.target_lowering import OpenCLTargetUnsupportedError
from tools.coverage import validators

TARGETS = ("cuda", "hip", "mojo")

KERNELS = """
__constant float table[4] = {1.0f, 2.0f, 3.0f, 4.0f};
float total(__global const float* p, int n) {
    float s = 0;
    for (int i = 0; i < n; i++) s += p[i];
    return s;
}
void bump(__global float* p, float v) { *p += v; p[1] = v; }
__kernel void scale(__global const float* in, __global float* restrict out, const float k, uint n) {
    size_t i = get_global_id(0);
    if (i < n) out[i] = in[i] * k + table[i & 3];
}
__kernel void second(__global const float* in, __global float* out, __local float* tmp, int n) {
    size_t l = get_local_id(0);
    tmp[l] = in[get_global_id(0)];
    barrier(CLK_LOCAL_MEM_FENCE);
    out[get_group_id(0)] = tmp[l] + total(in, n);
    bump(out + 4, 2.0f);
}
"""

LOCAL_POINTERS = """
int peek(__local int* q) { return *q + q[1]; }
int twice(__local int* q, int n) { return peek(q + n) + peek(&q[1]); }
int element(__global const int* q, int n) { return q[n]; }
__kernel void k(__global int* d, __local int* scratch) {
    __local int box[16];
    uint l = get_local_id(0);
    box[l] = d[l];
    scratch[l] = d[l];
    barrier(CLK_LOCAL_MEM_FENCE);
    d[l] = twice(box, 2) + twice(1 + box, 0) + twice(scratch, 1) + element(d, 3);
}
"""

STRUCT_POINTERS = """
typedef struct { float4 pos; float mass; int id; } Body;
void step(__global Body* b, float dt) { b->pos.x += dt * b->mass; b->id++; }
__kernel void run(__global Body* bodies, __constant float* w, float4 shift, float dt) {
    uint i = get_global_id(0);
    step(&bodies[i], dt);
    bodies[i].pos += shift * w[0];
}
"""

PRIVATE_POINTERS = """
typedef struct { float a; float b; } Pair;
void store(float* q, float v) { *q = v; }
float through_parameter(float x) { store(&x, x + 1.0f); return x; }
__kernel void k(__global float* d) {
    Pair p;
    p.a = 1.0f;
    store(&p.b, d[0]);
    int i = 2;
    int* ip = &i;
    *ip = 3;
    d[1] = p.a + p.b + through_parameter(d[2]) + i;
}
"""

VOLATILE_COUNTERS = """
__kernel void hist(__global const uint* in, volatile __global uint* bins, volatile __global ulong* big) {
    atomic_inc(&bins[in[get_global_id(0)] & 15]);
    atomic_add(bins + 16, 2u);
}
"""

IMAGES = """
__kernel void blur(__read_only image2d_t src, __write_only image2d_t dst, __global const float* gain) {
    int2 p = (int2)(get_global_id(0), get_global_id(1));
    write_imagef(dst, p, read_imagef(src, p) * gain[0]);
}
"""

PROGRAMS = {
    "kernels": KERNELS,
    "local-pointers": LOCAL_POINTERS,
    "struct-pointers": STRUCT_POINTERS,
    "private-pointers": PRIVATE_POINTERS,
    "volatile-counters": VOLATILE_COUNTERS,
}


def translate(tmp_path, source, target):
    path = tmp_path / "kernels.cl"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def parameters(code, name):
    """The names of the parameters of function ``name``, in order."""
    text = re.search(rf"\b{name}\(([^)]*)\)", code).group(1)
    if ":" in text:
        return [p.split(":")[0].split()[-1] for p in re.split(r",(?![^\[]*\])", text)]
    return [re.search(r"(\w+)$", p.strip()).group(1) for p in text.split(",")]


@pytest.mark.parametrize("target", TARGETS)
def test_kernels_keep_their_argument_list(tmp_path, target):
    code = translate(tmp_path, KERNELS, target)
    assert parameters(code, "scale")[2:] == ["k", "n"]
    assert len(parameters(code, "scale")) == 4
    # The __local argument is declared in the kernel; the others keep their order.
    assert len(parameters(code, "second")) == 3
    assert parameters(code, "second")[-1] == "n"
    assert "_Args" not in code and "ptr<" not in code and "ptr[" not in code


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("program", PROGRAMS)
def test_kernels_compile(tmp_path, program, target):
    code = translate(tmp_path, PROGRAMS[program], target)
    if not validators.available(target):
        pytest.skip(f"the {target} compiler is not installed")
    verdict = validators.validate(target, code)
    assert verdict.accepted, f"{verdict.log}\n{code}"


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_images_are_kernel_arguments(tmp_path, target):
    code = translate(tmp_path, IMAGES, target)
    assert f"blur({target}TextureObject_t src, {target}SurfaceObject_t dst" in code


def test_mojo_local_pointers_name_shared_memory(tmp_path):
    code = translate(tmp_path, LOCAL_POINTERS, "mojo")
    shared = (
        "UnsafePointer[Int32, MutUntrackedOrigin, address_space=AddressSpace.SHARED]"
    )
    assert f"def peek(q: {shared})" in code
    assert f"def twice(q: {shared}, n: Int32)" in code
    assert "def element(q: UnsafePointer[Int32, MutAnyOrigin], n: Int32)" in code
    assert "twice((box + 1), 0)" in code


def test_mojo_refuses_a_parameter_of_two_kinds_of_memory(tmp_path):
    source = """
    int first(int* q) { return *q; }
    __kernel void k(__global int* d) {
        __local int box[4];
        d[1] = first(box) + first(d);
    }
    """
    with pytest.raises(OpenCLTargetUnsupportedError, match="'q' of 'first'"):
        translate(tmp_path, source, "mojo")
    assert "first(box)" in translate(tmp_path, source, "cuda")


def test_mojo_takes_the_address_of_variables(tmp_path):
    code = translate(tmp_path, PRIVATE_POINTERS, "mojo")
    assert "store(UnsafePointer(to=p.b).as_unsafe_any_origin(), d[0])" in code
    # A parameter whose address is taken is a copy of the argument that the function may write.
    assert "def through_parameter(var x: Float32)" in code


def test_mojo_refuses_the_address_of_a_component():
    shader = """
    shader S {
        void set(ptr<float> q) { q[0] = 1.0; }
        compute {
            layout(local_size_x = 1) in;
            void main() { vec3 v = vec3(0.0); set(&v.y); }
        }
    }
    """
    from crosstl.translator import parse
    from crosstl.translator.codegen.mojo_codegen import MojoCodeGen
    from crosstl.translator.refusals import MojoRefusal

    with pytest.raises(MojoRefusal, match="address in Mojo"):
        MojoCodeGen().generate(parse(shader))


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_atomics_on_volatile_buffers_cast_the_qualifier_away(tmp_path, target):
    code = translate(tmp_path, VOLATILE_COUNTERS, target)
    assert "volatile unsigned int* bins" in code
    assert "atomicAdd(const_cast<unsigned int*>(&bins[" in code
    assert "atomicAdd(&" not in code


def test_metal_threadgroup_pointer_parameters_name_shared_memory_in_mojo(tmp_path):
    path = tmp_path / "k.metal"
    path.write_text("""
#include <metal_stdlib>
using namespace metal;
void shift(threadgroup int* a, uint i) { a[i] = a[i + 1]; }
kernel void k(device int* d [[buffer(0)]], uint i [[thread_position_in_threadgroup]]) {
    threadgroup int t[8];
    t[i] = d[i];
    shift(t + 2, 0);
    d[i] = t[i];
}
""")
    code = crosstl.translate(str(path), backend="mojo", format_output=False)
    assert (
        "def shift(a: UnsafePointer[Int32, MutUntrackedOrigin, address_space=AddressSpace.SHARED], i: UInt32)"
        in code
    )


def test_a_constant_structure_with_padding_between_its_members(tmp_path):
    path = tmp_path / "kernel.cu"
    path.write_text(
        "struct Params { float radius, damping; uint3 grid; uint cells; float3 origin, cell; };\n"
        "__constant__ Params params;\n"
        "__global__ void k(float* o) {\n"
        "  o[0] = params.radius + params.grid.y + params.cells + params.origin.z + params.cell.x;\n"
        "}\n"
    )
    code = crosstl.translate(str(path), backend="opencl", format_output=False)
    # A uint3 of OpenCL C is aligned to 16 bytes and one of CUDA to 4, so ``grid`` has a type of 12 bytes.
    offsets = "".join(
        f'_Static_assert(__builtin_offsetof(Params, {member}) == {offset}, "{member}");\n'
        for member, offset in (
            ("damping", 4),
            ("grid", 8),
            ("cells", 20),
            ("origin", 24),
            ("cell", 36),
        )
    )
    if validators.available("opencl"):
        verdict = validators.validate("opencl", f"{code}\n{offsets}")
        assert verdict.accepted, verdict.log
