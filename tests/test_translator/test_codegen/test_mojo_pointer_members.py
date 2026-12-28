"""Pointer members of structures in Mojo output, which cannot have the origin of the other pointers."""

import crosstl


def _translate(tmp_path, source, suffix):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend="mojo", format_output=False)


def test_pointer_members_convert_their_origin(tmp_path):
    source = """struct P { float* a; int n; };
__global__ void k(P p, float* b) {
    P q = {b, 3}; q.a = b + 1; q.a[1] = p.a[p.n]; q.a += 1; *q.a = 4; float* z = q.a; z[1] = 3; }"""
    code = _translate(tmp_path, source, ".cu")
    declaration, kernel = code.split("def k(")
    assert "    var a: UnsafePointer[Float32, MutUntrackedOrigin]\n" in declaration
    assert "@fieldwise_init" not in declaration
    assert (
        "        self.a = a.unsafe_origin_cast[MutUntrackedOrigin]()\n" in declaration
    )
    assert "        self.n = n\n" in declaration
    for line in (
        "var q: P = P(b, 3)",
        "q.a = ((b + 1)).unsafe_origin_cast[MutUntrackedOrigin]()",
        "q.a[1] = p.a[Int(p.n)]",
        "q.a += 1",
        "q.a[] = 4",
        "var z: UnsafePointer[Float32, MutAnyOrigin] = q.a.as_unsafe_any_origin()",
    ):
        assert f"    {line}\n" in kernel


def test_argument_buffers_hold_textures_samplers_and_pointers(tmp_path):
    source = """#include <metal_stdlib>
using namespace metal;
struct A { texture2d<float> t [[id(0)]]; sampler s [[id(1)]]; device float* o [[id(2)]]; };
kernel void k(constant A& a [[buffer(0)]]) { a.o[0] = a.t.sample(a.s, float2(0.5), level(0)).x; }"""
    code = _translate(tmp_path, source, ".metal")
    assert "    var o: UnsafePointer[Float32, MutUntrackedOrigin]\n" in code
    assert "    a.o[0] = sample_lod_sampler(a.t, a.s, " in code


def test_structures_without_pointers_keep_the_generated_constructor(tmp_path):
    source = "struct P { float a; int n; }; __global__ void k(P p, float* b) { b[p.n] = p.a; }"
    code = _translate(tmp_path, source, ".cu")
    assert "@fieldwise_init\nstruct P(TrivialRegisterPassable):\n" in code
