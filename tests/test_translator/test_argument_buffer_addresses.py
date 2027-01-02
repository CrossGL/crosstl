"""Metal argument buffers whose pointers lead to further buffers, in targets with 64-bit addresses."""

import struct
import subprocess

import pytest

import crosstl
from crosstl.translator.semantics.argument_buffer_addresses import (
    ArgumentBufferAddressError,
)
from tests.test_translator.test_device_addresses import _module, _runtime
from tools.coverage import validators

TARGETS = ["opengl", "slang", "vulkan"]
HEADER = """#include <metal_stdlib>
using namespace metal;
struct Item { float3 a; float b; packed_float3 c; bool on; ushort s; half2 h; float3x3 n; };
struct Mesh {
  device Item* items; constant packed_float3* positions; device uint* words; constant Mesh* next;
};
float total(constant Mesh& mesh, uint i) { return mesh.positions[i].x + mesh.items[i].b; }
void mark(device Item* item, thread float& sum) { item->on = !item->on; item->c = item->a.zyx; sum += item->h.y; }
device uint* behind(constant Mesh* mesh, uint i) { return mesh->words + i; }
"""
KERNEL = (
    HEADER
    + "kernel void run(constant Mesh* mesh [[buffer(0)]], device float* o [[buffer(4)]]) { %s }"
)
# Statement and the floats it writes to ``o``. The last pointer of the structure leads to the structure itself.
BODIES = {
    "references": (
        "constant Mesh& far = mesh->next->next[0]; o[0] = total(far, 1); o[1] = far.positions[2].y;",
        [4 + 14, 8],
    ),
    "indexed_references": (
        "uint i = uint(o[7]); device Item& part = mesh[i].items[1]; part.b += 9; "
        "o[0] = mesh[i].items[1].b; mesh[i].items[1].s = ushort(405); o[1] = part.s;",
        [23, 405],
    ),
    "indexed_words": (
        "uint i = uint(o[7]); device uint& word = mesh[i].words[2]; word = 23; "
        "o[0] = mesh[i].words[2]; mesh[i].words[2] = 405; o[1] = word;",
        [23, 405],
    ),
    "copies": (
        "Item item = mesh->next->items[1]; o[0] = item.c.z + item.n[2].y; o[1] = item.on ? 1 : 2; o[2] = item.s; "
        "o[3] = item.h.x; mesh->next->items[0] = item; o[4] = mesh->items[0].n[1].z;",
        [17 + 25, 2, 300, 0.5, 23],
    ),
    "helpers": (
        "float sum = 1; constant Mesh* far = mesh->next; mark(&far->items[1], sum); o[0] = sum; "
        "o[1] = mesh->items[1].on; o[2] = mesh->items[1].c.x; o[3] = *behind(far, 2);",
        [1.25 + 1, 1, 13, 7],
    ),
    "steps": (
        "constant Mesh* at = mesh->next; for (int i = 0; i < 3; ++i) { at = at->next; } device uint* w = at->words; "
        "w += 2; o[0] = *w; ++w; *w = 11; o[1] = mesh->next->words[3]; "
        "constant float* f = (constant float*)at->positions; o[2] = f[4]; "
        "device ushort* half_words = (device ushort*)at->words; o[3] = half_words[4]; "
        "device float3* a = &at->items[1].a; o[4] = a->y;",
        [7, 11, 5, 7, 12],
    ),
    "chains": (
        "uint n = uint(o[7]); o[0] = mesh->next[n].next[n].words[n + 2]; o[1] = mesh[n].next->items[n + 1].b; "
        "o[2] = mesh->next[n].next[n].items[1].n[n + 1].z;",
        [7, 14, 23],
    ),
    "nulls": (
        "constant Mesh* far = mesh->next; o[0] = far != nullptr && far->items ? 1 : 2; far = nullptr; "
        "o[1] = far ? 1 : 2;",
        [1, 2],
    ),
    "atomics": (
        "device atomic_uint* counter = (device atomic_uint*)&mesh->next->words[1]; "
        "o[0] = atomic_fetch_add_explicit(counter, 5, memory_order_relaxed); o[1] = mesh->words[1];",
        [6, 11],
    ),
}


def _item(base):
    data = struct.pack("<3f4xf3f", *(base + lane for lane in range(1, 8)))
    data += struct.pack("<?xH2e8x", base == 0, 100 if base == 0 else 300, 0.5, 1.25)
    for column in range(3):
        data += struct.pack(
            "<3f4x", *(base + 7 + 3 * column + lane for lane in range(1, 4))
        )
    return data


def _values(tmp_path, body, target):
    env = _runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    binary, entry = _module(tmp_path, KERNEL % body, target, "metal")
    contents = [
        _item(0) + _item(10),
        struct.pack("<12f", *range(1, 13)),
        struct.pack("<8I", *range(5, 13)),
        bytes(32),
    ]
    files = [tmp_path / f"{index}.bin" for index in range(4)]
    for path, data in zip(files, contents):
        path.write_bytes(data)
    named = [f"{index}:inout:{path}" for index, path in enumerate(files, 1)]
    ran = subprocess.run(
        [env["CROSSTL_CONFORMANCE_VKRUN"], str(binary), entry, "1", "1", "1"]
        + [*named[:3], "0:addresses:-", named[3]],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert ran.returncode == 0 and ran.stdout.startswith("ok"), ran.stdout + ran.stderr
    return list(struct.unpack("<8f", files[3].read_bytes()))


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("name", BODIES)
def test_addresses_lead_to_the_memory_metal_reads(tmp_path, name, target):
    body, expected = BODIES[name]
    language = {"opengl": "glsl", "vulkan": "spirv"}.get(target, target)
    if not validators.available(language):
        pytest.skip(f"needs the {language} compiler")
    assert _values(tmp_path, body, target)[: len(expected)] == expected


def _translate(tmp_path, source, target):
    path = tmp_path / "in.metal"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", ["directx", "rust", "wgsl"])
def test_targets_without_addresses_say_which_pointer_it_is(tmp_path, target):
    with pytest.raises(ArgumentBufferAddressError, match="'Mesh.next' is an address"):
        _translate(tmp_path, KERNEL % "o[0] = mesh->next->positions[1].x;", target)


@pytest.mark.parametrize(
    "body",
    [
        "constant Mesh* at = mesh; for (int i = 0; i < 3; ++i) { at = at->next; } o[0] = at->words[0];",
        "o[0] = *behind(mesh, 1) + *behind(mesh->next, 1);",
        "o[0] = total(*mesh, 1) + total(*mesh->next, 1); device Item* i = mesh->items; i = mesh->next->items;",
    ],
)
def test_a_pointer_into_a_bound_buffer_has_no_address(tmp_path, body):
    try:
        code = _translate(tmp_path, KERNEL % body, "vulkan")
    except ArgumentBufferAddressError as error:
        assert "bound" in str(error)
    else:
        assert "total" in body and code


def test_one_pointer_in_the_bound_structure_keeps_its_buffer(tmp_path):
    source = """#include <metal_stdlib>
using namespace metal;
struct Scene { constant float* weights; uint count; };
kernel void run(constant Scene& scene [[buffer(0)]], device float* o [[buffer(1)]]) { o[0] = scene.weights[scene.count]; }"""
    code = _translate(tmp_path, source, "slang")
    assert "StructuredBuffer<float>" in code and "uint64_t" not in code


ONE_TABLE = """#include <metal_stdlib>
using namespace metal;
struct Mesh { constant packed_float3* positions; constant uint* indices; };
struct Scene { constant Mesh* meshes; };
float get(constant Mesh%s m, uint i) { return m%spositions[m%sindices[i]].x; }
kernel void run(constant Scene& scene [[buffer(0)]], device float* o [[buffer(1)]], uint i [[thread_position_in_grid]]) { %s }"""


@pytest.mark.parametrize("target", ["slang", "vulkan"])
def test_one_table_of_pointers_is_an_array_of_buffers(tmp_path, target):
    """The index into the table chooses the buffer. A pointer that moves through the table has no such index."""
    chosen = ONE_TABLE % ("&", ".", ".", "o[i] = get(scene.meshes[i], 2);")
    moved = "constant Mesh* mesh = scene.meshes + i; ++mesh; o[i] = get(mesh, 2);"
    moved = ONE_TABLE % ("*", "->", "->", moved)
    address = {"slang": "uint64_t", "vulkan": "PhysicalStorageBuffer"}[target]
    assert address not in _translate(tmp_path, chosen, target)
    assert address in _translate(tmp_path, moved, target)


BINDLESS = """#include <metal_stdlib>
using namespace metal;
struct Part { constant uint* indices; array<texture2d<float>, 3> maps; sampler samp; };
struct Mesh { constant Part* parts; };
kernel void run(constant Mesh* meshes [[buffer(0)]],
                raytracing::instance_acceleration_structure scene [[buffer(1)]],
                device float4* o [[buffer(2)]], texture2d<float> fallback [[texture(0)]],
                uint i [[thread_position_in_grid]]) {
  constant Part& part = meshes[i].parts[1];
  texture2d<float> map = part.maps[2];
  if (raytracing::is_null_instance_acceleration_structure(scene)) return;
  o[0] = map.sample(part.samp, float2(0.5), level(0)) + part.indices[3];
  if (!is_null_texture(fallback)) o[1] = fallback.read(uint2(0));
}"""


@pytest.mark.parametrize("target", ["slang", "vulkan"])
def test_textures_behind_addresses_are_heap_indices(tmp_path, target):
    code = _translate(tmp_path, BINDLESS, target)
    if target == "slang":
        assert "uint64_t maps[3];" in code
        assert "ResourceDescriptorHeap[NonUniformResourceIndex(" in code
        assert "SamplerDescriptorHeap[NonUniformResourceIndex(" in code
    language = {"opengl": "glsl", "vulkan": "spirv"}.get(target, target)
    if validators.available(language):
        verdict = validators.validate(language, code, "compute")
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize("target", ["opengl", "slang", "vulkan", "wgsl"])
def test_the_host_tells_which_textures_are_unbound(tmp_path, target):
    source = """#include <metal_stdlib>
using namespace metal;
kernel void run(texture2d<float> t [[texture(0)]], texture2d<float, access::write> w [[texture(1)]],
                device float* o [[buffer(0)]]) { if (!is_null_texture(t) && !is_null_texture(w)) o[0] = 1; }"""
    code = _translate(tmp_path, source, target)
    assert "run_t_is_null" in code and "run_w_is_null" in code
    if target == "opengl":
        # The host states both answers.
        answers = "".join(
            f"#define CROSSGL_SPECIALIZE_run_{name}_is_null false\n" for name in "tw"
        )
        code = code.replace("core\n", "core\n" + answers, 1)
    language = {"opengl": "glsl", "vulkan": "spirv"}.get(target, target)
    if validators.available(language):
        verdict = validators.validate(language, code, "compute")
        assert verdict.accepted, verdict.log


EVERY_RESOURCE = """#include <metal_stdlib>
using namespace metal;
struct Part { texture2d<float, access::read_write> out; texture2d<uint> ids; depth2d<float> d; sampler s; texturecube<half> c; };
struct Mesh { constant Part* parts; };
fragment float4 run(constant Mesh* m [[buffer(0)]], float4 p [[position]]) {
  constant Part& part = m[int(p.x)].parts[1];
  part.out.write(float4(1), uint2(p.xy));
  float v = part.d.sample_compare(part.s, p.xy, 0.5) + part.ids.read(uint2(1)).x + part.c.sample(part.s, p.xyz).x;
  return part.out.read(uint2(2)) + v;
}
"""


@pytest.mark.parametrize("target", ["slang", "vulkan"])
def test_writable_depth_and_half_textures_behind_addresses(tmp_path, target):
    code = _translate(tmp_path, EVERY_RESOURCE, target)
    if target == "slang":
        assert "SamplerComparisonState cgl_heap_comparison_sampler(uint" in code
    language = "spirv" if target == "vulkan" else target
    if validators.available(language):
        verdict = validators.validate(language, code, "fragment")
        assert verdict.accepted, verdict.log


def test_varying_location_macros_leave_compute_addresses_visible(tmp_path):
    source = """#include <metal_stdlib>
using namespace metal;
struct Vertex { float4 position [[position]]; float2 uv; };
vertex Vertex point(uint i [[vertex_id]]) {
    Vertex outp;
    outp.position = float4(float(i), 0.0, 0.0, 1.0);
    outp.uv = float2(1.0, 2.0);
    return outp;
}
fragment float4 pixel(Vertex inpt [[stage_in]]) {
    return float4(inpt.uv, 0.0, 1.0);
}
struct Resources { device float3* positions; device uchar* flags; constant Resources* next; };
kernel void read(constant Resources* data [[buffer(0)]], device float* dest [[buffer(1)]]) {
    dest[0] = data->next->positions[1].x + float(data->next->flags[0]);
}
"""
    code = _translate(tmp_path, source, "opengl")
    assert "CROSSGL_LOCATION(" in code
    header = code.split("#if defined(GL_SPIRV)", 1)[0]
    assert "#extension GL_EXT_shader_8bit_storage : require" in header
    assert "buffer cgl_memory_uint8_1 " in header
    assert "buffer cgl_memory_uint64_t_8 " in header
    if compiler := validators.command("glslangValidator"):
        path = tmp_path / "stages.glsl"
        path.write_text(code)
        for stage in ("vert", "frag", "comp"):
            binary = tmp_path / f"{stage}.spv"
            run = subprocess.run(
                [
                    *compiler,
                    "--target-env",
                    "vulkan1.2",
                    "-S",
                    stage,
                    str(path),
                    "-o",
                    str(binary),
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert run.returncode == 0, run.stdout + run.stderr
