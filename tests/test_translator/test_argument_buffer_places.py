"""Metal argument buffers whose resources a shader reaches through structs, arrays, references, copies and helpers.

MSL lets an argument buffer hold structs and arrays that hold resources (MSL 4.0 section 2.13), and a shader can give
any part of it another name. The kernels run with a different texture in every element, so reading the wrong one shows.
"""

from __future__ import annotations

import re
import shutil
import struct
import subprocess

import pytest

import crosstl
from crosstl.translator.semantics.metal_argument_buffers import (
    ArgumentBufferUnsupportedError,
)
from tests.kernel_value_helpers import vulkan_environment
from tests.test_translator.test_memory_views import _vulkan_runtime
from tools.coverage import execution, lowering

LANGUAGES = {"directx": "hlsl", "opengl": "glsl", "vulkan": "spirv"}
HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
SIDE = 2  # Every texture is SIDE texels wide and high.

SCENE = HEADER + """
struct Surface { texture2d<float> base; float4 tint; };
struct Scene { Surface surfaces[3]; device const float4* offsets; float4 light; };

static float4 shade(constant Scene& scene, uint which, uint2 at) {
  return scene.surfaces[which].base.read(at) * scene.surfaces[which].tint + scene.offsets[which];
}
static float4 lit(constant Surface& surface, float4 light) {
  return surface.base.read(uint2(1, 0)) * light;
}
kernel void draw(constant Scene& scene [[buffer(0)]], device float4* out [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
  uint j = i + 1;
  constant Surface& second = scene.surfaces[j];
  texture2d<float> last = scene.surfaces[j + 1].base;
  j = 0;
  out[0] = shade(scene, 2, uint2(0, 1));
  out[1] = lit(scene.surfaces[i], scene.light) + lit(second, float4(1.0f));
  out[2] = second.tint + second.base.read(uint2(j, 0));
  out[3] = last.read(uint2(1, 1));
  Surface copied = scene.surfaces[i];
  copied.tint += 1.0f;
  out[4] = copied.tint + copied.base.read(uint2(0));
  out[5] = scene.surfaces[i].tint;
}
"""

SLOTS = HEADER + """
struct Slot { texture2d<float> pair[2]; float4 tint; float4 age; };

static float4 sum(device const Slot* slots, uint which) {
  return slots[which].pair[1].read(uint2(1, 0)) + slots[which].tint;
}
static float4 grow(device Slot& slot) {
  slot.age += 1.0f;
  return slot.pair[0].read(uint2(0, 1)) * slot.age;
}
kernel void draw(device Slot* slots [[buffer(0)]], device float4* out [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
  uint k = (i + 1) & 1u;
  device Slot& slot = slots[k];
  k = 0;
  slot.age += 10.0f;
  out[0] = slot.pair[1].read(uint2(k, 0)) + slot.age;
  out[1] = sum(slots, (i + 1) & 1u);
  out[2] = grow(slots[i & 1u]);
  out[3] = grow(slots[(i + 1) & 1u]);
  Slot copied = slots[(i + 1) & 1u];
  slots[(i + 1) & 1u].age = 0.0f;
  out[4] = copied.age + copied.pair[(i + 1) & 1u].read(uint2(1, 1));
}
"""


POINTERS = HEADER + """
enum Count { LISTS = 2 };
struct Spot { float3 position; float radius; packed_float3 colour; float power; };
struct Lists { constant Spot* spots; array<device float*, LISTS * 2> values; device const float* more[2]; };
struct Args { Lists lists; device Spot* target; float4 scale; };

static float total(constant Spot* spots, uint n) {
  float sum = 0.0f;
  for (uint i = 0; i < n; ++i) sum += spots[i].radius * spots[i].colour.z + spots[i].power;
  return sum;
}
static void store(constant Args& args, float value) {
  args.target[1].power = value;
  args.target[0].position = args.lists.spots[1].position;
}
"""

SINGLE_POINTERS = POINTERS + """
kernel void draw(constant Args& args [[buffer(0)]], device float4* out [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
  constant Spot* spots = args.lists.spots;
  out[0] = float4(total(args.lists.spots, 2), spots[1].position.y, spots[0].colour.x, args.scale.w);
  store(args, 9.0f);
}
"""

POINTER_ARRAYS = POINTERS + """
kernel void draw(constant Args& args [[buffer(0)]], device float4* out [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
  device float* list = args.lists.values[i % 4];
  list[1] = args.lists.values[3][i] + args.lists.more[i & 1][2];
  out[i] = args.scale;
}
"""

TWO_BUFFERS = HEADER + """
struct Surface { texture2d<float> base; sampler smp; float4 tint; };
static float4 shade(constant Surface& surface) {
  return surface.base.sample(surface.smp, float2(0.5f), level(0)) * surface.tint;
}
kernel void draw(constant Surface& front [[buffer(0)]], constant Surface& back [[buffer(1)]],
                 device float4* out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  out[i] = shade(front) + shade(back) * shade(front);
}
"""

REFUSED = {
    "member": ("args.surface.tex = other;", "member 'surface.tex'"),
    "element": ("Slot one = slots[i]; slots[i + 1] = one;", "an element"),
    "copy": ("Slot one = slots[i]; one = slots[i + 1];", "a whole struct"),
    "pointer": ("out[i] = through(&slots[i]);", "other than by selecting"),
    "recursion": ("out[i] = again(slots[i], 3);", "calls itself"),
    "effect": ("out[i] = shade(slots[i++]);", "has an effect"),
}
REFUSED_KERNEL = HEADER + """
struct Slot {{ texture2d<float> tex; float4 tint; }};
struct Args {{ Slot surface; }};
static float4 through(device const Slot* slot) {{ return slot->tex.read(uint2(0)); }}
static float4 again(device const Slot& slot, int n) {{
  return n > 0 ? again(slot, n - 1) : slot.tex.read(uint2(0));
}}
static float4 shade(device const Slot& slot) {{ return slot.tex.read(uint2(0)); }}
kernel void draw(device Args& args [[buffer(0)]], device Slot* slots [[buffer(1)]], device float4* out [[buffer(2)]],
                 texture2d<float> other [[texture(0)]], uint i [[thread_position_in_grid]]) {{
  {}
}}
"""


def _translate(tmp_path, source, target):
    path = tmp_path / "kernel.metal"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def _texels(texture):
    """Four different texels, none of which another texture has."""
    return [
        [100.0 * texture + 10 * texel + lane for lane in range(4)]
        for texel in range(SIDE * SIDE)
    ]


def _variables(assembly):
    """``{name: (set, binding, kind)}`` of the resources of a SPIR-V module, where a block without a name of its own
    has its type's. The kind is ``uniform``, ``inout`` (a storage buffer) or the number of an image's VkDescriptorType.
    """
    names = dict(re.findall(r'OpName (%\S+) "([^"]*)"', assembly))
    pointees = dict(re.findall(r"(%\S+) = OpTypePointer \S+ (%\S+)", assembly))
    elements = dict(re.findall(r"(%\S+) = OpType\w*Array (%\S+)", assembly))
    combined = set(re.findall(r"(%\S+) = OpTypeSampledImage", assembly))
    blocks = set(re.findall(r"OpDecorate (%\S+) Block\b", assembly))
    found = {}
    for name, pointer, storage in re.findall(
        r"(%\S+) = OpVariable (%\S+) (\w+)", assembly
    ):
        binding = re.search(rf"OpDecorate {name} Binding (\d+)", assembly)
        if binding is None:
            continue
        held = pointees[pointer]
        if storage == "UniformConstant":
            kind = 1 if elements.get(held, held) in combined else 2
        else:
            uniform = storage == "Uniform" and held in blocks
            kind = "uniform" if uniform else "inout"
        group = re.search(rf"OpDecorate {name} DescriptorSet (\d+)", assembly)
        place = (int(group.group(1)) if group else 0, int(binding.group(1)), kind)
        found[names.get(name) or names[held]] = place
    return found


def _run(tmp_path, target, source, buffers, textures):
    """The contents of ``buffers`` after one invocation, or a skip where the kernel cannot run here.

    ``buffers`` has floats or packed bytes and ``textures`` a number of textures, by the name of their variable.
    """
    code = _translate(tmp_path, source, target)
    language = LANGUAGES[target]
    if not shutil.which("spirv-as") or not (
        target == "vulkan" or lowering.can_lower(language)
    ):
        pytest.skip(f"the {target} compiler or spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    assembly = code if target == "vulkan" else execution.as_spirv(language, code)
    assert assembly, code
    (tmp_path / "out.spvasm").write_text(assembly)
    subprocess.run(
        ["spirv-as", "out.spvasm", "-o", "out.spv"], cwd=tmp_path, check=True
    )
    variables = _variables(assembly)
    arguments, manifest, first = [], [], 0
    for name, values in buffers.items():
        spelled = (name, f"{name}Buffer", f"{name}Uniform")
        group, binding, kind = next(variables[v] for v in spelled if v in variables)
        path = tmp_path / f"{name}.bin"
        path.write_bytes(
            values
            if isinstance(values, bytes)
            else struct.pack(f"<{len(values)}f", *values)
        )
        arguments.append(f"{group}.{binding}:{kind}:{path}")
    for name, count in textures.items():
        group, binding, kind = variables[name]
        texels = [t for k in range(count) for t in _texels(first + k)]
        first += count
        data = b"".join(struct.pack("<4f", *texel) for texel in texels)
        (tmp_path / f"{name}.tex").write_bytes(data)
        # VkDescriptorType, count, VK_FORMAT_R32G32B32A32_SFLOAT, 2D, 2D, width, height, depth,
        # layers, levels, samples, compares
        manifest.append(
            f"{group} {binding} {kind} {count} 109 1 1 {SIDE} {SIDE} 1 1 1 1 0 {name}.tex"
        )
    (tmp_path / "manifest").write_text("\n".join(manifest) + "\n")
    entry = re.search(r'OpEntryPoint GLCompute %\S+ "([^"]+)"', assembly).group(1)
    ran = subprocess.run(
        [
            *(env["CROSSTL_CONFORMANCE_VKRUN"], "out.spv", entry, "1", "1", "1"),
            *arguments,
            *(["res:manifest"] if textures else []),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        env=vulkan_environment(env),
    )
    assert ran.returncode == 0 and ran.stdout.startswith("ok"), ran.stdout + ran.stderr
    results = []
    for name in buffers:
        data = (tmp_path / f"{name}.bin").read_bytes()
        results.append(
            data
            if isinstance(buffers[name], bytes)
            else list(struct.unpack(f"<{len(data) // 4}f", data))
        )
    return results


def _add(*vectors):
    return [sum(lanes) for lanes in zip(*vectors)]


def _multiply(left, right):
    return [a * b for a, b in zip(left, right)]


@pytest.mark.parametrize("target", sorted(LANGUAGES))
def test_nested_resources_are_read_through_every_name(tmp_path, target):
    tints = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]]
    light = [0.5, 0.25, 2.0, 1.0]
    offsets = [[1000.0 * k + lane for lane in range(4)] for k in range(3)]
    buffers = {
        "scene": [*sum(tints, []), *light],
        "scene_offsets": sum(offsets, []),
        "out_": [0.0] * 24,
    }
    results = _run(tmp_path, target, SCENE, buffers, {"scene_surfaces_base": 3})
    first, second, third = (_texels(k) for k in range(3))
    assert results[2] == [
        *_add(_multiply(third[2], tints[2]), offsets[2]),
        *_add(_multiply(first[1], light), second[1]),
        *_add(tints[1], second[0]),
        *third[3],
        *_add(tints[0], [1.0] * 4, first[0]),
        *tints[0],
    ]


@pytest.mark.parametrize("target", sorted(LANGUAGES))
def test_elements_of_an_argument_buffer_array_keep_their_resources(tmp_path, target):
    tints = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
    ages = [[20.0] * 4, [30.0] * 4]
    slots = sum((tint + age for tint, age in zip(tints, ages)), [])
    buffers = {"slots": slots, "out_": [0.0] * 20}
    after, results = _run(tmp_path, target, SLOTS, buffers, {"slots_pair": 4})
    # The two textures of element ``k`` are ``2 * k`` and ``2 * k + 1`` of the flat array.
    assert results == [
        *_add(_texels(3)[0], [40.0] * 4),
        *_add(_texels(3)[1], tints[1]),
        *_multiply(_texels(0)[2], [21.0] * 4),
        *_multiply(_texels(2)[2], [41.0] * 4),
        *_add([41.0] * 4, _texels(3)[3]),
    ]
    assert after == [*tints[0], *[21.0] * 4, *tints[1], *[0.0] * 4]


def _spot(position, radius, colour, power):
    """The floats of a ``Spot`` where MSL has them: ``position`` takes four words and the size is a multiple of it."""
    return [*position, 0.0, radius, *colour, power, 0.0, 0.0, 0.0]


@pytest.mark.parametrize("target", sorted(LANGUAGES))
def test_structs_behind_a_pointer_member_keep_their_metal_layout(tmp_path, target):
    spots = [
        _spot([1.0, 2.0, 3.0], 4.0, [5.0, 6.0, 7.0], 8.0),
        _spot([11.0, 12.0, 13.0], 14.0, [15.0, 16.0, 17.0], 18.0),
    ]
    buffers = {
        "args": [0.0, 0.0, 0.0, 77.0],
        "args_lists_spots": sum(spots, []),
        "args_target": [0.5] * 24,
        "out_": [0.0] * 4,
    }
    source = SINGLE_POINTERS.replace("array<device float*, LISTS * 2> values;", "")
    source = source.replace("device const float* more[2];", "")
    results = _run(tmp_path, target, source, buffers, {})
    total = 4.0 * 7.0 + 8.0 + 14.0 * 17.0 + 18.0
    assert results[3] == [total, 12.0, 5.0, 77.0]
    written = [0.5] * 24
    written[0:3] = [11.0, 12.0, 13.0]
    written[12 + 8] = 9.0
    assert results[2] == written


@pytest.mark.parametrize("target", sorted(LANGUAGES))
def test_an_array_of_pointers_becomes_an_array_of_buffers(tmp_path, target):
    code = _translate(tmp_path, POINTER_ARRAYS, target)
    if target == "directx":
        assert "RWStructuredBuffer<float> args_lists_values[4]" in code
        assert "StructuredBuffer<float> args_lists_more[2]" in code
        assert "args_lists_values[NonUniformResourceIndex((i % 4))][1] =" in code
    if target == "vulkan" or lowering.can_lower(LANGUAGES[target]):
        assert target == "vulkan" or execution.as_spirv(LANGUAGES[target], code)


@pytest.mark.parametrize("target", sorted(LANGUAGES))
def test_a_helper_takes_the_resources_of_each_argument_buffer(tmp_path, target):
    code = _translate(tmp_path, TWO_BUFFERS, target)
    if target != "vulkan":
        shade, copied = (
            re.search(rf"\b{name}\([^;{{]*\) \{{(.*?)\}}", code, re.DOTALL).group(1)
            for name in ("shade", "shade_back")
        )
        assert "front_base" in shade and "back_base" not in shade
        assert "back_base" in copied and "front_base" not in copied
    if target == "vulkan" or lowering.can_lower(LANGUAGES[target]):
        assert target == "vulkan" or execution.as_spirv(LANGUAGES[target], code)


@pytest.mark.parametrize("target", sorted(LANGUAGES))
@pytest.mark.parametrize("statement, reason", REFUSED.values(), ids=list(REFUSED))
def test_uses_without_separate_resources_are_refused(
    tmp_path, target, statement, reason
):
    with pytest.raises(ArgumentBufferUnsupportedError, match=reason) as raised:
        _translate(tmp_path, REFUSED_KERNEL.format(statement), target)
    assert raised.value.missing_capabilities == (f"{target}.argument-buffer",)


def test_metal_output_keeps_the_members_of_an_argument_buffer(tmp_path):
    code = _translate(tmp_path, POINTER_ARRAYS, "metal")
    assert "constant Spot* spots;" in code and "buffer_layout" not in code


PARTS = HEADER + """
struct Part { texture2d<float> image; float4 tint; };
struct Mesh { constant Part* parts; };
struct Scene { constant Mesh* meshes; };
kernel void draw(constant Scene* scenes [[buffer(0)]], device float4* out [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
  constant Mesh* mesh = &scenes[i].meshes[0];
  constant Part& part = mesh->parts[i + 1u];
  out[i] = part.image.read(uint2(1, 0)) + part.tint;
}
"""


@pytest.mark.parametrize("mesh, first", [(1, 2), (2, 1)])
def test_vulkan_follows_record_offsets_for_data_and_descriptors(tmp_path, mesh, first):
    # Mesh 0 would select a third part. Reversing the two levels also changes the result.
    tints = [[10.0 * k + lane for lane in range(4)] for k in range(4)]
    buffers = {
        "scenes_meshes_offsets": struct.pack("<I", mesh),
        "scenes_meshes_parts_offsets": struct.pack("<3I", 0, 2, 1),
        "scenes_meshes_parts": sum(tints, []),
        "out_": [-1.0] * 8,
    }
    results = _run(tmp_path, "vulkan", PARTS, buffers, {"scenes_meshes_parts_image": 4})
    assert results[:3] == list(buffers.values())[:3]
    index = first + 1
    assert results[-1] == [*_add(_texels(index)[1], tints[index]), *([-1.0] * 4)]
