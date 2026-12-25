"""Buffer references in SPIR-V and Slang output read and write the bytes the GLSL program does."""

import re
import shutil
import struct
import subprocess

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic
from crosstl.translator.semantics.device_addresses import DeviceAddressError
from tests.conformance.runtimes import provision
from tools.coverage import execution, lowering

HEADER = """#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(local_size_x = 1) in;
struct Item { vec3 p; uint k; mat2x3 m; };
layout(buffer_reference) buffer Node;
layout(buffer_reference, std430, buffer_reference_align = 8) buffer Node {
    vec2 v; Node next; Item items[2]; layout(row_major) mat2x3 rows; uint count; int least; bool flag; uint tail[];
};
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer Packed { vec3 p; float w; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer Words { uint w[]; };
layout(binding = 0, std430) readonly buffer Addresses { Node node; Packed packed; Words words; } at;
layout(binding = 3, std430) buffer Output { float o[]; };
"""
BODIES = {
    "structures": (
        """
        Item item = at.node.items[1];
        o[0] = item.p.y + item.m[1].z + float(item.k);
        item.p = item.p.zxy; item.m[0].y = 5.0; item.k += 7u;
        at.node.items[0] = item;
        mat2x3 rows = at.node.rows;
        o[1] = rows[1].x; o[2] = rows[0].y;
        at.node.rows = mat2x3(1.0, 2.0, 3.0, 4.0, 5.0, 6.0);
        at.node.items[1].m[1] = rows[0];
    """
    ),
    "steps": (
        """
        Packed p = at.packed + 1;
        o[0] = p.p.y + p.w;
        o[1] = at.packed[2].p.z;
        int back = -1;
        o[2] = (p + back).w;
        Packed w = Packed(uvec2(at.packed));
        o[3] = w[1].w;
        uvec2 pair = uvec2(at.words);
        o[4] = pair == uvec2(uint64_t(at.words)) ? 1.0 : 2.0;
        for (uint i = 0u; i < 3u; at.words.w[i + 8u] = i * 3u, i++) { }
    """
    ),
    "updates": (
        """
        Node n = at.node;
        n.v.y *= 3.0;
        n.v.xy = n.v.yx + 1.0;
        n.items[0].k++;
        n.items[1].p.xz = vec2(8.0, 9.0);
        n.tail[n.count + 1u] += 4u;
        o[0] = float(atomicAdd(n.count, 2u));
        o[1] = float(atomicMin(n.least, -5));
        o[2] = float(atomicCompSwap(n.tail[0], 60u, 9u));
        n.flag = !n.flag;
        o[3] = n.flag ? 1.0 : 0.0;
    """
    ),
}


def _runtime():
    for name in ("vulkan-lavapipe", "vulkan-moltenvk"):
        provisioned = provision(name)
        if provisioned.available and provisioned.mode == "host":
            env = dict(provisioned.env)
            if env.get("CROSSTL_CONFORMANCE_VKRUN"):
                return env
    return None


def _assembly(tmp_path, source, extension):
    """The SPIR-V assembly glslang or slangc writes for a GLSL (``comp``) or Slang (``slang``) program."""
    path, binary = tmp_path / f"source.{extension}", tmp_path / "source.spv"
    path.write_text(source)
    command = {
        "comp": ["glslangValidator", "--target-env", "vulkan1.2"],
        "slang": ["slangc", "-target", "spirv"],
        "hlsl": ["dxc", "-spirv", "-T", "cs_6_6", "-fspv-target-env=vulkan1.2"],
    }[extension]
    subprocess.run(
        [*command, str(path), "-Fo" if extension == "hlsl" else "-o", str(binary)],
        check=True,
        capture_output=True,
    )
    return subprocess.run(
        ["spirv-dis", str(binary)], check=True, capture_output=True, text=True
    ).stdout


def _module(tmp_path, source, target, extension):
    """The SPIR-V of ``source``: through ``target``, or from its own compiler for ``"reference"``."""
    path, binary = tmp_path / f"{target}.{extension}", tmp_path / f"{target}.spv"
    path.write_text(source)
    if target == "reference":
        assembly = source
        if extension != "spvasm":
            assembly = _assembly(tmp_path, source, extension)
    else:
        assembly = crosstl.translate(str(path), backend=target, format_output=False)
        if target == "opengl":
            assembly = _assembly(tmp_path, assembly, "comp")
        elif target == "slang":
            assembly = execution.as_spirv(target, assembly)
        assert assembly
    text = tmp_path / f"{target}.spvasm"
    text.write_text(assembly)
    subprocess.run(["spirv-as", str(text), "-o", str(binary)], check=True)
    entry = re.search(r'OpEntryPoint GLCompute %\S+ "([^"]+)"', assembly)
    return binary, entry.group(1)


def _run(tmp_path, env, source, target, extension="comp"):
    """The words of the three buffers after one invocation."""
    binary, entry = _module(tmp_path, source, target, extension)
    floats = [float(value) for value in range(1, 13)]
    memory = struct.pack("<2f2I", 1.5, 2.5, 0, 0)
    for base in (0.0, 100.0):
        item = [base + value for value in range(1, 11)]
        memory += struct.pack("<3fI4f3fI", *item[:3], 40, *item[3:7], *item[7:10], 0)
    memory += struct.pack("<6f", *floats[:6]) + struct.pack(
        "<2Ii8I", 1, 3, 1, *range(60, 68)
    )
    contents = [memory, struct.pack("<12f", *floats), struct.pack("<8I", *([0] * 8))]
    files = [tmp_path / f"{target}{index}.bin" for index in range(3)]
    for path, data in zip(files, contents):
        path.write_bytes(data)
    # The runner writes the addresses in the order of its arguments, the address buffer's own last.
    ran = subprocess.run(
        [
            env["CROSSTL_CONFORMANCE_VKRUN"],
            str(binary),
            entry,
            *("1", "1", "1"),
            *(f"{index}:inout:{path}" for index, path in enumerate(files, 1)),
            "0:addresses:-",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert ran.returncode == 0 and ran.stdout.startswith("ok"), ran.stdout + ran.stderr
    return [
        list(struct.unpack(f"<{p.stat().st_size // 4}I", p.read_bytes())) for p in files
    ]


@pytest.mark.parametrize("target", ["vulkan", "slang"])
@pytest.mark.parametrize("name", BODIES)
def test_the_translation_reads_and_writes_what_glsl_does(tmp_path, name, target):
    tools = shutil.which("spirv-as") and shutil.which("glslangValidator")
    if not tools or not (target == "vulkan" or lowering.can_lower(target)):
        pytest.skip(
            f"glslangValidator, spirv-as or the {target} compiler is not installed"
        )
    env = _runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    source = f"{HEADER}void main() {{ {BODIES[name]} }}\n"
    expected = _run(tmp_path, env, source, "reference")
    assert _run(tmp_path, env, source, target) == expected
    assert any(expected[2])


SLANG_POINTERS = """
struct Item { float3 p; uint k; float2x3 m; };
struct Node { float2 v; Node* next; Item items[2]; float rows[6]; uint count; int least; };
struct Addresses { Node* node; float* packed; uint* words; };
[[vk::binding(0)]] StructuredBuffer<Addresses> addresses;
[[vk::binding(3)]] RWStructuredBuffer<float> o;
float sum(float* values, int count) {
    float total = 0;
    for (int i = 0; i < count; i++) total += values[i] * (i + 1);
    return total;
}
[shader("compute")] [numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    Addresses at = addresses[0];
    Node* node = at.node;
    Item item = node.items[1];
    item.k += 2;
    node.items[0] = item;
    float* place = &node.rows[id.x + 3];
    *place = 9.0;
    o[0] = sum(at.packed + 2, 4) + item.p.z;
    o[1] = sum(place - 1, 3);
    node.next = node;
    node.next.v.y += 4.0;
    InterlockedAdd(at.words[id.x + 5], 6u);
    o[2] = node.next == node ? 1.0 : 2.0;
    uint* word = o[0] > 3.0 ? at.words + 1 : &at.words[2];
    *word = node.count;
    node.next = nullptr;
}
"""
HLSL_ADDRESSES = """
struct Item { float3 p; uint k; float4x4 m; };
[[vk::binding(0)]] StructuredBuffer<uint64_t> at;
[[vk::binding(3)]] RWStructuredBuffer<float> o;
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    Item item = vk::RawBufferLoad<Item>(at[0] + 16, 4);
    o[0] = mul(item.m, float4(item.p, 1.0)).y;
    o[1] = vk::RawBufferLoad<float4>(at[1] + 16 * id.x + 4).w;
    vk::RawBufferStore<uint64_t>(at[2] + 8, at[0] == at[1] ? 1 : 0x300000002);
}
"""


def _need(*tools):
    missing = [tool for tool in tools if not shutil.which(tool)]
    if missing:
        pytest.skip(f"not installed: {', '.join(missing)}")
    env = _runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    return env


@pytest.mark.parametrize("target", ["vulkan", "slang", "opengl"])
@pytest.mark.parametrize("name", [*BODIES, "pointers", "raw"])
def test_spirv_device_pointers_reach_the_same_memory(tmp_path, name, target):
    tools = {"spirv-as", "spirv-dis", "glslangValidator"}
    source, extension = {
        "pointers": (SLANG_POINTERS, "slang"),
        "raw": (HLSL_ADDRESSES, "hlsl"),
    }.get(name) or (f"{HEADER}void main() {{ {BODIES[name]} }}\n", "comp")
    if "slang" in (target, extension):
        tools.add("slangc")
    if extension == "hlsl":
        tools.add("dxc")
    env = _need(*sorted(tools))
    assembly = _assembly(tmp_path, source, extension)
    expected = _run(tmp_path, env, assembly, "reference", "spvasm")
    assert _run(tmp_path, env, assembly, target, "spvasm") == expected
    assert any(expected[2])


def test_accesses_state_the_alignment_the_block_guarantees(tmp_path):
    source = (
        HEADER
        + "void main() { o[0] = at.node.v.y + at.packed.p.x + at.node.items[0].p.x; }"
    )
    path = tmp_path / "kernel.comp"
    path.write_text(source)
    code = crosstl.translate(str(path), backend="vulkan", format_output=False)
    assert re.findall(r"Aligned (\d+)", code) == ["4", "4", "8"]
    assert "OpMemoryModel PhysicalStorageBuffer64 GLSL450" in code
    assert "OpCapability PhysicalStorageBufferAddresses" in code


@pytest.mark.parametrize(
    "body, message",
    [
        ("at.packed.w = 1.0;", "a write to the readonly block 'Packed'"),
        ("o[0] = (at.node.v.x = 2.0);", "the value of an assignment"),
        ("set(at.node.v.x);", "passed to an 'out' or 'inout' parameter"),
    ],
)
def test_accesses_without_a_form_are_refused(tmp_path, body, message):
    path = tmp_path / "kernel.comp"
    path.write_text(
        f"{HEADER}void set(out float x) {{ x = 1.0; }}\nvoid main() {{ {body} }}\n"
    )
    with pytest.raises(DeviceAddressError, match=re.escape(message)):
        crosstl.translate(str(path), backend="vulkan", format_output=False)


def test_a_coherent_block_is_read_as_volatile_memory(tmp_path):
    source = HEADER.replace("4) buffer Words", "4) coherent buffer Words")
    path = tmp_path / "kernel.comp"
    path.write_text(source + "void main() { o[0] = float(at.words.w[0]); }")
    code = crosstl.translate(str(path), backend="vulkan", format_output=False)
    assert "Volatile|Aligned 4" in code
    with pytest.raises(DeviceAddressError, match="coherent or volatile"):
        crosstl.translate(str(path), backend="slang", format_output=False)


@pytest.mark.parametrize("target", ["directx", "slang"])
def test_transform_matrices_become_the_dxr_functions(tmp_path, target):
    path = tmp_path / "hit.rchit"
    path.write_text(
        "#version 460\n#extension GL_EXT_ray_tracing : require\n"
        "layout(location = 0) rayPayloadInEXT vec3 p;\n"
        "void main() { p = gl_ObjectToWorldEXT * vec4(p, 1.0) + gl_WorldToObject3x4EXT[0].xyz; }\n"
    )
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "mul(float3x4(ObjectToWorld3x4()), float4(p.value, 1.0))" in code
    assert "WorldToObject4x3()" in code


def test_a_slang_hit_shader_traces_with_another_payload(tmp_path):
    path = tmp_path / "hit.rchit"
    path.write_text(
        "#version 460\n#extension GL_EXT_ray_tracing : require\n"
        "layout(binding = 0) uniform accelerationStructureEXT scene;\n"
        "layout(location = 0) rayPayloadInEXT vec3 colour;\n"
        "layout(location = 1) rayPayloadEXT bool shadowed;\n"
        "void main() {\n"
        "  traceRayEXT(scene, 0u, 255u, 0u, 0u, 1u, vec3(0.0), 0.0, vec3(1.0), 9.0, 1);\n"
        "  if (shadowed) colour = vec3(0.0);\n}\n"
    )
    code = crosstl.translate(str(path), backend="slang", format_output=False)
    assert re.search(r"TraceRay\(.*, shadowed\);", code)


@pytest.mark.parametrize(
    ("target", "version"), [("gles", "#version 320 es"), ("opengl", "#version 450")]
)
def test_an_array_of_blocks_indexed_by_a_variable_needs_its_glsl_version(
    tmp_path, target, version
):
    path = tmp_path / "kernel.vert"
    path.write_text(
        "#version 450\nlayout(binding = 0) uniform U { vec4 v; } u[2];\n"
        "layout(location = 0) flat in int i;\nvoid main() { gl_Position = u[i].v; }\n"
    )
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert code.lstrip().startswith(version)
    constant = path.read_text().replace("u[i]", "u[1]")
    path.write_text(constant)
    code = crosstl.translate(str(path), backend="webgl", format_output=False)
    assert code.lstrip().startswith("#version 300 es")
    path.write_text(constant.replace("u[1]", "u[i]"))
    with pytest.raises(TranslationDiagnostic, match="a block array indexed"):
        crosstl.translate(str(path), backend="webgl", format_output=False)
