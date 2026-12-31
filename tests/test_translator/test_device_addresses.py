"""Buffer references in SPIR-V, Slang and Vulkan HLSL output read and write the bytes the GLSL program does."""

import re
import shutil
import struct
import subprocess

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic
from crosstl.translator.semantics.device_addresses import DeviceAddressError
from tests.conformance.runtimes import provision
from tests.kernel_value_helpers import vulkan_environment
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
float bump(inout vec2 v, out uint k) { v = v.yx + 1.0; k = 9u; return v.x; }
"""
BODIES = {
    "values": (
        """
        Node n = at.node;
        o[0] = (n.v.x = 2.0) + float(n.count++) + float(--n.least);
        o[1] = bump(n.v, n.items[1].k);
        o[2] = bump(n.items[0].p.zx, n.tail[2]);
    """
    ),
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
        elif target == "hlsl-vulkan":
            (tmp_path / "translated.hlsl").write_text(assembly)
            diagnostics = []
            assembly = execution.as_spirv("hlsl", assembly, diagnostics=diagnostics)
            assert assembly, diagnostics
            assert "OpCapability PhysicalStorageBufferAddresses" in assembly
            assert " Aligned " in assembly
        assert assembly
    text = tmp_path / f"{target}.spvasm"
    text.write_text(assembly)
    subprocess.run(["spirv-as", str(text), "-o", str(binary)], check=True)
    if target == "hlsl-vulkan":
        subprocess.run(["spirv-val", str(binary)], check=True)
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
    # The third address points into the output buffer. The for-loop in
    # "steps" also writes its words 8, 9 and 10. Read those back too.
    contents = [memory, struct.pack("<12f", *floats), bytes(12 * 4)]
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
        env=vulkan_environment(env),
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
    if name == "steps":
        assert expected[2][8:] == [0, 3, 6, 0]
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
        ("o[0] = (at.node.v.yx = vec2(2.0)).x;", "the value of an assignment"),
    ],
)
def test_accesses_without_a_form_are_refused(tmp_path, body, message):
    path = tmp_path / "kernel.comp"
    path.write_text(
        f"{HEADER}void set(out float x) {{ x = 1.0; }}\nvoid set(out uint x) {{ x = 1u; }}\nvoid main() {{ {body} }}\n"
    )
    with pytest.raises(DeviceAddressError, match=re.escape(message)):
        crosstl.translate(str(path), backend="vulkan", format_output=False)


def test_an_overloaded_function_writes_through_an_address(tmp_path):
    path = tmp_path / "kernel.comp"
    path.write_text(
        f"{HEADER}void set(out float x) {{ x = 1.0; }}\nvoid set(out uint x) {{ x = 1u; }}\n"
        "void main() { set(at.node.v.x); }\n"
    )
    code = crosstl.translate(str(path), backend="vulkan", format_output=False)
    assert re.search(r"OpStore %\w+ %\w+ Aligned 8", code)
    assert "OpFunctionCall" in code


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
    ("target", "version"),
    [
        ("gles", "#version 310 es"),
        ("webgl", "#version 300 es"),
        ("opengl", "#version 450"),
    ],
)
def test_an_array_of_blocks_indexed_by_a_variable_has_the_form_of_its_glsl_version(
    tmp_path, target, version
):
    path = tmp_path / "kernel.vert"
    path.write_text(
        "#version 450\nlayout(binding = 0) uniform U { vec4 v; } u[2];\n"
        "layout(location = 0) flat in int i;\nvoid main() { gl_Position = u[i].v; }\n"
    )
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert code.lstrip().startswith(version)
    # GLSL ES 3.10 is the first with the binding that the source writes; WebGL has none.
    assert ("binding = 0" in code) == (target != "webgl")
    # GLSL ES takes constants only before 3.20, so a function compares the index.
    assert ("u[i].v" in code) == (target == "opengl")
    assert ("return u[1].v;" in code) == (target != "opengl")


# The declarations and the statements of programs whose pointers ``n``, ``f`` and ``w`` point into the three buffers.
SLANG_PROGRAMS = {
    "methods": (
        """
        struct V { float a; float b; float s() { return a + 2 * b; } [mutating] void set(float x) { a = x; b = -x; } };
        """,
        """
        V* v = (V*)f; o[0] = v.s(); o[1] = v[1].s(); V c = *(v + 1); c.set(4); v[2] = c; o[2] = v[2].b;
        """,
    ),
    "copied_arguments": (
        """
        void bump(inout float x) { x += 3; } void adv(inout float* p, int k) { p = p + k; }
        void mk(out Node* q, Node* s) { q = s; }
        """,
        """
        bump(f[1]); bump(n->v.y); float* g = f; adv(g, 2); o[0] = *g; Node* q; mk(q, n); o[1] = q->v.y; bump(*g);
        """,
    ),
    "atomics": (
        """
        """,
        """
        uint old; InterlockedAdd(w[1], 3, old); o[0] = old; InterlockedMax(n->count, 9);
        InterlockedExchange(*w, 77u, old); o[1] = old; InterlockedCompareExchange(w[2], 0, 5, old);
        InterlockedMin(n->least, -9);
        """,
    ),
    "narrow_numbers": (
        """
        """,
        """
        uint8_t* b = (uint8_t*)f; b[3] = uint8_t(200); b[5] = uint8_t(7); uint16_t* s = (uint16_t*)(f + 2);
        s[1] = uint16_t(65000); half* h = (half*)(f + 3); h[1] = half(1.5); o[0] = h[1]; o[1] = b[3]; o[2] = s[1];
        int8_t* i = (int8_t*)f; o[3] = i[3];
        """,
    ),
    "narrow_vectors": (
        """
        struct S { uint8_t4 c; int8_t3 d; int16_t2 e; half3 h; uint8_t u; uint16_t v; };
        """,
        """
        S* s = (S*)f; s.c = uint8_t4(1, 2, 250, 4); s.d = int8_t3(-1, 3, -128); s.e = int16_t2(-300, 5);
        s.h = half3(1, 2.5, -3); s.u = uint8_t(300 & 255); s.v = uint16_t(65535); S c = *s; o[0] = c.c.z;
        o[1] = c.d.z + c.d.x; o[2] = s.e.x; o[3] = c.h.y + s.h.z; s.c.xy = s.c.zw; s.h.xy = s.h.yz; S* t = s;
        t.d.y -= int8_t(5); o[4] = t.d.y; s.e = int16_t2(int2(s.e) * 3);
        """,
    ),
    "steps": (
        """
        """,
        """
        float* p = f; o[0] = *p++; o[1] = *p; ++p; o[2] = *p; p--; o[3] = p[0]; o[4] = *(p + 3); o[5] = p[-1];
        float* e = f + 6; float t = 0; for (float* i = f; i != e; i++) t += *i; o[6] = t; float* r = f; int g = 0;
        while (r < e) { r = r + 2; g++; } o[7] = g; o[0] += *++p; o[1] += *--p;
        """,
    ),
    "matrices": (
        """
        struct S { float2x3 m; float4x4 q; bool b; float2 a[3]; };
        """,
        """
        S* s = (S*)f; float2x3 m = s.m; o[0] = m[1][2]; o[1] = s.m[1].x; float2x3* mp = (float2x3*)(f + 1);
        o[2] = mul(*mp, float3(1, 2, 3)).y; o[3] = (*mp)[0][1]; mp[0][1] = float3(7, 8, 9);
        float3x3* mm = (float3x3*)f; o[4] = (*mm)[2][0];
        """,
    ),
    "matrix_writes": (
        """
        """,
        """
        float3x3* m = (float3x3*)f; m[0][1][2] = 9; (*m)[0] = float3(3, 4, 5); m->_m21 = 8; float3x3 t = *m;
        t[2] = float3(1, 2, 3); *m = transpose(t); o[0] = m[0][1][1]; float2x4* r = (float2x4*)f; o[1] = (*r)[1][2];
        float4 col = mul(*r, float4(1, 0, 0, 1)).xyxy; o[2] = col.w;
        """,
    ),
    "member_addresses": (
        """
        """,
        """
        float2* v = &n->v; v->x = 9; (*v).y = 8; float* y = &v->y; *y += 1; Item* it = &n->items[1]; it->k = 11;
        it->p.xz = float2(1, 2); float3* q = &it->p; o[0] = q->z; o[1] = (*q).x; o[2] = length(*q);
        float* row = &n->rows[2]; o[3] = row[1]; uint* k = &n->items[id.x + 1].k; *k += 1;
        """,
    ),
    "assignments": (
        """
        """,
        """
        f[0] += 2; f[1] *= f[0]; f[2] -= 1; w[0] |= 0xf0; w[1] <<= 3; w[2]++; ++w[3]; w[4]--; o[0] = f[0];
        o[1] = w[0]++; o[2] = ++w[1]; n->v += 1; n->v.yx = n->v; n->items[0] = n->items[1]; float t = f[3] = 5;
        o[3] = t;
        """,
    ),
    "structures": (
        """
        struct Two { float* a; uint* b; float g() { return a[1] + b[0]; } }; struct Deep { Two t; int k; };
        """,
        """
        Two t = { f, w }; t.a[1] = 5; t.b[0] = 4; o[0] = t.g(); Two u[2]; u[0] = t; u[1].a = f + 3; u[1].b = nullptr;
        o[1] = u[1].a[0]; Deep d; d.t = u[id.x]; d.k = 3; o[2] = d.t.a[d.k]; o[3] = d.t.g();
        """,
    ),
    "arrays": (
        """
        struct T { float* p[3]; int i[2]; }; static uint* priv;
        """,
        """
        T t; t.p[0] = f; t.p[1] = f + 4; t.p[2] = t.p[id.x]; t.i[0] = 1; o[0] = t.p[t.i[0]][2]; o[1] = *t.p[2];
        priv = w; priv[2] = 5; float* q[2] = { f + 1, f + 2 }; o[3] = q[id.x + 1][0];
        """,
    ),
    "generics": (
        """
        T at0<T>(T* p, int i) { return p[i]; }
        struct Span<T> { T* data; int count; T get(int i) { return data[i]; } }; void put<T>(T* p, T v) { *p = v; }
        """,
        """
        o[0] = at0(f, 3); o[1] = at0<uint>(w, 1); Span<float> s; s.data = f + 1; s.count = 3; float t = 0;
        for (int i = 0; i < s.count; i++) t += s.get(i); o[2] = t; put(w + 4, 9u); put(f, 1.5);
        """,
    ),
    "aliases": (
        """
        typealias FP = Ptr<float>; typedef Node* NP;
        """,
        """
        FP p = f + 1; NP q = n; o[0] = *p + q->v.x; let r = p + 1; var z = &r[1]; o[1] = *r; o[2] = *z;
        Ptr<uint, Access.Read> ro = Ptr<uint, Access.Read>(w); o[3] = ro[1];
        """,
    ),
    "pointers_to_pointers": (
        """
        struct Q { Node* k[2]; Node* last; };
        """,
        """
        Q* q = (Q*)(f + 0); Node** a = &q[0].last; *a = n; q->k[1] = n; Node** b = &q->k[1]; o[0] = (*b)->v.x;
        o[1] = (*a)->v.y; o[2] = a == b + 1 ? 1 : 2; uint2 z = uint2(0); q->last = nullptr; q->k[1] = nullptr;
        """,
    ),
    "members_of_moved_pointers": (
        """
        struct Q { Node* k[2]; Node* last; };
        """,
        """
        Q* q = (Q*)f; q[1].last = n; q->k[1] = n; uint i = id.x + 1; o[0] = q[i].last->v.x;
        o[1] = q[i - 1].k[i]->v.y + n[i - 1].items[1].p.x; (q + i)->last->v.y = 5; o[2] = n->v.y;
        q[1].last = nullptr; q->k[1] = nullptr;
        """,
    ),
    "operators": (
        """
        struct V { float2 v; }; V operator+(V a, V b) { V r; r.v = a.v + b.v; return r; }
        bool operator==(V a, V b) { return all(a.v == b.v); }
        """,
        """
        V* a = (V*)f; V c = a[0] + *(a + 1); o[0] = c.v.x; o[1] = c == a[0] ? 1 : 2; a[2] = a[0] + a[1];
        bool same = (a + 1) == &a[1]; o[2] = same ? 1 : 0;
        """,
    ),
    "enumerations": (
        """
        enum K : uint { A, B, C }; struct E { K k; uint n; };
        """,
        """
        E* e = (E*)w; e[1].k = K.C; o[4] = e[1].k == K.C ? 1 : 0; K* kp = &e[2].k; *kp = K.B; o[5] = uint(e[2].k);
        switch (e[1].k) { case K.C: o[6] = 3; break; default: break; }
        """,
    ),
    "expressions": (
        """
        """,
        """
        const uint k = 3; o[0] = f[k] + f[int(k) - 2]; f[id.x * 4 + 1] = 2; float2 pr = float2(f[0], f[1]);
        o[1] = dot(pr, n->v); o[2] = max(f[0], f[3]); o[3] = asfloat(asuint(f[2])); float3 v3 = *(float3*)(f + 2);
        o[4] = v3.z; *(float3*)f = v3.zyx;
        """,
    ),
    "casts": (
        """
        """,
        """
        uint2 parts = uint2(uint(uint64_t(f)), uint(uint64_t(f) >> 32));
        float* back = (float*)(uint64_t(parts.x) | (uint64_t(parts.y) << 32)); o[0] = back[2]; uint* bits = (uint*)f;
        o[1] = asfloat(bits[3]); o[2] = (uint64_t(f + 1) - uint64_t(f)) == 4 ? 1 : 0;
        if (uint64_t(n) != 0 && f < f + 1) o[3] = 1; float* bp = bit_cast<float*>(uint64_t(f) + 8); o[4] = *bp;
        """,
    ),
}


def _slang_program(name):
    declarations, statements = SLANG_PROGRAMS[name]
    head = SLANG_POINTERS.partition('[shader("compute")]')[0]
    return f"""{head}{declarations}
[shader("compute")] [numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {{
    Addresses at = addresses[0];
    Node* n = at.node;
    float* f = at.packed;
    uint* w = at.words;
    {statements}
}}
"""


@pytest.mark.parametrize("target", ["vulkan", "slang", "opengl"])
@pytest.mark.parametrize("name", ["pointers", *SLANG_PROGRAMS])
def test_slang_pointers_reach_the_memory_slangc_reaches(tmp_path, name, target):
    env = _need("spirv-as", "spirv-dis", "glslangValidator", "slangc")
    source = SLANG_POINTERS if name == "pointers" else _slang_program(name)
    expected = _run(tmp_path, env, source, "reference", "slang")
    assert _run(tmp_path, env, source, target, "slang") == expected
    assert any(expected[2])


NARROW_BLOCK = """#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_scalar_block_layout : require
layout(local_size_x = 1) in;
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer Bytes {
    uint8_t a[4]; int16_t c; uint8_t d; float16_t h[2]; uint after;
};
layout(binding = 0, std430) readonly buffer Addresses { uvec2 node; uvec2 packed; Bytes bytes; } at;
layout(binding = 3, std430) buffer Output { float o[]; };
void main() {
    Bytes b = Bytes(uint64_t(at.packed.x) | (uint64_t(at.packed.y) << 32));
    b.a[1] = uint8_t(200); b.c = int16_t(-3); b.d = uint8_t(b.a[1] + uint8_t(7));
    b.h[1] = float16_t(1.5); b.after = 77u;
    o[0] = float(b.c) + float(b.h[1]) + float(uint(b.d));
}
"""


@pytest.mark.parametrize("target", ["vulkan", "slang", "opengl"])
def test_narrow_numbers_keep_their_bytes_behind_a_reference(tmp_path, target):
    env = _need("spirv-as", "spirv-dis", "glslangValidator", "slangc")
    expected = _run(tmp_path, env, NARROW_BLOCK, "reference")
    assert _run(tmp_path, env, NARROW_BLOCK, target) == expected
    assert any(expected[2])


def test_a_pointer_difference_and_other_targets_are_refused(tmp_path):
    path = tmp_path / "difference.slang"
    path.write_text(
        _slang_program("steps").replace("o[7] = g;", "int64_t d = p - f; o[7] = d;")
    )
    with pytest.raises(
        TranslationDiagnostic, match="difference of two device pointers"
    ):
        crosstl.translate(str(path), backend="vulkan")
    path.write_text(_slang_program("steps"))
    with pytest.raises(TranslationDiagnostic, match="64-bit address"):
        crosstl.translate(str(path), backend="directx")


HLSL_POINTERS = """struct Item { float3 p; uint k; float2x3 m; };
struct Mix { bool b; float2 v; double d; float a[3]; uint z; };
[[vk::binding(0)]] StructuredBuffer<uint64_t> at;
[[vk::binding(3)]] RWStructuredBuffer<float> o;
typedef vk::BufferPointer<Item, 16> NodePtr; typedef vk::BufferPointer<Item> B; typedef vk::BufferPointer<float> F;
struct Link; typedef vk::BufferPointer<Link, 8> LinkPtr; struct Link { LinkPtr next; float v; };
void bump(LinkPtr p, float by) { p.Get().v += by; }
float fetch(LinkPtr p) { return p.Get().v; }
template<typename T> T get(uint64_t a, uint i) { return vk::RawBufferLoad<T>(a + i * sizeof(T)); }
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
"""
HLSL_PROGRAMS = {
    "pointers": (
        """
    NodePtr n = NodePtr(at[0]); o[0] = n.Get().p.y; n.Get().k = 3; o[1] = B(at[0]).Get().m[1][2];
    uint64_t v = (uint64_t)n; NodePtr k = NodePtr(v + 48); if (v != 0) o[2] = k.Get().p.x;
    InterlockedAdd(k.Get().k, 2); n.Get().m[1] = float3(4, 5, 6);
"""
    ),
    "links": (
        """
    LinkPtr(at[2]).Get().next = LinkPtr(at[1]); LinkPtr(at[2]).Get().v = 4;
    o[0] = LinkPtr(at[2]).Get().next.Get().v; bump(LinkPtr(at[1] + 16), 2.5); F f = F(at[1] + 4);
    o[1] = f.Get(); f.Get() += 2;
    vk::BufferPointer<uint> u = vk::BufferPointer<uint>((uint64_t)f); o[2] = u.Get() & 255;
    o[2] += fetch(LinkPtr(at[1]));
"""
    ),
    "structures": (
        """
    Item i = vk::RawBufferLoad<Item>(at[0] + 16, 4); o[0] = mul(i.m, i.p).y; o[1] = i.m[1][0];
    i.k = 6; i.m[0] = float3(1,2,3); vk::RawBufferStore<Item>(at[1], i);
    o[2] = vk::RawBufferLoad<Item>(at[1]).m[0][1];
"""
    ),
    "mixed_members": (
        """
    Mix x = vk::RawBufferLoad<Mix>(at[1], 8); x.b = true; x.d = 2.5; x.a[1] = 7; x.v.y = 3;
    vk::RawBufferStore<Mix>(at[1], x, 8); o[0] = x.z; vk::RawBufferStore(at[1] + 40, 9);
    vk::RawBufferStore<uint>(at[2] + 4 * id.x + 12, 5);
"""
    ),
    "template": (
        """
    float t = 0; for (uint i = 0; i < 6;
    i++) t += vk::RawBufferLoad<float>(at[1] + i * 4) * vk::RawBufferLoad<float2>(at[1] + i * 8).y;
    o[0] = t; o[1] = get<float>(at[1], 2); o[2] = get<float3>(at[1], 1).z;
    vk::RawBufferStore<float3>(at[1] + 12, float3(t, 1, 2));
    vk::RawBufferStore<float4>(at[1] + 24, float4(1, 2, 3, 4), 8);
"""
    ),
}


@pytest.mark.parametrize("target", ["vulkan", "slang", "opengl"])
@pytest.mark.parametrize("name", HLSL_PROGRAMS)
def test_hlsl_addresses_reach_the_memory_dxc_reaches(tmp_path, name, target):
    env = _need("spirv-as", "spirv-dis", "glslangValidator", "slangc", "dxc")
    source = HLSL_POINTERS + HLSL_PROGRAMS[name] + "}\n"
    expected = _run(tmp_path, env, source, "reference", "hlsl")
    assert _run(tmp_path, env, source, target, "hlsl") == expected
    assert any(expected[2])


@pytest.mark.parametrize("name", HLSL_PROGRAMS)
def test_hlsl_output_keeps_addresses(tmp_path, name):
    path = tmp_path / "source.hlsl"
    path.write_text(HLSL_POINTERS + HLSL_PROGRAMS[name] + "}\n")
    text = crosstl.translate(str(path), backend="directx", format_output=False)
    if name == "pointers":
        assert "vk::BufferPointer<Item, 16>(n).Get().k = 3" in text
    if shutil.which("dxc"):
        output = tmp_path / "output.hlsl"
        output.write_text(text)
        command = "dxc -spirv -T cs_6_6 -E CSMain -fspv-target-env=vulkan1.2".split()
        subprocess.run([*command, str(output)], check=True, capture_output=True)


def test_an_address_needs_a_target_with_device_memory(tmp_path):
    path = tmp_path / "source.hlsl"
    path.write_text(HLSL_POINTERS + HLSL_PROGRAMS["structures"] + "}\n")
    with pytest.raises(TranslationDiagnostic, match="64-bit address"):
        crosstl.translate(str(path), backend="wgsl", format_output=False)


@pytest.mark.parametrize("name", list(BODIES))
@pytest.mark.parametrize("extension", ["comp", "spvasm"])
def test_vulkan_hlsl_reaches_the_same_addressed_words(tmp_path, name, extension):
    env = _need("glslangValidator", "dxc", "spirv-dis", "spirv-as", "spirv-val")
    glsl = f"{HEADER}void main() {{ {BODIES[name]} }}\n"
    expected = _run(tmp_path, env, glsl, "reference")
    source = glsl if extension == "comp" else _assembly(tmp_path, glsl, "comp")
    assert _run(tmp_path, env, source, "hlsl-vulkan", extension) == expected
    assert any(expected[2])


def test_vulkan_hlsl_keeps_alignment_and_64_bit_push_fields(tmp_path):
    source = """#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
layout(local_size_x=1) in;
layout(buffer_reference, scalar, buffer_reference_align=4) readonly buffer Packed {
    vec3 p;
    float w;
};
layout(buffer_reference, std430, buffer_reference_align=8) buffer Output { vec2 result; };
layout(push_constant) uniform Inputs { Packed src; Output dest; } params;
void main() {
    params.dest.result = params.src.p.xy + params.src.w;
}
"""
    path = tmp_path / "addresses.comp"
    path.write_text(source)
    code = crosstl.translate(str(path), backend="hlsl-vulkan", format_output=False)
    assert "[[vk::offset(0)]] uint64_t src;" in code
    assert "[[vk::offset(8)]] uint64_t dest;" in code
    assert "vk::RawBufferLoad<float3>(src, 4)" in code
    assert "vk::RawBufferLoad<float>((src + uint64_t(12u)), 4)" in code
    assert re.search(r"vk::RawBufferStore<float2>\(dest, .*?, 8\);", code)
    with pytest.raises(TranslationDiagnostic, match="buffer reference"):
        crosstl.translate(str(path), backend="directx", format_output=False)


def test_vulkan_hlsl_preserves_user_device_function_names(tmp_path):
    path = tmp_path / "ordinary.comp"
    path.write_text("""#version 450
layout(local_size_x=1) in;
layout(binding=0, std430) buffer Result { float value; };
float device_load_float(float x) { return x + 1.0; }
void main() { value = device_load_float(value); }
""")
    code = crosstl.translate(str(path), backend="hlsl-vulkan", format_output=False)
    assert "device_load_float(" in code and "RawBufferLoad" not in code


@pytest.mark.parametrize(
    ("source", "reason"),
    [
        (
            HEADER.replace("buffer Node {", "volatile buffer Node {")
            + "void main() { atomicAdd(at.node.count, 1u); }",
            "coherent or volatile",
        ),
        (
            HEADER.replace("buffer Words", "coherent buffer Words")
            + "void main() { o[0] = float(at.words.w[0]); }",
            "coherent or volatile",
        ),
        (NARROW_BLOCK, "8-bit"),
    ],
)
def test_vulkan_hlsl_refuses_unrepresentable_accesses(tmp_path, source, reason):
    path = tmp_path / "access.comp"
    path.write_text(source)
    with pytest.raises(DeviceAddressError, match=reason):
        crosstl.translate(str(path), backend="hlsl-vulkan", format_output=False)


def test_vulkan_hlsl_preserves_the_scope_check_on_reference_atomics(tmp_path):
    from crosstl.backend.GLSL.scoped_atomics import ScopedAtomicUnsupportedError

    source = (
        HEADER.replace(
            "#version 460",
            "#version 460\n#extension GL_KHR_memory_scope_semantics : require",
        )
        + """
void main() {
    o[0] = at.node.v.x;
    o[1] = float(atomicAdd(at.node.count, 2u, gl_ScopeDevice,
                           gl_StorageSemanticsBuffer, gl_SemanticsAcquireRelease));
}
"""
    )
    path = tmp_path / "ordered.comp"
    path.write_text(source)
    with pytest.raises(
        ScopedAtomicUnsupportedError, match="gl_SemanticsAcquireRelease"
    ):
        crosstl.translate(str(path), backend="hlsl-vulkan", format_output=False)

    env = _need("glslangValidator", "dxc", "spirv-dis", "spirv-as", "spirv-val")
    relaxed = source.replace(
        "gl_StorageSemanticsBuffer, gl_SemanticsAcquireRelease",
        "gl_StorageSemanticsNone, gl_SemanticsRelaxed",
    )
    expected = _run(tmp_path, env, relaxed, "reference")
    assert expected[0][34] == 3
    assert _run(tmp_path, env, relaxed, "hlsl-vulkan") == expected


def test_vulkan_hlsl_updates_a_reference_even_if_the_result_is_unused(tmp_path):
    source = HEADER + "void main() { atomicAdd(at.node.count, 1u); }"
    path = tmp_path / "unused.comp"
    path.write_text(source)
    with pytest.raises(TranslationDiagnostic, match="64-bit address"):
        crosstl.translate(str(path), backend="directx", format_output=False)
    code = crosstl.translate(str(path), backend="hlsl-vulkan", format_output=False)
    assert "InterlockedAdd(vk::BufferPointer<uint, 4>(address).Get()," in code
    env = _need("glslangValidator", "dxc", "spirv-dis", "spirv-as", "spirv-val")
    # Verify a load from a different field next to the discarded result.
    source = source.replace("atomicAdd(", "o[0] = at.node.v.y; atomicAdd(")
    expected = _run(tmp_path, env, source, "reference")
    assert expected[0][34] == 2
    assert _run(tmp_path, env, source, "hlsl-vulkan") == expected


@pytest.mark.parametrize("scalar", ["uint", "int", "uint64_t", "int64_t"])
def test_vulkan_hlsl_addressed_atomics_return_the_previous_word(tmp_path, scalar):
    env = _need("glslangValidator", "dxc", "spirv-dis", "spirv-as", "spirv-val")
    source = """#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_atomic_int64 : require
layout(local_size_x = 1) in;
layout(buffer_reference, std430, buffer_reference_align = 8) buffer Words { T values[]; };
layout(binding = 0, std430) readonly buffer Addresses { Words w; } at;
layout(binding = 3, std430) buffer Output { T results[]; };
void main() {
    // Keep the first and last words around the updated element unchanged.
    T ones = ~T(0);
    uint index = 1u;
    atomicExchange(at.w.values[index++], ones);
    results[0] = atomicMin(at.w.values[1], T(7));
    results[1] = atomicMax(at.w.values[1], T(9));
    results[2] = atomicAdd(at.w.values[1], T(3));
    atomicXor(at.w.values[1], T(1));
    atomicAnd(at.w.values[1], T(15));
    atomicOr(at.w.values[1], T(16));
    results[3] = atomicCompSwap(at.w.values[1], T(29), T(5));
    results[4] = atomicCompSwap(at.w.values[1], T(29), T(18));
    results[5] = index == 2u ? at.w.values[0] : T(0);
}
"""
    source = re.sub(r"\bT\b", scalar, source)
    expected = _run(tmp_path, env, source, "reference")
    signed = scalar.startswith("int")
    width = 64 if "64" in scalar else 32
    words = (
        struct.unpack("<6Q", struct.pack("<12I", *expected[2]))
        if width == 64
        else expected[2]
    )
    ones = (1 << width) - 1
    first = int.from_bytes(struct.pack("<2f", 1.5, 2.5)[: width // 8], "little")
    assert list(words[:6]) == [ones, ones if signed else 7, 9, 29, 5, first]
    assert _run(tmp_path, env, source, "hlsl-vulkan") == expected
    assembly = (tmp_path / "hlsl-vulkan.spvasm").read_text()
    sign = "S" if signed else "U"
    for op in (
        "IAdd",
        "And",
        "Or",
        "Xor",
        sign + "Min",
        sign + "Max",
        "Exchange",
        "CompareExchange",
    ):
        assert f"OpAtomic{op} " in assembly
    # Both compare-exchanges share the same helper.
    code = (tmp_path / "translated.hlsl").read_text()
    assert code.count("InterlockedCompareExchange(") == 1
    assert code.count(f"cgl_device_atomicCompSwap_{scalar}(") == 3
    assert assembly.count("OpAtomicExchange ") == 1
    binary_source = _assembly(tmp_path, source, "comp")
    assert _run(tmp_path, env, binary_source, "hlsl-vulkan", "spvasm") == expected


def test_a_source_function_cannot_capture_a_device_atomic(tmp_path):
    source = HEADER + """
uint cgl_device_atomicAdd_uint(uint64_t address, uint value) { return value ^ 7u; }
void main() {
    o[0] = float(cgl_device_atomicAdd_uint(uint64_t(at.node), 10u));
    o[1] = float(atomicAdd(at.node.count, 3u));
    o[2] = at.node.v.x;
}
"""
    env = _need("glslangValidator", "dxc", "spirv-dis", "spirv-as", "spirv-val")
    expected = _run(tmp_path, env, source, "reference")
    assert expected[0][34] == 4
    assert expected[2][:3] == list(
        struct.unpack("<3I", struct.pack("<3f", 13.0, 1.0, 1.5))
    )
    assert _run(tmp_path, env, source, "hlsl-vulkan") == expected
