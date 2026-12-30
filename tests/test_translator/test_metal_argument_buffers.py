"""Metal argument buffers reach other targets as separate resources.

An MSL argument buffer is a struct of textures, samplers, buffer pointers and data that the host encodes into a
buffer. No other target can keep a resource inside a buffer, so HLSL, GLSL and SPIR-V received a structured buffer
or constant buffer of such a struct, which DXC and glslang reject, or refused every member access.
``legalize_metal_argument_buffers`` gives each resource member its own declaration and keeps the data in the buffer.
"""

import re
import shutil
import subprocess
import textwrap

import pytest

import crosstl
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from crosstl.translator.semantics.metal_argument_buffers import (
    ArgumentBufferUnsupportedError,
    legalize_metal_argument_buffers,
)
from tests.spirv_friendly_names import translate_spirv

SLOT_ARRAY = textwrap.dedent("""
    #include <metal_stdlib>
    using namespace metal;

    struct Slot {
        texture2d<float> tex;
    };

    kernel void probe(device float* fin [[buffer(0)]], device float* outp [[buffer(1)]],
                      uint3 id [[thread_position_in_grid]], device const Slot* slots [[buffer(2)]],
                      sampler smp [[sampler(0)]]) {
        uint i = id.x;
        uint k = uint(fin[0]) & 1u;
        outp[i] = slots[k].tex.sample(smp, float2(fin[i], 0.5), level(0.0)).x;
    }
    """)

SINGLE = textwrap.dedent("""
    #include <metal_stdlib>
    using namespace metal;

    struct Args {
        texture2d<float> albedo [[id(0)]];
        sampler smp [[id(1)]];
        device float* weights [[id(2)]];
        uint count [[id(3)]];
    };

    kernel void probe(device float* outp [[buffer(1)]], uint3 id [[thread_position_in_grid]],
                      constant Args& args [[buffer(2)]]) {
        uint i = id.x;
        float texel = args.albedo.sample(args.smp, float2(0.5, 0.5), level(0.0)).x;
        outp[i] = texel * float(args.count) + args.weights[i % args.count];
    }
    """)

RESOURCES_ONLY = textwrap.dedent("""
    #include <metal_stdlib>
    using namespace metal;

    struct Args {
        texture2d<float, access::write> image [[id(0)]];
        device atomic_uint* counter [[id(1)]];
    };

    kernel void probe(uint3 id [[thread_position_in_grid]], device Args& args [[buffer(0)]]) {
        atomic_fetch_add_explicit(&args.counter[0], 1u, memory_order_relaxed);
        args.image.write(float4(1.0), uint2(id.xy));
    }
    """)

MEMBER_ARRAYS = textwrap.dedent("""
    #include <metal_stdlib>
    using namespace metal;

    struct Material {
        array<texture2d<float>, 2> layers;
        float scale;
    };

    kernel void probe(device float* outp [[buffer(0)]], uint3 id [[thread_position_in_grid]],
                      constant Material* materials [[buffer(1)]]) {
        uint i = id.x;
        outp[i] = materials[i].layers[1].read(uint2(0, 0)).x * materials[i].scale;
    }
    """)

FRAGMENT = textwrap.dedent("""
    #include <metal_stdlib>
    using namespace metal;

    struct FragmentShaderArguments {
        texture2d<half> exampleTexture [[id(0)]];
        sampler exampleSampler [[id(1)]];
        device float* exampleBuffer [[id(2)]];
        uint32_t exampleConstant [[id(3)]];
    };

    struct RasterizerData {
        float4 position [[position]];
        float2 texCoord;
    };

    fragment float4 probe(RasterizerData in [[stage_in]],
                          device FragmentShaderArguments& fragmentShaderArgs [[buffer(0)]]) {
        half4 textureSample = fragmentShaderArgs.exampleTexture.sample(fragmentShaderArgs.exampleSampler, in.texCoord);
        uint32_t index = uint32_t(in.position.x) % fragmentShaderArgs.exampleConstant;
        float colorScale = fragmentShaderArgs.exampleBuffer[index];
        return float4(textureSample) * colorScale;
    }
    """)

REFUSED = {
    "encodes a resource": (
        """
        struct Slot { texture2d<float> tex; };
        kernel void probe(device Slot* slots [[buffer(0)]], texture2d<float> source [[texture(0)]],
                          uint3 id [[thread_position_in_grid]]) {
            slots[id.x].tex = source;
        }
        """
    ),
    "stores a whole element": (
        """
        struct Slot { texture2d<float> tex; float scale; };
        kernel void probe(device Slot* slots [[buffer(0)]], uint3 id [[thread_position_in_grid]]) {
            slots[id.x] = slots[id.x + 1];
        }
        """
    ),
}

TARGETS = ("directx", "opengl", "vulkan")


def _translate(tmp_path, source, backend, name="probe.metal"):
    path = tmp_path / name
    path.write_text(source)
    if backend == "vulkan":
        return translate_spirv(path)
    return crosstl.translate(str(path), backend=backend)


def _program(crossgl):
    return Parser(Lexer(crossgl).get_tokens()).parse()


def _check(command, tmp_path):
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def _validate_spirv(tmp_path, spirv):
    assembler, validator = shutil.which("spirv-as"), shutil.which("spirv-val")
    if assembler is None or validator is None:
        pytest.skip("spirv-as and spirv-val are not installed")
    (tmp_path / "probe.spvasm").write_text(spirv)
    _check(
        [assembler, "--target-env", "vulkan1.1", "probe.spvasm", "-o", "probe.spv"],
        tmp_path,
    )
    _check([validator, "--target-env", "vulkan1.1", "probe.spv"], tmp_path)


def _validate_glsl(tmp_path, glsl, stage):
    validator = shutil.which("glslangValidator")
    if validator is None:
        pytest.skip("glslangValidator is not installed")
    (tmp_path / f"probe.{stage}").write_text(glsl)
    _check([validator, "-S", stage, f"probe.{stage}"], tmp_path)


def _validate_hlsl(tmp_path, hlsl, profile, entry, *arguments):
    dxc = shutil.which("dxc")
    if dxc is None:
        pytest.skip("dxc is not installed")
    (tmp_path / "probe.hlsl").write_text(hlsl)
    _check([dxc, "-T", profile, "-E", entry, *arguments, "probe.hlsl"], tmp_path)


def test_an_array_of_texture_slots_becomes_a_texture_array(tmp_path):
    hlsl = _translate(tmp_path, SLOT_ARRAY, "directx")
    assert "StructuredBuffer<Slot>" not in hlsl
    assert "Texture2D slots_tex[" in hlsl
    assert "slots_tex[NonUniformResourceIndex(k)]" in hlsl
    _validate_hlsl(tmp_path, hlsl, "cs_6_6", "CSMain")


def test_an_array_of_texture_slots_validates_as_glsl_and_spirv(tmp_path):
    glsl = _translate(tmp_path, SLOT_ARRAY, "opengl")
    assert "Slot" not in glsl
    assert "slots_tex[" in glsl
    _validate_glsl(tmp_path, glsl, "comp")
    _validate_spirv(tmp_path, _translate(tmp_path, SLOT_ARRAY, "vulkan"))


def test_buffers_keep_their_bindings_next_to_texture_slots(tmp_path):
    spirv = _translate(tmp_path, SLOT_ARRAY, "vulkan")
    bindings = dict(re.findall(r"OpDecorate %(\w+) Binding (\d+)", spirv))
    assert (bindings["fin"], bindings["outp"]) == ("0", "1")
    assert sorted(bindings.values()) == ["0", "1", "2", "3"]


def test_a_single_argument_buffer_keeps_only_its_data_in_the_buffer(tmp_path):
    hlsl = _translate(tmp_path, SINGLE, "directx")
    struct = hlsl[
        hlsl.index("struct Args") : hlsl.index("};", hlsl.index("struct Args"))
    ]
    assert "count" in struct
    assert "albedo" not in struct and "smp" not in struct and "weights" not in struct
    assert "ConstantBuffer<Args> args" in hlsl
    assert "Texture2D args_albedo" in hlsl
    assert "SamplerState args_smp" in hlsl
    assert "StructuredBuffer<float> args_weights" in hlsl
    assert "args_albedo.SampleLevel(args_smp" in hlsl
    _validate_hlsl(tmp_path, hlsl, "cs_6_6", "CSMain")


@pytest.mark.parametrize("backend", ["opengl", "vulkan"])
def test_a_single_argument_buffer_validates_as_glsl_and_spirv(tmp_path, backend):
    code = _translate(tmp_path, SINGLE, backend)
    if backend == "opengl":
        assert "sampler2D args_albedo" in code
        _validate_glsl(tmp_path, code, "comp")
    else:
        _validate_spirv(tmp_path, code)


def test_an_argument_buffer_of_resources_only_is_dropped(tmp_path):
    hlsl = _translate(tmp_path, RESOURCES_ONLY, "directx")
    assert "struct Args" not in hlsl
    assert "RWTexture2D<float4> args_image" in hlsl
    assert "RWStructuredBuffer<uint> args_counter" in hlsl
    assert "InterlockedAdd(args_counter[0]" in hlsl
    _validate_hlsl(tmp_path, hlsl, "cs_6_6", "CSMain")
    _validate_glsl(tmp_path, _translate(tmp_path, RESOURCES_ONLY, "opengl"), "comp")
    _validate_spirv(tmp_path, _translate(tmp_path, RESOURCES_ONLY, "vulkan"))


def test_member_arrays_of_an_argument_buffer_array_index_one_descriptor_array(
    tmp_path,
):
    hlsl = _translate(tmp_path, MEMBER_ARRAYS, "directx")
    assert "Texture2D materials_layers[" in hlsl
    assert "materials_layers[NonUniformResourceIndex(" in hlsl
    assert "* 2" in hlsl
    assert "StructuredBuffer<Material> materials" in hlsl
    assert ".scale" in hlsl
    _validate_spirv(tmp_path, _translate(tmp_path, MEMBER_ARRAYS, "vulkan"))


def test_apple_argument_buffer_fragment_shader_compiles(tmp_path):
    hlsl = _translate(tmp_path, FRAGMENT, "directx")
    assert "fragmentShaderArgs_exampleTexture.Sample(" in hlsl
    assert "fragmentShaderArgs_exampleBuffer[" in hlsl
    # The data member keeps its place in the buffer without the [[id(3)]] that only Metal encodes.
    assert "uint exampleConstant;" in hlsl
    # The texture is texture2d<half>, so DXC needs native 16-bit types.
    _validate_hlsl(tmp_path, hlsl, "ps_6_2", "PSMain", "-enable-16bit-types")
    _validate_glsl(tmp_path, _translate(tmp_path, FRAGMENT, "opengl"), "frag")
    _validate_spirv(tmp_path, _translate(tmp_path, FRAGMENT, "vulkan"))


# Issue #5273: argument buffers in the constant address space, by reference and by pointer.
CONSTANT_FORMS = {
    "reference": (
        textwrap.dedent("""
            #include <metal_stdlib>
            using namespace metal;
            struct Slot {
                texture2d<float> tex;
                float scale;
            };
            kernel void probe(device float* fin [[buffer(0)]], device float* outp [[buffer(1)]],
                              uint3 id [[thread_position_in_grid]], constant Slot& slot [[buffer(2)]],
                              sampler smp [[sampler(0)]]) {
                uint i = id.x;
                outp[i] = slot.tex.sample(smp, float2(fin[i], 0.5), level(0.0)).x * slot.scale;
            }
            """),
        "slot_tex",
    ),
    "pointer": (
        textwrap.dedent("""
            #include <metal_stdlib>
            using namespace metal;
            struct Slot {
                texture2d<float> tex;
            };
            kernel void probe(device float* fin [[buffer(0)]], device float* outp [[buffer(1)]],
                              uint3 id [[thread_position_in_grid]], constant Slot* slots [[buffer(2)]],
                              sampler smp [[sampler(0)]]) {
                uint i = id.x;
                uint k = uint(fin[0]) & 1u;
                outp[i] = slots[k].tex.sample(smp, float2(fin[i], 0.5), level(0.0)).x;
            }
            """),
        "slots_tex[",
    ),
}

CONSTANT_FORMS["pointer to element"] = (
    CONSTANT_FORMS["pointer"][0].replace(
        "outp[i] = slots[k].tex",
        "constant Slot* slot = &slots[k]; k = 0; outp[i] = slot->tex",
    ),
    "slots_tex[",
)


@pytest.mark.parametrize("backend", TARGETS)
@pytest.mark.parametrize("form", sorted(CONSTANT_FORMS))
def test_constant_argument_buffers_become_separate_resources(tmp_path, form, backend):
    source, resource = CONSTANT_FORMS[form]
    code = _translate(tmp_path, source, backend)
    if backend == "directx":
        assert resource in code
        assert "StructuredBuffer<Slot>" not in code and "Texture2D tex" not in code
        assert ".tex." not in code
        _validate_hlsl(tmp_path, code, "cs_6_6", "CSMain")
    elif backend == "opengl":
        assert resource in code
        assert "uniform Slot { sampler2D" not in code and ".tex" not in code
        _validate_glsl(tmp_path, code, "comp")
    else:
        _validate_spirv(tmp_path, code)


@pytest.mark.parametrize("backend", TARGETS)
@pytest.mark.parametrize("case", sorted(REFUSED))
def test_argument_buffer_forms_without_separate_resources_are_refused(
    tmp_path, case, backend
):
    source = "#include <metal_stdlib>\nusing namespace metal;\n" + textwrap.dedent(
        REFUSED[case]
    )
    with pytest.raises(ArgumentBufferUnsupportedError) as raised:
        _translate(tmp_path, source, backend)
    assert raised.value.code.endswith("-argument-buffer-unsupported")


@pytest.mark.parametrize("source", [SLOT_ARRAY, SINGLE, FRAGMENT])
def test_metal_keeps_its_argument_buffers(tmp_path, source):
    metal = _translate(tmp_path, source, "metal")
    assert "args_" not in metal and "slots_tex" not in metal
    if shutil.which("xcrun") is None:
        pytest.skip("the Metal compiler is not installed")
    (tmp_path / "out.metal").write_text(metal)
    _check(
        ["xcrun", "-sdk", "macosx", "metal", "-c", "out.metal", "-o", "out.air"],
        tmp_path,
    )


@pytest.mark.parametrize("target", ["metal", "cgl", "cuda", "hip"])
def test_targets_that_hold_resources_in_buffers_are_untouched(tmp_path, target):
    program = _program(_translate(tmp_path, SINGLE, "cgl"))
    assert legalize_metal_argument_buffers(program, target) == 0
    assert any(
        member.name == "albedo"
        for struct in program.structs
        if struct.name == "Args"
        for member in struct.members
    )


INDIRECT_SLOTS = (
    SLOT_ARRAY.replace(
        "kernel void probe",
        "struct Scene { constant Slot *slots [[id(1)]]; };\nkernel void probe",
    )
    .replace("device const Slot* slots", "constant Scene& scene")
    .replace("slots[k].tex", "scene.slots[k].tex")
)


@pytest.mark.parametrize("target", [*TARGETS, "slang"])
def test_pointer_to_texture_slots_selects_a_separate_descriptor(tmp_path, target):
    code = _translate(tmp_path, INDIRECT_SLOTS, target)
    assert "scene_slots_tex" in code
    if target == "vulkan":
        assert "OpCapability RuntimeDescriptorArray" in code
        assert " NonUniform" in code
        _validate_spirv(tmp_path, code)
    elif target == "opengl":
        assert "scene_slots_tex[nonuniformEXT(k)]" in code
        _validate_glsl(tmp_path, code, "comp")
    else:
        assert "scene_slots_tex[NonUniformResourceIndex(k)]" in code
        assert "StructuredBuffer<Slot>" not in code
        if target == "directx":
            _validate_hlsl(tmp_path, code, "cs_6_6", "CSMain")


def test_pointer_to_texture_slots_keeps_the_wgsl_array_refusal(tmp_path):
    from crosstl.translator.refusals import WGSLRefusal

    with pytest.raises(
        WGSLRefusal, match="sampled texture resource array scene_slots_tex"
    ):
        _translate(tmp_path, INDIRECT_SLOTS, "wgsl")


MESH_PARTS = """
#include <metal_stdlib>
using namespace metal;
struct Part { uint mode; constant uint *indices; };
struct Mesh { constant Part *parts; };
kernel void decode(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]],
                   constant Mesh *meshes [[buffer(1)]]) {
    out[i] = meshes[i].parts[i/2u].indices[i];
}
"""


def test_vulkan_indexes_descriptors_with_the_loaded_record_offset(tmp_path):
    assembly = _translate(tmp_path, MESH_PARTS, "vulkan")
    assert "OpCapability StorageBufferArrayNonUniformIndexing" in assembly
    assert re.search(r"OpAccessChain %\S+ %meshes_parts_offsets %int_0 %\S+", assembly)
    assert "OpIAdd %uint" in assembly
    assert re.search(r"OpAccessChain %\S+ %meshes_parts_indices %\S+", assembly)
    _validate_spirv(tmp_path, assembly)


def test_vulkan_nested_record_tables_avoid_local_names(tmp_path):
    source = MESH_PARTS.replace(
        "out[i] =", "uint meshes_parts_offsets = 2; out[i] = meshes_parts_offsets +"
    )
    assembly = _translate(tmp_path, source, "vulkan")
    assert 'OpName %meshes_parts_offsets_ "meshes_parts_offsets_"' in assembly
    assert "OpAccessChain %_ptr_Uniform_uint %meshes_parts_offsets_ " in assembly
    _validate_spirv(tmp_path, assembly)


def test_vulkan_record_paths_of_different_depths_can_share_a_type(tmp_path):
    # The same Mesh type is reached directly and through five more arrays.
    layers, previous = [], "Mesh"
    for i in range(5):
        layers.append(f"struct Layer{i} {{ constant {previous} *children; }};")
        previous = f"Layer{i}"
    source = MESH_PARTS.replace("kernel ", "\n".join(layers) + "\nkernel ")
    source = source.replace(
        "constant Mesh *meshes",
        "constant Layer4 *tree [[buffer(2)]], constant Mesh *meshes",
    )
    source = source.replace(
        "out[i] =", "out[i] = tree[i]" + ".children[0]" * 5 + ".parts[i].indices[0] +"
    )
    assembly = _translate(tmp_path, source, "vulkan")
    assert "tree" + "_children" * 5 + "_parts_indices" in assembly
    assert "meshes_parts_indices" in assembly
    _validate_spirv(tmp_path, assembly)


def test_vulkan_refuses_an_array_of_record_pointers(tmp_path):
    source = MESH_PARTS.replace("constant Part *parts", "constant Part *parts[2]")
    with pytest.raises(ArgumentBufferUnsupportedError, match="single read-only"):
        _translate(tmp_path, source, "vulkan")


READ_INDEX = (
    "uint readIndex(constant Mesh& m, uint j) { return m.parts[j].indices[j]; }"
)


@pytest.mark.parametrize(
    "changes",
    [
        {
            "constant Part *parts": "constant Mesh *next; constant Part *parts",
            "meshes[i].parts": "meshes[i].next->parts",
        },
        {"constant Part *parts": "device Part *parts"},
        {"meshes[i]": "meshes[i++]"},
        {"parts[i/2u]": "parts[i++]"},
        {"meshes[i].parts[i/2u].indices[i]": "uint(meshes[i].parts != nullptr)"},
        {
            "kernel void": f"{READ_INDEX}\nkernel void",
            "meshes[i].parts[i/2u].indices[i]": "readIndex(meshes[i], i)",
        },
    ],
)
def test_vulkan_follows_other_record_pointers_by_address(tmp_path, changes):
    """No table of starting indices describes these pointers, so the module reads the address that the host stores."""
    source = MESH_PARTS
    for old, new in changes.items():
        assert old in source
        source = source.replace(old, new)
    assembly = _translate(tmp_path, source, "vulkan")
    # A null test reads the address and nothing behind it.
    is_read = "nullptr" not in source
    assert ("PhysicalStorageBufferAddresses" in assembly) is is_read
    assert "OpTypeInt 64 0" in assembly and "_offsets" not in assembly
    _validate_spirv(tmp_path, assembly)
