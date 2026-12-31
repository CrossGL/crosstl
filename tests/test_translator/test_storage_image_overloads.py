"""An image argument has the access of the overload selected at that call."""

import pytest

import crosstl
from crosstl.translator import ast as A
from crosstl.translator import parse
from crosstl.translator.codegen.image_access_contracts import (
    collect_function_image_access_requirements,
    collect_function_parameter_names,
)
from crosstl.translator.codegen.metal_codegen import MetalCodeGen
from crosstl.translator.codegen.spirv_refusals import SpirvLoweringRefused
from crosstl.translator.refusals import TranslationRefusal
from crosstl.translator.semantics.hub_types import call_name
from crosstl.translator.semantics.overloaded_functions import rename_image_overloads
from tests.conformance.native import metal_language_version
from tools.coverage import validators

FORWARD = """#version 460
#extension GL_EXT_shader_image_load_formatted : require
layout(local_size_x=1) in;
layout(binding=0) uniform readonly uimage2D src;
layout(binding=1) uniform writeonly uimage2D dst;
void exchange(writeonly uimage2D first, readonly uimage2D second) {
    imageStore(first, ivec2(0), imageLoad(second, ivec2(0)));
}
void exchange(readonly uimage2D first, writeonly uimage2D second, uint x) {
    exchange(second, first);
}
void main() { exchange(src, dst, 5u); }
"""

SIGNED = """shader K {
    uimage2D src @binding(0) @r32ui @readonly;
    uimage2D dst @binding(1) @r32ui @writeonly;
    int pick_2() { return 1; }
    uint pick(uimage2D tex, int x) { return imageLoad(tex, ivec2(0)).x; }
    uint pick(uimage2D tex, uint x) { imageStore(tex, ivec2(0), uvec4(x)); return x; }
    compute {
        void main() {
            int pick_3 = pick_2();
            uint v = pick(src, pick_3);
            uint r = pick(dst, v);
        }
    }
}"""

OUTPUTS = {
    "metal": "metal",
    "opengl": "glsl",
    "gles": "gles",
    "directx": "hlsl",
    "vulkan": "spirv",
}


@pytest.mark.parametrize("target", OUTPUTS)
def test_forwarding_images_can_exchange_the_read_and_write_positions(tmp_path, target):
    path = tmp_path / "exchange.comp"
    path.write_text(FORWARD)
    code = crosstl.translate(str(path), target, format_output=False)
    if target in {"opengl", "gles"}:
        assert "imageStore(dst, ivec2(0), imageLoad(src, ivec2(0)))" in code
    elif target == "vulkan":
        assert code.count("OpImageRead") == code.count("OpImageWrite") == 1
        assert code.count("OpFunctionCall") == 2
    else:
        assert "exchange(second, first)" in code
        assert "exchange_2(src, dst, 5u)" in code
    language = OUTPUTS[target]
    if validators.available(language):
        result = validators.validate(language, code, "compute")
        assert result.accepted, result.log


def test_forwarding_images_compiles_on_metal(tmp_path):
    Metal = pytest.importorskip("Metal")
    device = Metal.MTLCreateSystemDefaultDevice()
    if device is None:
        pytest.skip("no Metal device")
    path = tmp_path / "exchange.comp"
    path.write_text(FORWARD)
    code = crosstl.translate(str(path), "metal", format_output=False)
    options = Metal.MTLCompileOptions.new()
    options.setLanguageVersion_(metal_language_version(Metal))
    library, error = device.newLibraryWithSource_options_error_(code, options, None)
    assert library is not None, (error, code)
    entry = library.newFunctionWithName_("kernel_main")
    assert entry is not None, code
    pipeline, error = device.newComputePipelineStateWithFunction_error_(entry, None)
    assert pipeline is not None, error


def _calls(program, prefix):
    return [
        call_name(node)
        for node in program.walk()
        if isinstance(node, A.FunctionCallNode) and call_name(node).startswith(prefix)
    ]


def test_signedness_selects_the_overload_and_existing_names_are_reserved():
    program = parse(SIGNED)
    assert rename_image_overloads(program, "metal") == 1
    assert [f.name for f in program.functions] == ["pick_2", "pick", "pick_4"]
    assert _calls(program, "pick") == ["pick_2", "pick", "pick_4"]


@pytest.mark.parametrize("target", OUTPUTS)
@pytest.mark.parametrize(
    "before, after, access",
    [
        ("pick(src,", "pick(dst,", "read-capable"),
        ("pick(dst,", "pick(src,", "write-capable"),
    ],
)
def test_the_selected_overload_must_allow_the_access(
    tmp_path, target, before, after, access
):
    path = tmp_path / "access.cgl"
    path.write_text(SIGNED.replace(before, after))
    refusal = SpirvLoweringRefused if target == "vulkan" else TranslationRefusal
    with pytest.raises(refusal, match=f"requires {access} storage image access"):
        crosstl.translate(str(path), target, format_output=False)


def test_ambiguous_call_leaves_the_whole_group_alone():
    program = parse(
        SIGNED.replace("pick(src, pick_3)", "pick(src, 1u)").replace(
            "pick(dst, v)", "pick(dst, unknown)"
        )
    )
    assert rename_image_overloads(program, "metal") == 0
    assert _calls(program, "pick") == ["pick_2", "pick", "pick"]


@pytest.mark.parametrize(
    "space, selected", [("thread", "readAt_2"), ("threadgroup", "readAt")]
)
def test_an_image_overload_can_also_take_an_address(space, selected):
    program = parse("""shader K {
        uint readAt(uimage2D tex, uint a) { return imageLoad(tex, ivec2(0)).x; }
        uint readAt(uimage2D tex, uint b) { return 1u; }
        uint both(uimage2D tex, uint x, uint y) {
            return readAt(tex, x) + readAt(tex, y);
        }
    }""")
    first, second, caller = program.functions
    for index, (function, address) in enumerate(
        [(first, "device"), (second, "thread")], 1
    ):
        for param in function.parameters[1], caller.parameters[index]:
            param.param_type = A.PointerType(
                A.PrimitiveType("uint"), address_space=address
            )
    caller.parameters[2].param_type.address_space = space
    assert rename_image_overloads(program, "metal") == int(selected != "readAt")
    assert _calls(caller, "readAt") == ["readAt", selected]


def test_the_stage_entry_keeps_its_host_name():
    program = parse(SIGNED)
    entry = next(iter(program.stages.values())).entry_point
    entry.name = "pick"
    assert rename_image_overloads(program, "metal") == 0
    assert entry.name == "pick"
    assert _calls(program, "pick") == ["pick_2", "pick", "pick"]


def test_a_stage_can_have_its_own_function_of_the_same_name():
    program = parse("""shader K {
        void set_pixel(uimage2D a, uint x) { imageStore(a, ivec2(0), uvec4(x)); }
        void set_pixel(uimage2D a, uint x, uint y) { set_pixel(a, y); }
        compute {
            void set_pixel(uint x) { }
            void main() { set_pixel(1u); }
        }
    }""")
    assert rename_image_overloads(program, "vulkan") == 0
    assert _calls(program, "set_pixel") == ["set_pixel", "set_pixel"]


def test_direct_collection_follows_new_accesses_to_a_fixed_point():
    program = parse("""shader K {
        void write_at(uimage2D a, uimage2D b, uimage2D c) {
            imageStore(a, ivec2(0), uvec4(1u));
        }
        void write_at(uimage2D a, uimage2D b, uimage2D c, uint extra) {
            write_at(b, c, a);
        }
    }""")
    generator = MetalCodeGen()
    accesses = collect_function_image_access_requirements(
        program.functions,
        collect_function_parameter_names(program.functions),
        generator.iter_ast_nodes,
        generator.function_call_name,
        generator.expression_name,
    )
    assert accesses == {"write_at": {"a": "write", "b": "write", "c": "write"}}
