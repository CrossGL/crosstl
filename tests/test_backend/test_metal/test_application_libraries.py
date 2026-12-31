"""Shaders for SwiftUI and Core Image: single functions whose parameters have types of Apple's frameworks."""

import math
import re

import pytest

import crosstl
from crosstl.backend.Metal.application_libraries import (
    MetalApplicationTypeError,
    declare_application_types,
    read_c_linkage,
)
from crosstl.translator.codegen.fixed_sampler_contracts import (
    parse_fixed_sampler_contract,
)
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tests.metal_compiler import compile_where_available
from tools.coverage import validators

HEAD = "#include <metal_stdlib>\n#include <SwiftUI/SwiftUI_Metal.h>\nusing namespace metal;\n"
LAYER = HEAD + """
static half4 brighter(SwiftUI::Layer picture, float2 p) { return picture.sample(p) * 2.0h; }
[[ stitchable ]] half4 pixellate(float2 position, SwiftUI::Layer layer, float strength) {
    return brighter(layer, strength * floor(position / strength));
}
"""
CORE_IMAGE = """
#include <CoreImage/CoreImage.h>
#include <metal_stdlib>
using namespace metal;
extern "C" {
  namespace coreimage {
    float4 threshold(sample_t image, float limit, destination dest) {
      return image.r > limit ? float4(dest.coord(), 0, 1) : float4(0);
    }
    float4 blur(sampler src) {
      return src.sample(src.coord()) + src.sample(src.transform(float2(1, 2)));
    }
  }
}
[[stitchable]] half4 fade(coreimage::sample_h s, float amount) {
  return coreimage::premultiply(s) * half(amount);
}
"""
TEXTS = ("directx", "opengl", "slang", "wgsl")


def _translate(tmp_path, source, target, **options):
    path = tmp_path / "functions.metal"
    path.write_text(source)
    options.setdefault("format_output", False)
    return crosstl.translate(str(path), backend=target, **options)


def test_a_layer_has_the_members_and_the_map_of_swiftuis_header():
    code = declare_application_types(LAYER)
    assert "SwiftUI::Layer" not in code and "#include <SwiftUI" not in code
    assert re.search(r"half4 brighter\(SwiftUI_Layer picture, float2 p\)", code)
    declaration = code[code.index("struct SwiftUI_Layer") :]
    # The declaration follows the first lines' directives, before anything that names the type.
    assert code.index("struct SwiftUI_Layer") < code.index("half4 brighter")
    assert declaration.index("texture2d<half> tex;") < declaration.index(
        "float2 info[5];"
    )
    assert "metal::clamp(" in declaration and "info[3], info[4]" in declaration


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl", "slang"])
def test_a_layer_is_sampled_at_its_place_in_the_texture(tmp_path, target):
    code = _translate(tmp_path, LAYER, target)
    assert "stitchable" not in code and "SwiftUI/" not in code
    if target != "vulkan":
        assert re.search(r"info\[3\]", code) and re.search(r"info\[4\]", code)


def test_metal_output_names_swiftuis_own_type(tmp_path):
    code = _translate(tmp_path, LAYER, "metal")
    assert "#include <SwiftUI/SwiftUI_Metal.h>" in code
    assert "using SwiftUI_Layer = SwiftUI::Layer;" in code
    assert "struct SwiftUI_Layer" not in code
    assert "[[stitchable]] half4 pixellate(float2 position, SwiftUI_Layer layer" in code


def test_metal_output_declares_a_layer_that_the_program_fills(tmp_path):
    source = HEAD + """
kernel void pick(texture2d<half> image [[texture(0)]], constant float2* info [[buffer(0)]],
                 device float4* o [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    SwiftUI::Layer layer;
    layer.tex = image;
    for (int k = 0; k < 5; k++) layer.info[k] = info[k];
    o[i] = float4(layer.sample(float2(i, 0)));
}
"""
    code = _translate(tmp_path, source, "metal")
    assert "struct SwiftUI_Layer {" in code
    assert "SwiftUI::Layer" not in code
    compile_where_available(tmp_path, code)


def test_core_images_types_become_values_and_structures():
    code = declare_application_types(read_c_linkage(CORE_IMAGE))
    assert (
        "float4 threshold(float4 image, float limit, coreimage_destination dest)" in (
            code
        )
    )
    assert "float4 blur(coreimage_sampler src)" in code
    assert "half4 fade(half4 s, float amount)" in code
    assert "coreimage_premultiply(s)" in code
    # Only the methods that the program calls.
    assert "float2 transform(" in code and "gatherX" not in code
    assert "extern" not in code and "CoreImage" not in code


@pytest.mark.parametrize("target", TEXTS)
def test_core_image_kernels_are_functions_of_every_target(tmp_path, target):
    code = _translate(tmp_path, CORE_IMAGE, target)
    for name in ("threshold", "blur", "fade"):
        assert re.search(rf"\b{name}\b\s*\(", code)
    assert "stitchable" not in code and "CoreImage/" not in code
    if target == "opengl":
        # A program without an entry point tells whose samplers need the state.
        (record,) = parse_fixed_sampler_contract(code)
        assert record["functions"] == ["coreimage_sampler_sample"]
        assert record["uniforms"] == []
        assert record["state"]["s_address"] == "clamp_to_zero"


def test_a_block_of_four_pixels_is_refused():
    source = CORE_IMAGE + "void pack(coreimage::group::destination dest) { }\n"
    with pytest.raises(MetalApplicationTypeError, match="group::destination"):
        declare_application_types(source)


def test_a_program_that_brings_the_header_keeps_its_own_type():
    source = "namespace SwiftUI { struct Layer { float2 size; }; }\nfloat2 f(SwiftUI::Layer l) { return l.size; }\n"
    assert declare_application_types(source) == source


def test_c_linkage_leaves_every_other_character_in_its_place():
    source = 'extern "C" {\n  float f(float x) { return x; } // extern "C" {\n}\nextern "C" float g(float x);\n'
    code = read_c_linkage(source)
    assert len(code) == len(source) and code.count("\n") == source.count("\n")
    assert "float f(float x) { return x; }" in code
    assert code.strip().endswith("float g(float x);")
    assert 'extern "C" {' in code.splitlines()[1]
    assert code.splitlines()[2].strip() == ""


COLOURS = """
#include <metal_stdlib>
using namespace metal;
kernel void colours(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    float3 a = coreimage::srgb_to_linear(float3(o[0], o[1], -o[0]));
    float3 b = coreimage::linear_to_srgb(float3(o[0], o[2], -o[0]));
    float4 c = coreimage::unpremultiply(float4(o[0], o[1], o[3], 0.25f));
    float4 d = coreimage::unpremultiply(float4(o[0], o[1], o[3], 0.0f));
    float4 e = coreimage::srgb_to_linear(float4(0.25f, 0.25f, 0.25f, o[0]));
    float2 f = coreimage::sincos(o[0]) - coreimage::cossin(o[1]);
    float3 g = coreimage::compare(float3(-o[0], 0, o[0]), float3(1, 2, 3), float3(4, 5, 6));
    o[0] = a.x; o[1] = a.y; o[2] = a.z;
    o[3] = b.x; o[4] = b.y; o[5] = b.z;
    o[6] = c.x; o[7] = c.y; o[8] = c.z;
    o[9] = d.x; o[10] = d.y; o[11] = d.w;
    o[12] = e.x; o[13] = e.w;
    o[14] = f.x; o[15] = f.y;
    o[16] = g.x; o[17] = g.y; o[18] = g.z;
}
"""


def _linear(value):
    size = abs(value)
    curve = size / 12.92 if size < 0.04045 else ((size + 0.055) / 1.055) ** 2.4
    return math.copysign(curve, value)


def _encoded(value):
    size = abs(value)
    curve = size * 12.92 if size < 0.0031308 else 1.055 * size ** (1 / 2.4) - 0.055
    return math.copysign(curve, value)


@pytest.mark.parametrize("target", [t for t in VALUE_TARGETS if t != "rust"])
def test_core_images_functions_compute_its_values(tmp_path, target):
    given = [0.5, 0.02, 0.001, 0.75] + [0.0] * 15
    (values,) = kernel_values(tmp_path, COLOURS, target, [("f", given)], 1)
    expected = [_linear(0.5), _linear(0.02), _linear(-0.5)]
    expected += [_encoded(0.5), _encoded(0.001), _encoded(-0.5)]
    expected += [2.0, 0.08, 3.0, 0.5, 0.02, 0.0]
    expected += [_linear(0.5) * 0.5, 0.5]
    expected += [math.sin(0.5) - math.cos(0.02), math.cos(0.5) - math.sin(0.02)]
    expected += [1, 5, 6]
    assert values == pytest.approx(expected, rel=2e-5, abs=1e-6)


FUNCTIONS = """
#include <metal_stdlib>
using namespace metal;
[[stitchable]] half4 tint(float2 position, half4 color, float amount) {
    return half4(color.rgb * half(amount), color.a) + half(position.x);
}
static float hidden(float x) { return x * 2; }
[[visible]] float twice(float x) { return hidden(x); }
"""


def test_metal_output_keeps_what_the_host_finds(tmp_path):
    code = _translate(tmp_path, FUNCTIONS, "metal")
    assert "[[stitchable]] half4 tint(float2 position" in code
    assert "[[visible]] float twice(float x)" in code
    assert "static float hidden(float x)" in code
    compile_where_available(tmp_path, code)


@pytest.mark.parametrize("target", TEXTS)
def test_other_targets_have_no_mark_for_it(tmp_path, target):
    code = _translate(tmp_path, FUNCTIONS, target)
    assert "stitchable" not in code and "visible" not in code
    if target == "wgsl" and validators.available("wgsl"):
        verdict = validators.validate("wgsl", code)
        assert verdict.accepted, verdict.log


def test_a_vulkan_module_of_functions_can_be_linked(tmp_path):
    code = _translate(tmp_path, FUNCTIONS, "vulkan")
    assert "OpEntryPoint" not in code and "OpCapability Linkage" in code
    exported = re.findall(r'LinkageAttributes "([^"]+)" Export', code)
    # Neither the static function nor what the translator adds.
    assert exported == ["tint", "twice"]


def test_a_vulkan_module_with_an_entry_point_exports_nothing(tmp_path):
    code = _translate(tmp_path, COLOURS, "vulkan")
    assert "OpEntryPoint" in code and "Linkage" not in code


def test_overloads_are_exported_with_their_types(tmp_path):
    path = tmp_path / "library.cgl"
    path.write_text(
        "shader Library {\n    float f(float x) { return x; }\n    float f(vec2 x) { return x.x; }\n"
        "    float g(float x) { return f(x) + f(vec2(x)); }\n}\n"
    )
    code = crosstl.translate(str(path), backend="vulkan", format_output=False)
    exported = re.findall(r'LinkageAttributes "([^"]+)" Export', code)
    assert exported == ["f(float;", "f(v2float;", "g"]
