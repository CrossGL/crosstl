"""Barycentric-coordinate, shading-rate, view-index and stencil-export probes: fragment built-ins that GLSL takes
from extensions.

Each probe is the fragment probe of the language's module with one built-in added: it reads the fragment's barycentric
coordinates, its shading rate or the index of the view it renders into the colour it writes, or writes a stencil
reference next to the colour. GLSL uses ``gl_BaryCoordEXT`` (GL_EXT_fragment_shader_barycentric),
``gl_ShadingRateEXT`` (GL_EXT_fragment_shading_rate), ``gl_ViewID_OVR`` (GL_OVR_multiview2) and
``gl_FragStencilRefARB`` (GL_ARB_shader_stencil_export). GLSL, GLSL ES 3.20 and WebGL's GLSL ES 3.00 read the view
index through GL_OVR_multiview2, the multiview extension the Khronos registry (``xml/gl.xml``) lists for OpenGL and
OpenGL ES, so an OpenGL or OpenGL ES driver can compile and link each native probe; glslang lowers ``gl_ViewID_OVR``
to the same ``BuiltIn ViewIndex`` and ``MultiView`` capability as GL_EXT_multiview's ``gl_ViewIndex``, which Mesa's
OpenGL drivers do not take. HLSL and Slang use the ``SV_Barycentrics``, ``SV_ShadingRate``, ``SV_ViewID`` and
``SV_StencilRef`` semantics. Metal uses the ``[[barycentric_coord]]`` and ``[[stencil]]`` attributes and renders views
through vertex amplification, whose ``[[amplification_id]]`` names the view. Rust uses the ``bary_coord``,
``view_index`` and ``frag_stencil_ref_ext`` attributes. CrossGL uses the GLSL names as member semantics, and
``gl_ViewIndex`` for the view index.

Metal has no shading-rate input and rust-gpu no shading-rate built-in. WGSL has none of the four built-ins, and GLSL
ES 3.00 only the view index. The kernel languages have no fragment stage.
"""

from __future__ import annotations

from .base import ABSENT, Template

NAMES = ("barycentric-coordinate", "shading-rate", "view-index", "stencil-export")

_STENCIL = "uv.x * 255.0"

# Each program as its extension and its body.
_GLSL_PARTS = {
    "barycentric-coordinate": (
        "GL_EXT_fragment_shader_barycentric",
        "color = vec4(gl_BaryCoordEXT, uv.x);",
    ),
    "shading-rate": (
        "GL_EXT_fragment_shading_rate",
        "color = vec4(uv, float(gl_ShadingRateEXT), 1.0);",
    ),
    "view-index": (
        "GL_OVR_multiview2",
        "color = vec4(uv, float(gl_ViewID_OVR), 1.0);",
    ),
    "stencil-export": (
        "GL_ARB_shader_stencil_export",
        f"color = vec4(uv, 0.0, 1.0);\n    gl_FragStencilRefARB = int({_STENCIL});",
    ),
}
GLSL = {
    name: Template(
        program=f"#version 460\n#extension {extension} : require\n"
        "layout(location = 0) in vec2 uv;\nlayout(location = 0) out vec4 color;\n"
        f"void main() {{\n    {body}\n}}\n"
    )
    for name, (extension, body) in _GLSL_PARTS.items()
}
WEBGL = {
    **dict.fromkeys(NAMES, ABSENT),
    "view-index": Template(
        program="#version 300 es\n#extension GL_OVR_multiview2 : require\nprecision highp float;\n"
        "in vec2 uv;\nlayout(location = 0) out vec4 color;\n"
        "void main() {\n    color = vec4(uv, float(gl_ViewID_OVR), 1.0);\n}\n"
    ),
}
WGSL = dict.fromkeys(NAMES, ABSENT)
KERNELS = dict.fromkeys(NAMES, ABSENT)

_HLSL_INPUT = (
    "float4 main(float2 uv : TEXCOORD0, {parameter}) : SV_Target {{\n"
    "    return float4({value});\n}}\n"
)
_HLSL_INPUTS = {
    "barycentric-coordinate": _HLSL_INPUT.format(
        parameter="float3 bary : SV_Barycentrics", value="bary, uv.x"
    ),
    "shading-rate": _HLSL_INPUT.format(
        parameter="uint rate : SV_ShadingRate", value="uv, float(rate), 1.0"
    ),
    "view-index": _HLSL_INPUT.format(
        parameter="uint view : SV_ViewID", value="uv, float(view), 1.0"
    ),
}


def _hlsl(stage: str, stencil_mode: str) -> dict[str, Template]:
    """DXC and Slang require an explicit stencil replacement mode for SPIR-V."""
    programs = {
        name: Template(program=stage + entry, entry="main")
        for name, entry in _HLSL_INPUTS.items()
    }
    programs["stencil-export"] = Template(
        program=(
            "struct FragmentOutput {\n    float4 color : SV_Target;\n    uint stencil : SV_StencilRef;\n};\n\n"
            f"{stage}FragmentOutput main(float2 uv : TEXCOORD0) {{\n"
            f"{stencil_mode}"
            "    FragmentOutput output;\n"
            "    output.color = float4(uv, 0.0, 1.0);\n"
            f"    output.stencil = uint({_STENCIL});\n    return output;\n}}\n"
        ),
        entry="main",
    )
    return programs


HLSL = _hlsl("", "#ifdef __spirv__\n    vk::ext_execution_mode(5027);\n#endif\n")
SLANG = _hlsl(
    '[shader("fragment")]\n',
    "    __target_switch {\n"
    "    case spirv: spirv_asm { OpExecutionMode __entryPoint StencilRefReplacingEXT; }; break;\n"
    "    default: break;\n"
    "    }\n",
)

_METAL_HEADER = (
    "#include <metal_stdlib>\nusing namespace metal;\n\n"
    "struct FragmentIn {\n    float2 uv;\n};\n\n"
)
_METAL_PROBE = (
    "fragment float4 probe(FragmentIn in [[stage_in]], {parameter}) {{\n"
    "    return float4({value});\n}}\n"
)
_METAL = {
    "barycentric-coordinate": _METAL_PROBE.format(
        parameter="float3 bary [[barycentric_coord]]", value="bary, in.uv.x"
    ),
    "view-index": _METAL_PROBE.format(
        parameter="uint view [[amplification_id]]", value="in.uv, float(view), 1.0"
    ),
    "stencil-export": (
        "struct FragmentOut {\n    float4 color [[color(0)]];\n    uint stencil [[stencil]];\n};\n\n"
        "fragment FragmentOut probe(FragmentIn in [[stage_in]]) {\n    FragmentOut out;\n"
        "    out.color = float4(in.uv, 0.0, 1.0);\n"
        f"    out.stencil = uint({_STENCIL.replace('uv', 'in.uv')});\n    return out;\n}}\n"
    ),
}
METAL = {
    name: Template(program=_METAL_HEADER + _METAL[name]) if name in _METAL else ABSENT
    for name in NAMES
}

_RUST_HEADER = "#![no_std]\nuse spirv_std::glam::*;\nuse spirv_std::spirv;\n\n"
# Each entry point as its execution modes, its parameters and its body. Vulkan requires every integer input of a
# fragment shader to be flat, built-ins included, as glslang declares them.
_RUST = {
    "barycentric-coordinate": (
        "",
        "uv: Vec2, #[spirv(bary_coord)] bary: Vec3, color: &mut Vec4",
        "    *color = Vec4::new(bary.x, bary.y, bary.z, uv.x);\n",
    ),
    "view-index": (
        "",
        "uv: Vec2, #[spirv(view_index, flat)] view: u32, color: &mut Vec4",
        "    *color = Vec4::new(uv.x, uv.y, view as f32, 1.0);\n",
    ),
    "stencil-export": (
        "(stencil_ref_replacing_ext)",
        "uv: Vec2, color: &mut Vec4, #[spirv(frag_stencil_ref_ext)] stencil: &mut i32",
        f"    *color = Vec4::new(uv.x, uv.y, 0.0, 1.0);\n    *stencil = ({_STENCIL}) as i32;\n",
    ),
}
RUST = {
    name: (
        Template(
            program=f"{_RUST_HEADER}#[spirv(fragment{_RUST[name][0]})]\n"
            f"pub fn main({_RUST[name][1]}) {{\n{_RUST[name][2]}}}\n",
            entry="main",
        )
        if name in _RUST
        else ABSENT
    )
    for name in NAMES
}

# Each probe as its extra input member, its extra output member and its body.
_CROSSGL_PARTS = {
    "barycentric-coordinate": (
        "        vec3 bary @ gl_BaryCoordEXT;\n",
        "",
        "output.color = vec4(input.bary, input.uv.x);",
    ),
    "shading-rate": (
        "        int rate @ gl_ShadingRateEXT;\n",
        "",
        "output.color = vec4(input.uv, float(input.rate), 1.0);",
    ),
    "view-index": (
        "        int view @ gl_ViewIndex;\n",
        "",
        "output.color = vec4(input.uv, float(input.view), 1.0);",
    ),
    "stencil-export": (
        "",
        "        int stencil @ gl_FragStencilRefARB;\n",
        "output.color = vec4(input.uv, 0.0, 1.0);\n"
        f"            output.stencil = int({_STENCIL.replace('uv', 'input.uv')});",
    ),
}
CROSSGL = {
    name: Template(
        program="shader Probe {\n    struct FragmentInput {\n        vec2 uv;\n"
        f"{inputs}    }}\n    struct FragmentOutput {{\n        vec4 color;\n{outputs}    }}\n"
        "    fragment {\n        FragmentOutput main(FragmentInput input) {\n"
        f"            FragmentOutput output;\n            {body}\n"
        "            return output;\n        }\n    }\n}\n"
    )
    for name, (inputs, outputs, body) in _CROSSGL_PARTS.items()
}
