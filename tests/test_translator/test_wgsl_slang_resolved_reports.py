"""Programs of resolved WGSL and Slang reports keep translating to output that the reference compilers accept."""

import re

import pytest

import crosstl
from tools.coverage import validators

BUFFERS = """
shader Probe {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* inp @readonly;
        buffer float* outp @binding(3);
        void main() { outp[0] = inp[0]; }
    }
}
"""
SET = """
shader Probe {
    buffer float* outp @set(1) @binding(3);
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() { outp[0] = 1.0; }
    }
}
"""
SAMPLES = """
shader Probe {
    vec4 shade(sampler2D t, vec2 uv) { return texture(t, uv); }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer vec4* outp;
        uniform sampler2D u0;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            outp[i] = shade(u0, vec2(0.5)) + textureOffset(u0, vec2(0.5), ivec2(1, 0));
        }
    }
}
"""
FRAGMENT = """
#include <metal_stdlib>
using namespace metal;
struct VOut { float4 position [[position]]; float2 uv; };
fragment float4 fragment_main(VOut in [[stage_in]], texture2d<float> tex [[texture(0)]],
                              sampler samp [[sampler(0)]]) {
    return tex.sample(samp, in.uv);
}
"""
STENCIL = """
shader Probe {
    struct FragmentInput { vec2 uv; }
    struct FragmentOutput { vec4 color; int stencil @ gl_FragStencilRefARB; }
    fragment {
        FragmentOutput main(FragmentInput input) {
            FragmentOutput output;
            output.color = vec4(input.uv, 0.0, 1.0);
            output.stencil = int(input.uv.x * 255.0);
            return output;
        }
    }
}
"""
CONSTRUCTORS = """
shader P {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* outp;
        void main() {
            vec2<float> a = vec2<float>(outp[1]);
            vec3<int> b = vec3<int>(1);
            vec2<uint> c = vec2<uint>(2u);
            outp[0] = a.x + float(b.y) + float(c.x);
        }
    }
}
"""


def translate(tmp_path, source, target, stage="compute", suffix=".cgl"):
    """The output for ``target``, accepted by its compiler where that is installed."""
    path = tmp_path / f"probe{suffix}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    language = {"directx": "hlsl"}.get(target, target)
    if validators.available(language):
        verdict = validators.validate(language, code, stage)
        assert verdict.accepted, verdict.log + code
    return code


def test_a_stage_buffer_with_an_attribute_is_declared_in_wgsl(tmp_path):
    code = translate(tmp_path, BUFFERS, "wgsl")
    assert re.search(r"@binding\(3\)\s+var<storage, read_write> outp:", code)
    assert re.search(r"var<storage, read_write> inp:", code)


def test_a_shader_buffer_with_a_set_is_declared_in_wgsl(tmp_path):
    code = translate(tmp_path, SET, "wgsl")
    assert re.search(
        r"@group\(1\)\s+@binding\(3\)\s+var<storage, read_write> outp:", code
    )


def test_samples_reached_from_a_compute_stage_name_their_level_in_wgsl(tmp_path):
    code = translate(tmp_path, SAMPLES, "wgsl")
    assert "textureSample(" not in code
    assert code.count("textureSampleLevel(") == 2


def test_a_metal_fragment_texture_is_a_module_variable_in_wgsl(tmp_path):
    code = translate(tmp_path, FRAGMENT, "wgsl", "fragment", ".metal")
    assert re.search(r"@group\(0\)\s+@binding\(\d+\)\s+var tex: texture_2d<f32>;", code)
    assert re.search(r"@group\(0\)\s+@binding\(\d+\)\s+var samp: sampler;", code)
    assert "tex_sampler" not in code


@pytest.mark.parametrize("target", ["directx", "slang"])
def test_a_signed_stencil_output_is_converted(tmp_path, target):
    code = translate(tmp_path, STENCIL, target, "fragment")
    assert re.search(r"u?int stencil\s*: SV_StencilRef", code)


@pytest.mark.parametrize("target", ["slang", "cuda", "hip"])
def test_a_constructor_that_names_its_element_type(tmp_path, target):
    code = translate(tmp_path, CONSTRUCTORS, target)
    assert "vec2<" not in code and "vec3<" not in code


def test_a_write_only_buffer_is_read_write_in_wgsl(tmp_path):
    code = translate(
        tmp_path, BUFFERS.replace("outp @binding(3)", "outp @writeonly"), "wgsl"
    )
    assert re.search(r"var<storage, read_write> outp:", code)
