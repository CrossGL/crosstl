"""DXC and the host must use the model required by the comparison method in the generated shader."""

import pytest

import crosstl
from crosstl.project.directx_toolchain import (
    directx_target_profiles_for_source,
    dxc_profile_for_source,
    minimum_shader_model,
)

_FRAGMENT = """shader Shadow {
    fragment {
        uniform texture2D depth;
        uniform comparison_sampler compareDepth;
        vec4 main(vec4 position @ gl_FragCoord) @ gl_FragColor {
            return vec4(%s);
        }
    }
}
"""


@pytest.mark.parametrize(
    ("operation", "extra", "method", "profile"),
    [
        ("textureCompare", "", "SampleCmp", "ps_6_0"),
        ("textureCompareLod", ", 0.0", "SampleCmpLevelZero", "ps_6_0"),
        ("textureCompareLod", ", 1.0", "SampleCmpLevel", "ps_6_7"),
        ("textureCompare", ", 1.0", "SampleCmpBias", "ps_6_8"),
        (
            "textureCompareGrad",
            ", vec2(1.0, 0.0), vec2(0.0, 1.0)",
            "SampleCmpGrad",
            "ps_6_8",
        ),
    ],
)
def test_the_emitted_shadow_method_selects_the_profile(
    tmp_path, operation, extra, method, profile
):
    path = tmp_path / "sample.cgl"
    call = f"{operation}(depth, compareDepth, position.xy, 0.5{extra})"
    path.write_text(_FRAGMENT % call, encoding="utf-8")
    hlsl = crosstl.translate(str(path), backend="directx", format_output=False)
    assert f".{method}(" in hlsl
    assert dxc_profile_for_source("ps_6_0", hlsl) == profile
    assert dxc_profile_for_source("ps_6_9", hlsl) == "ps_6_9"
    assert dxc_profile_for_source("lib_6_0", hlsl) == profile.replace("ps_", "lib_")
    expected = ("directx-11", "directx-12") if profile == "ps_6_0" else ("directx-12",)
    assert directx_target_profiles_for_source(hlsl) == expected


def test_indexed_textures_keep_the_highest_requirement():
    source = """TextureCubeArray<float> maps[3];
    Texture2D depth;
    float a = depth.SampleCmpLevel(s, uv, z, mip);
    float b = maps[indices[i]] /* map */ . SampleCmpGrad (s, p, z, u, v);
    """
    assert minimum_shader_model(source) == (6, 8)
    assert minimum_shader_model(source + "[GroupSharedLimit(50000)]") == (6, 10)
    assert dxc_profile_for_source("cs_6_0", source) == "cs_6_8"


def test_matching_names_do_not_require_comparison_sampling():
    source = """
    Texture2D depth;
    User object;
    float y = object.SampleCmpGrad(a);
    float z = SampleCmpLevel(depth);
    float w = depth.SampleCmpGradient(a);
    string example = "depth.SampleCmpGrad(s, uv, z, dx, dy)";
    // depth.SampleCmpBias(s, uv, z, bias);
    /* depth.SampleCmpLevel(s, uv, z, level); */
    """
    assert minimum_shader_model(source) is None
    assert directx_target_profiles_for_source(source) == ("directx-11", "directx-12")
