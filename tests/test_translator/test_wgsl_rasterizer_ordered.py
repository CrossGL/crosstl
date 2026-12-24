"""WGSL output refuses rasterizer-ordered resources instead of dropping the ordering.

WGSL has no rasterizer-ordered views and no fragment shader interlock, so a
``@rasterizer_ordered`` image or buffer (HLSL's and Slang's
``RasterizerOrdered*`` views, MSL's ``[[raster_order_group(N)]]``) cannot keep
the primitive order of the accesses overlapping fragments make to it. The
output used to declare the resource as a plain storage texture or buffer, so
blending or accumulation that depends on that order raced and nothing reported
that the ordering was lost.
"""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.refusals import WGSLRefusal

IMAGE = """shader Probe {
    image2D accum @rasterizer_ordered @rgba32f;
    struct FragmentInput {
        vec4 coord @ gl_FragCoord;
        vec2 uv;
    }
    struct FragmentOutput {
        vec4 color;
    }
    fragment {
        FragmentOutput main(FragmentInput input) {
            FragmentOutput output;
            ivec2 p = ivec2(input.coord.xy);
            imageStore(accum, p, imageLoad(accum, p) + vec4(input.uv, 0.0, 1.0));
            output.color = vec4(input.uv, 0.0, 1.0);
            return output;
        }
    }
}
"""

BUFFER = """shader Probe {
    RWStructuredBuffer<vec4> accum @rasterizer_ordered;
    struct FragmentInput {
        vec4 coord @ gl_FragCoord;
        vec2 uv;
    }
    struct FragmentOutput {
        vec4 color;
    }
    fragment {
        FragmentOutput main(FragmentInput input) {
            FragmentOutput output;
            uint k = uint(input.coord.y) * 64u + uint(input.coord.x);
            accum[k] = accum[k] + vec4(input.uv, 0.0, 1.0);
            output.color = vec4(input.uv, 0.0, 1.0);
            return output;
        }
    }
}
"""

# Metal import writes ``[[raster_order_group(N)]]`` on a fragment argument as an ordered entry parameter.
ENTRY_BUFFER = """shader Probe {
    struct FragmentIn {
        vec4 coord @gl_Position;
        vec2 uv;
    }
    fragment {
        @ stage_entry
        vec4 probe(FragmentIn in_, RWStructuredBuffer<vec4> accum @buffer(0) @rasterizer_ordered) {
            uint k = uint(in_.coord.y) * 64u + uint(in_.coord.x);
            buffer_store(accum, k, buffer_load(accum, k) + vec4(in_.uv, 0.0, 1.0));
            return vec4(in_.uv, 0.0, 1.0);
        }
    }
}
"""

ENTRY_IMAGE = """shader Probe {
    struct FragmentIn {
        vec4 coord @gl_Position;
    }
    fragment {
        @ stage_entry
        vec4 probe(FragmentIn in_, image2D accum @rgba32f @rasterizer_ordered) {
            ivec2 p = ivec2(in_.coord.xy);
            imageStore(accum, p, imageLoad(accum, p) + vec4(1.0));
            return imageLoad(accum, p);
        }
    }
}
"""

HLSL_SOURCE = """RasterizerOrderedStructuredBuffer<float4> accum : register(u0);
float4 main(float4 pos : SV_Position) : SV_Target {
    uint k = uint(pos.y) * 64u + uint(pos.x);
    accum[k] = accum[k] + float4(1, 0, 0, 1);
    return float4(1, 1, 1, 1);
}
"""

UNORDERED = BUFFER.replace(" @rasterizer_ordered", "")


def _translate(tmp_path, source, name="shader.cgl"):
    path = tmp_path / name
    path.write_text(source)
    return crosstl.translate(str(path), backend="wgsl", format_output=False)


@pytest.mark.parametrize(
    "source, name",
    [
        (IMAGE, "shader.cgl"),
        (BUFFER, "shader.cgl"),
        (ENTRY_BUFFER, "shader.cgl"),
        (ENTRY_IMAGE, "shader.cgl"),
        (HLSL_SOURCE, "shader.hlsl"),
        (HLSL_SOURCE, "shader.slang"),
    ],
    ids=["image", "buffer", "entry-buffer", "entry-image", "hlsl-rov", "slang-rov"],
)
def test_rasterizer_ordered_resource_is_refused(tmp_path, source, name):
    with pytest.raises(WGSLRefusal, match="rasterizer-ordered.*'accum'"):
        _translate(tmp_path, source, name)


def test_unordered_resource_still_translates(tmp_path):
    code = _translate(tmp_path, UNORDERED)
    assert "var<storage, read_write> accum" in code
    if shutil.which("naga"):
        (tmp_path / "out.wgsl").write_text(code)
        checked = subprocess.run(
            ["naga", "out.wgsl"], cwd=tmp_path, capture_output=True, text=True
        )
        assert checked.returncode == 0, checked.stdout + checked.stderr
