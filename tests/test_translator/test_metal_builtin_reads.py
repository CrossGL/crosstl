"""``gl_`` built-ins that a CrossGL function names and MSL has no parameter for, in Metal output.

GLSL reads ``gl_SamplePosition`` and ``gl_NumSamples`` by name (GLSL 4.60 section 7.1.5 and 7.4); MSL asks for them
with ``get_sample_position`` and ``get_num_samples`` (MSL section 6.13). The Metal generator copied those reads, and
the names of built-ins MSL lacks altogether (``gl_SMIDNV``, ``gl_DeviceIndex``), verbatim into the output, where they
were undeclared identifiers. ``codegen.metal_builtin_reads`` now writes the queries or refuses the name.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.semantics.builtin_values import BuiltinValueUnsupportedError

SAMPLE_QUERIES = """shader Samples {
    fragment {
        buffer float* outp;
        vec2 offset(float s) {
            return gl_SamplePosition * s + vec2(float(gl_NumSamples));
        }
        vec4 main() @ gl_FragColor {
            vec2 p = offset(2.0);
            outp[gl_SampleID] = gl_SamplePosition.x + p.y;
            return vec4(p, 0.0, float(gl_NumSamples - 1));
        }
    }
}
"""

ALIASES = """shader Aliases {
    vertex {
        vec4 main() @ gl_Position {
            return vec4(float(gl_BaseVertexARB), float(gl_BaseInstanceARB), 0.0, 1.0);
        }
    }
    fragment {
        vec4 main() @ gl_FragColor {
            return vec4(gl_IsFrontFace ? 1.0 : 0.0);
        }
    }
}
"""


def _stage_read(stage, name, type_name="uint"):
    signature = {
        "compute": "void main()",
        "fragment": "vec4 main() @ gl_FragColor",
        "vertex": "vec4 main() @ gl_Position",
    }[stage]
    layout = (
        "layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;"
        if stage == "compute"
        else ""
    )
    result = "" if stage == "compute" else "return vec4(0.0);"
    return f"""shader Probe {{
    {stage} {{
        buffer {type_name}* outp;
        {layout}
        {signature} {{
            {type_name} x = {name};
            outp[0] = x;
            {result}
        }}
    }}
}}
"""


def _translate(tmp_path, source, backend="metal"):
    path = tmp_path / "probe.cgl"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _compile(tmp_path, code):
    if shutil.which("xcrun") is None:
        pytest.skip("the Metal compiler is not available")
    source = tmp_path / "probe.metal"
    source.write_text(code, encoding="utf-8")
    result = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", "-Werror", "-c", str(source)]
        + ["-o", str(tmp_path / "probe.air")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if "unable to find utility" in result.stderr:
        pytest.skip("the Metal compiler is not available")
    assert result.returncode == 0, result.stderr + code


def test_sample_position_and_count_become_fragment_queries(tmp_path):
    code = _translate(tmp_path, SAMPLE_QUERIES)
    assert "gl_SamplePosition" not in code and "gl_NumSamples" not in code, code
    flat = " ".join(code.split())
    # The entry point takes the sample index, and the helper receives it from the call.
    sample = re.search(r"uint (\w+) \[\[sample_id\]\]", flat)
    assert sample is not None, code
    helper = re.search(r"float2 offset\(float s, int (\w+)\)", flat)
    assert helper is not None, code
    assert f"get_sample_position(uint({helper.group(1)}))" in flat, code
    assert flat.count("int(get_num_samples())") == 2, code
    _compile(tmp_path, code)


def test_aliases_take_the_canonical_builtins(tmp_path):
    code = _translate(tmp_path, ALIASES)
    for alias in ("gl_BaseVertexARB", "gl_BaseInstanceARB", "gl_IsFrontFace"):
        assert alias not in code, code
    assert "[[base_vertex]]" in code and "[[base_instance]]" in code, code
    assert "[[front_facing]]" in code, code
    _compile(tmp_path, code)


@pytest.mark.parametrize(
    "stage, name",
    [
        ("compute", "gl_SMIDNV"),
        ("compute", "gl_WarpIDNV"),
        ("fragment", "gl_SMCountNV"),
        ("vertex", "gl_WarpsPerSMNV"),
        ("compute", "gl_DeviceIndex"),
        ("fragment", "gl_FullyCoveredEXT"),
        ("fragment", "gl_FragInvocationCountEXT"),
        ("fragment", "gl_BaryCoordSmoothAMD"),
        ("fragment", "gl_BaryCoordPullModelAMD"),
        ("vertex", "gl_ViewportMaskNV"),
        ("vertex", "gl_PrimitiveShadingRateEXT"),
        ("fragment", "gl_QuadGroupID"),
        ("fragment", "gl_QuadGroupInvocationID"),
        ("fragment", "gl_ClipDistance"),
        ("compute", "gl_NumSamples"),
        ("vertex", "gl_NumSamples"),
    ],
)
def test_builtins_metal_lacks_are_refused(tmp_path, stage, name):
    with pytest.raises(BuiltinValueUnsupportedError, match=re.escape(name)):
        _translate(tmp_path, _stage_read(stage, name))


def test_sample_count_in_a_helper_two_stages_call_is_refused(tmp_path):
    source = """shader Shared {
    int samples() { return gl_NumSamples; }
    fragment {
        buffer int* outp;
        vec4 main() @ gl_FragColor { outp[0] = samples(); return vec4(0.0); }
    }
    compute {
        buffer int* outp;
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() { outp[0] = samples(); }
    }
}
"""
    with pytest.raises(BuiltinValueUnsupportedError, match="compute"):
        _translate(tmp_path, source)


def test_quad_group_indices_stay_kernel_parameters(tmp_path):
    code = _translate(tmp_path, _stage_read("compute", "gl_QuadGroupInvocationID"))
    assert "[[thread_index_in_quadgroup]]" in code, code
    _compile(tmp_path, code)


def test_glsl_output_keeps_the_builtins(tmp_path):
    code = _translate(tmp_path, SAMPLE_QUERIES, backend="opengl")
    assert "gl_SamplePosition" in code and "gl_NumSamples" in code, code
    assert "get_sample_position" not in code and "get_num_samples" not in code, code
