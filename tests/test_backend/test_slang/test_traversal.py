"""Slang's multilevel traversal calls keep native matrix semantics and stage restrictions."""

import pytest

from tools.coverage import runner


@pytest.mark.parametrize(
    "operation", ["GetTraversableObjectToWorld", "GetTraversableWorldToObject"]
)
def test_traversal_matrix_direct_index_and_composition(operation):
    source = f"""
        struct Payload {{ float4 color; }};
        RWStructuredBuffer<uint64_t> handles;
        RWStructuredBuffer<float> outp;
        [shader("closesthit")]
        void main(inout Payload payload, in BuiltInTriangleIntersectionAttributes attributes) {{
            outp[0] = {operation}(handles[0])[2].w;
            float3 p = mul({operation}(handles[1]), float4(1.0f));
            outp[1] = p.x;
        }}
    """
    crossgl = runner.translate(source, ".slang", "cgl", "slang")
    assert f"{operation}(handles[0])[3][2]" in crossgl
    output = runner.translate(crossgl, ".cgl", "slang", "cgl")
    assert output.count(operation + "(") == 2
    assert f"({operation}(handles[0]))[2][3]" in output
    assert f"mul({operation}(handles[1]), float4(1.0))" in output


@pytest.mark.parametrize(
    "stage,call,reason",
    [
        (
            "compute",
            "GetTraversableChild(uint64_t(0))",
            "cannot call GetTraversableChild",
        ),
        (
            "ray_generation",
            "GetTransformListSize()",
            "cannot call GetTransformListSize",
        ),
        (
            "ray_generation",
            "GetTransformListHandle(0u)",
            "cannot call GetTransformListHandle",
        ),
        ("ray_generation", "GetTraversableChild()", "requires 1 argument"),
    ],
)
def test_invalid_stages_and_argument_counts_are_refused(stage, call, reason):
    code = (
        f"shader Probe {{ {stage} {{ void main() {{ uint64_t value = {call}; }} }} }}"
    )
    with pytest.raises(runner.Refused, match=reason):
        runner.translate(code, ".cgl", "slang", "cgl")


def test_ordinary_functions_win_and_other_targets_have_no_traversal_intrinsic():
    code = "shader Probe { compute { void main() { uint size = GetTransformListSize(); } } }"
    with pytest.raises(runner.Refused, match="undeclared-function"):
        runner.translate(code, ".cgl", "directx", "cgl")
    user = code.replace("compute", "uint GetTransformListSize() { return 3u; } compute")
    result = runner.translate(user, ".cgl", "slang", "cgl")
    assert "return 3u;" in result and result.count("GetTransformListSize()") == 2
