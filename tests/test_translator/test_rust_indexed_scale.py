"""Indexed stage vectors should be loaded once before a scalar product."""

import pytest

from .test_rust_gpu_tessellation import _assert_compiles, _input_length, _rust


def _stage(product, width=4, *, functions=""):
    vector = f"vec{width}"
    return f"""
        shader Scale {{
            in {vector} points[3] @location(0);
            out {vector} scaled[3] @location(0);
            {functions}
            tessellation_control {{
                layout(vertices = 3) out;
                void main() {{
                    scaled[gl_InvocationID] = {product};
                    if (gl_InvocationID == 0) {{
                        gl_TessLevelOuter[0] = 1.0;
                        gl_TessLevelOuter[1] = 1.0;
                        gl_TessLevelOuter[2] = 1.0;
                        gl_TessLevelInner[0] = 1.0;
                    }}
                }}
            }}
        }}
    """


@pytest.mark.parametrize("width", [2, 3, 4])
def test_indexed_scale_reads_each_stage_vector_once(width, tmp_path):
    code = _rust(_stage("points[gl_InvocationID] * float(gl_PatchVerticesIn)", width))
    read = "points[gl_InvocationID as usize]"
    assert code.count(read) == 1
    assert f"({read} * (gl_PatchVerticesIn as f32))" in code
    assembly = _assert_compiles(code, tmp_path, ("Inner", "Outer"))
    if assembly:
        assert _input_length(assembly, "TessellationControl", "Location 0") == 3


def test_index_and_scale_calls_remain_single_and_ordered():
    code = _rust(
        _stage(
            "points[choose()] * factor()",
            functions="int choose() { return 1; } float factor() { return 4.0; }",
        )
    )
    store = next(line for line in code.splitlines() if "scaled[" in line)
    assert store.count("choose()") == store.count("factor()") == 1
    assert store.index("choose()") < store.index("factor()")


@pytest.mark.parametrize(
    "expression",
    [
        "points[1] * 2.0",
        "points[gl_InvocationID] * 2",
        "points[gl_InvocationID] / 2.0",
        "2.0 * points[gl_InvocationID]",
    ],
)
def test_other_products_keep_their_per_lane_conversions(expression):
    code = _rust(_stage(expression))
    store = next(line for line in code.splitlines() if "scaled[" in line)
    assert "Vec4::new(" in store
    assert ".x" in store and ".w" in store


@pytest.mark.parametrize("count", [2, 3, 4])
def test_unconditional_point_scale_keeps_full_input_declaration(count, tmp_path):
    source = (
        _stage("points[gl_InvocationID] * float(gl_PatchVerticesIn)")
        .replace("points[3]", "points[]")
        .replace("scaled[3]", f"scaled[{count}]")
        .replace("vertices = 3", f"vertices = {count}")
    )
    code = _rust(source)
    prefix = ", ".join(f"points[{i}]" for i in range(count))
    assert "points: [Vec4; 32]" in code
    assert f"[{prefix}][gl_InvocationID as usize]" in code
    assert "gl_PatchVerticesIn as f32" in code
    assembly = _assert_compiles(code, tmp_path, ("Inner", "Outer"))
    if assembly:
        assert _input_length(assembly, "TessellationControl", "Location 0") == 32


@pytest.mark.parametrize(
    "before, after",
    [
        ("points[]", "points[5]"),
        (
            "scaled[gl_InvocationID] =",
            "if (gl_InvocationID == 0) scaled[gl_InvocationID] =",
        ),
        (
            "scaled[gl_InvocationID] =",
            "if (gl_InvocationID > 0) { return; } scaled[gl_InvocationID] =",
        ),
        ("points[gl_InvocationID]", "points[gl_PatchVerticesIn - 1]"),
        ("points[gl_InvocationID]", "points[0]"),
    ],
)
def test_conditional_or_independently_sized_patch_access_is_unchanged(before, after):
    source = _stage("points[gl_InvocationID] * float(gl_PatchVerticesIn)").replace(
        "points[3]", "points[]"
    )
    assert before in source
    code = _rust(source.replace(before, after))
    assert "[points[0]," not in code
