"""glam's slice writes observe the receiver before mutating the destination."""

import pytest

from crosstl.backend.import_refusals import RustImportRefused
from tests.kernel_value_helpers import kernel_values, run_code
from tests.test_backend.test_rust.test_rust_input_round_trip import kernel, translate


def shader(body):
    return kernel("", "    if i != 0 { return; }\n" + body).replace(
        "iin: &[i32]", "fin: &[f32]"
    )


@pytest.mark.parametrize("target", ["native", "rust", "vulkan"])
@pytest.mark.parametrize("count", [4, 16])
def test_slice_writes_match_glam_and_keep_the_tail(tmp_path, count, target):
    columns = [
        f"Vec4::new(fin[{i}], fin[{i + 1}], fin[{i + 2}], fin[{i + 3}])"
        for i in range(0, count, 4)
    ]
    if count == 4:
        source = shader(f"    Quat::from_vec4({columns[0]}).write_to_slice(outp);")
    else:
        source = shader(
            f"    Mat4::from_cols({', '.join(columns)}).write_cols_to_slice(outp);"
        )
    data = [float(i - 7) for i in range(count)]
    buffers = [("f", data), ("f", [123.0] * (count + 2))]
    if target == "native":
        _, output = run_code(tmp_path, "rust", source, buffers, 2)
    else:
        _, output = kernel_values(tmp_path, source, target, buffers, 2, suffix=".rs")
    assert list(output) == [*data, 123.0, 123.0]


def test_slice_writes_evaluate_once_before_overwriting_the_input():
    source = shader("    Vec3::new(outp[2], outp[1], outp[0]).write_to_slice(outp);")
    crossgl = translate(source, "cgl")
    assert crossgl.count("vec3(outp[2], outp[1], outp[0])") == 1
    assert crossgl.index("vec3(outp[2]") < crossgl.index("outp[0] = ")
    assert "outp[2] = _rust_slice_value.z;" in crossgl


def test_fixed_array_and_temporary_name_collision(tmp_path):
    source = shader("""
    let _rust_slice_value = Vec3::new(fin[1], fin[0], fin[2]);
    let mut scratch: [f32; 4] = [23.0; 4];
    _rust_slice_value.write_to_slice(&mut scratch);
    outp[0] = scratch[0];
    outp[1] = scratch[1];
    outp[2] = scratch[2];
    outp[3] = scratch[3];
    """)
    buffers = [("f", [3.0, 5.0, 7.0]), ("f", [0.0] * 4)]
    _, output = kernel_values(tmp_path, source, "rust", buffers, 1, suffix=".rs")
    assert list(output) == [5.0, 3.0, 7.0, 23.0]


@pytest.mark.parametrize(
    "destination",
    ["fin", "&mut [0.0; 3]", "&mut short_slice"],
)
def test_refuse_unwritable_or_short_slice(destination):
    source = shader(
        "    let mut short_slice: [f32; 2] = [0.0; 2];\n"
        f"    Vec3::new(1.0, 2.0, 3.0).write_to_slice({destination});"
    )
    with pytest.raises(RustImportRefused, match="write_to_slice"):
        translate(source, "cgl")
