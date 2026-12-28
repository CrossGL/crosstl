"""A reference to a glam column must continue to name the chosen matrix element."""

import pytest

from crosstl.backend.import_refusals import RustImportRefused
from tests.kernel_value_helpers import kernel_values, run_code
from tests.test_backend.test_rust.test_rust_input_exact_semantics import float_kernel
from tests.test_backend.test_rust.test_rust_input_round_trip import translate


def matrix_kernel():
    # One invocation per workgroup. Workgroup storage lets Vulkan select a mutable column pointer.
    source = float_kernel("""    *matrix = Mat4::IDENTITY;
    let crosstl_ref_index1 = fin[i];
    let mut k = (iin[i] & 3) as usize;
    let col = matrix.col_mut(k);
    k = (k + 1) % 4;
    let moved = col;
    *moved = Vec4::splat(crosstl_ref_index1);
    moved.y += k as f32;
    outp[i * 4 + 0] = matrix.x_axis.y;
    outp[i * 4 + 1] = matrix.y_axis.y;
    outp[i * 4 + 2] = matrix.z_axis.y;
    outp[i * 4 + 3] = matrix.w_axis.y;""")
    return source.replace(
        ") {\n    let i", "    #[spirv(workgroup)] matrix: &mut Mat4,\n) {\n    let i"
    )


@pytest.mark.parametrize("target", ["native", "rust", "vulkan"])
def test_moved_column_reference_writes_the_original_matrix(tmp_path, target):
    values = [13.0, -4.0, 5.0, 9.0]
    indices = [3, 0, 2, 1]
    buffers = [("f", values), ("i", indices), ("f", [-100.0] * 16)]
    if target == "native":
        _, _, output = run_code(tmp_path, "rust", matrix_kernel(), buffers, 4)
    else:
        _, _, output = kernel_values(
            tmp_path, matrix_kernel(), target, buffers, 4, suffix=".rs"
        )
    expected = []
    for v, k in zip(values, indices):
        row = [0.0, 1.0, 0.0, 0.0]
        row[k] = v + (k + 1) % 4
        expected.extend(row)
    assert list(output) == expected


def test_moved_reference_keeps_a_distinct_index_before_k_changes():
    crossgl = translate(matrix_kernel(), "cgl")
    selection = "let crosstl_ref_index1_ = k;"
    assert crossgl.index(selection) < crossgl.index("k = ((k + 1) % 4);")
    assert "matrix[crosstl_ref_index1_] = vec4(crosstl_ref_index1);" in crossgl
    assert "matrix[crosstl_ref_index1_].y += float(k);" in crossgl


def test_column_reference_copies_each_index_once():
    source = float_kernel("""    let mut m = [Mat4::IDENTITY; 2];
    let mut n = (iin[i] & 1) as usize;
    let column = m[n].col_mut(n + 1);
    n += 1;
    *column = Vec4::splat(fin[i]);
    outp[i] = m[0].y_axis.x + m[1].z_axis.x;""")
    crossgl = translate(source, "cgl")
    assert "let crosstl_ref_index1 = n;" in crossgl
    assert crossgl.count("let crosstl_ref_index2 = (n + 1);") == 1
    assert "m[crosstl_ref_index1][crosstl_ref_index2] = vec4(fin[i]);" in crossgl


def test_user_defined_col_mut_is_not_a_matrix_borrow():
    source = float_kernel(
        """    let mut grid = Grid { x: fin[i] };
    let value = grid.col_mut(1);
    outp[i] = value;""",
        items="""struct Grid { x: f32 }
impl Grid {
    fn col_mut(&mut self, k: usize) -> f32 { self.x + k as f32 }
}
""",
    )
    assert "Grid_col_mut(grid, 1)" in translate(source, "cgl")


def test_dereferencing_copies_the_value_and_a_shadow_can_be_assigned():
    source = float_kernel("""    let mut m = Mat2::IDENTITY;
    let column = m.col_mut(1);
    let copy = *column;
    *column = Vec2::splat(fin[i]);
    let mut column = copy;
    column = Vec2::ZERO;
    outp[i] = copy.y + column.y + m.y_axis.y;""")
    crossgl = translate(source, "cgl")
    assert "copy = m[1];" in crossgl
    assert "m[1] = vec2(fin[i]);" in crossgl
    assert crossgl.count("m[1] =") == 1


def test_rebinding_a_reference_is_not_a_write_through_it():
    source = float_kernel("""    let mut matrix = Mat4::IDENTITY;
    let mut column = matrix.col_mut(0);
    column = matrix.col_mut(1);
    column.x = fin[i];
    outp[i] = matrix.y_axis.x;""")
    with pytest.raises(RustImportRefused, match="rebinding the mutable reference"):
        translate(source, "cgl")
