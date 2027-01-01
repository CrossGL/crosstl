"""Rust structures with constant parameters, array values with a named length, ``Index``, and iterators over rows."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tools.coverage import validators

TARGETS = ("vulkan", "directx", "opengl")
KERNEL = """#![no_std]
use spirv_std::{{spirv, glam::*}};
use core::ops::{{Index, IndexMut}};
{items}
#[spirv(compute(threads(1)))]
pub fn k(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] o: &mut [f32]) {{
{body}
}}
"""
GRID = """
const N: usize = 2;
#[derive(Clone, Copy)]
struct Grid<const W: usize, T> { cells: [[T; W]; N] }
impl<const W: usize, T: Copy> Grid<W, T> {
    const AREA: usize = W * N;
    pub const fn new(x: T) -> Self { Self { cells: [[x; W]; N] } }
    fn width(&self) -> usize { W }
    fn set(&mut self, r: usize, c: usize, v: T) { self.cells[r][c] = v; }
    fn at(&self, r: usize, c: usize) -> T { self.cells[r][c] }
}
impl Default for Grid<4, f32> { fn default() -> Self { Grid::<4, f32>::new(0.25) } }
fn corner(g: &Grid<3, f32>) -> f32 { g.at(1, 2) }
fn made(v: f32) -> Grid<3, f32> { let mut g = Grid::new(v); g.set(0, 0, 9.0); g }
"""
INDEX = """
#[derive(Clone, Copy)] struct Table { c: [[f32; 3]; 2] }
impl Index<(usize, usize)> for Table {
    type Output = f32;
    fn index(&self, (r, c): (usize, usize)) -> &f32 { &self.c[r][c] }
}
impl IndexMut<(usize, usize)> for Table {
    fn index_mut(&mut self, (r, c): (usize, usize)) -> &mut f32 { &mut self.c[r][c] }
}
#[derive(Clone, Copy)] struct Line { v: [f32; 4] }
impl Index<usize> for Line { type Output = f32; fn index(&self, i: usize) -> &f32 { &self.v[i] } }
impl IndexMut<usize> for Line { fn index_mut(&mut self, i: usize) -> &mut f32 { &mut self.v[i] } }
"""


def _values(tmp_path, items, body, target, data):
    source = KERNEL.format(items=items, body=body)
    (values,) = kernel_values(tmp_path, source, target, [("f", data)], 1, suffix=".rs")
    return values


@pytest.mark.parametrize("target", TARGETS)
def test_each_use_of_a_structure_has_its_own_arguments(tmp_path, target):
    body = """
    let mut g = Grid::<3, f32>::new(o[0]);
    g.set(1, 2, o[1]);
    let h: Grid<{ N }, u32> = Grid { cells: [[1, 2], [3, 4]] };
    let d = Grid::<4, f32>::default();
    o[2] = corner(&g) + g.at(0, 1);
    o[3] = (h.at(1, 0) + h.width() as u32) as f32 + d.at(0, 3);
    o[4] = (Grid::<4, f32>::AREA + g.width()) as f32;
    let m = made(o[0]);
    o[5] = m.at(0, 0) + m.at(1, 1);
"""
    values = _values(tmp_path, GRID, body, target, [2, 5, 0, 0, 0, 0])
    assert values == [2, 5, 7, 5.25, 11, 11]


def test_spirv_grid_literals_have_the_declared_element_type(tmp_path):
    # A driver may execute the signed cells as unsigned and return the right
    # bits even though the array does not match the structure's member type.
    source = tmp_path / "grid.rs"
    body = """
    let g = Grid::<2, u32> { cells: [[1, 2], [3, 4]] };
    o[0] = g.at(1, 0) as f32;
    """
    source.write_text(KERNEL.format(items=GRID, body=body))
    code = crosstl.translate(str(source), backend="vulkan", format_output=False)
    if not validators.available("spirv"):
        pytest.skip("needs spirv-as and spirv-val")
    verdict = validators.validate("spirv", code)
    assert verdict.accepted, verdict.log


@pytest.mark.parametrize("target", TARGETS)
def test_an_index_operator_reads_and_writes_its_place(tmp_path, target):
    body = """
    let mut m = Table { c: [[0.0; 3]; 2] };
    let mut l = Line { v: [1.0; 4] };
    l[2] = o[0];
    l[1] += 2.0;
    m[(1, 2)] = l[2];
    m[(0, 1)] += l[1];
    o[1] = m[(1, 2)];
    o[2] = m[(0, 1)] + l[0];
"""
    assert _values(tmp_path, INDEX, body, target, [7, 0, 0]) == [7, 7, 4]


# DXC's SPIR-V output, which these values would come from, is invalid for such nested arrays.
@pytest.mark.parametrize("target", ("vulkan", "opengl"))
def test_iterators_over_the_rows_of_an_array(tmp_path, target):
    body = """
    let g = [[o[0], 5.0, -1.0], [2.0, o[1], 3.0]];
    let peak = g.iter().flatten().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = g.iter().flatten().filter(|x| **x > 0.0).map(|x| x * 2.0).sum();
    let count = g.iter().flatten().count();
    let any = g.iter().flatten().any(|x| *x > 6.0);
    let mut last = 0.0;
    for x in g.iter().flatten() { if *x < 0.0 { continue; } last = *x; }
    o[2] = peak; o[3] = sum; o[4] = count as f32; o[5] = if any { 1.0 } else { 0.0 }; o[6] = last;
"""
    values = _values(tmp_path, "", body, target, [4, 8, 0, 0, 0, 0, 0])
    assert values == [4, 8, 8, 44, 6, 1, 3]


@pytest.mark.parametrize("target", TARGETS)
def test_a_named_length_repeats_the_value(tmp_path, target):
    items = """
const N: usize = 2;
const M: usize = N + 1;
struct Rows { g: [[f32; N + 2]; M] }
fn last<const K: usize>(x: [f32; K]) -> f32 { let z = [1.5; K]; z[K - 1] + x[0] }
"""
    body = """
    const L: usize = 4;
    let rows = [[o[0]; M]; N];
    let z = [o[1]; L];
    o[2] = rows[1][2] + z[3];
    o[3] = last([1.0, 2.0, 3.0]);
    let inferred = Rows { g: [[o[0]; _]; _] };
    let twos: [f32; 3] = [2.0; _];
    o[4] = inferred.g[2][3] + twos[2];
"""
    values = _values(tmp_path, items, body, target, [2, 5, 0, 0, 0])
    assert values == [2, 5, 7, 2.5, 4]


def test_a_search_over_rows_does_not_leave_only_the_row(tmp_path):
    path = tmp_path / "kernel.rs"
    path.write_text(
        KERNEL.format(
            items="",
            body="    let g = [[o[0], 1.0], [2.0, 3.0]];\n"
            "    for x in g.iter().flatten() { if *x > 1.0 { o[0] = *x; break; } }",
        )
    )
    with pytest.raises(Exception, match="flatten"):
        crosstl.translate(str(path), backend="cuda", format_output=False)
