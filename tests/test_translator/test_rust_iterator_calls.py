"""Rust iterators with closures become loops that compute what the Rust compiler's code does."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

CONSUMERS = """
use spirv_std::glam::Vec3;
use spirv_std::spirv;
#[derive(Copy, Clone)]
struct P {
    x: f32,
    w: u32,
}
fn total(v: &[f32; 4]) -> f32 {
    v.iter().map(|x| x * 2.0).filter(|&y| y > 4.0).sum()
}
fn first(v: &[f32; 4], lo: f32) -> Option<f32> {
    let t = v.iter().copied().find(|x| (lo..9.0).contains(x))?;
    Some(t + 1.0)
}
#[spirv(compute(threads(1)))]
pub fn k(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] o: &mut [f32]) {
    let mut v = [1.0, 2.0, 3.0, 4.0];
    let ps = [P { x: 1.0, w: 2 }, P { x: 3.0, w: 4 }];
    o[0] = total(&v);
    o[1] = (0..4).fold(0.0, |a, i| a * 2.0 + v[i]);
    o[2] = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    o[3] = first(&v, 2.5).unwrap_or(9.0) + first(&v, 5.0).unwrap_or(0.5);
    o[4] = ps.iter().map(|p| p.w).sum::<u32>() as f32;
    o[5] = if ps.iter().any(|p| p.x > 2.0) && !v.iter().all(|x| *x > 1.0) {
        1.0
    } else {
        2.0
    };
    o[6] = v.iter().position(|&x| x == 3.0).map_or(-1.0, |i| i as f32);
    v.iter_mut().for_each(|x| *x += 1.0);
    o[7] = v.iter().zip(ps.iter()).map(|(a, p)| a * p.x).sum::<f32>();
    let c: Vec3 = (1..=3u32).map(|i| Vec3::splat(i as f32)).sum();
    o[8] = c.y;
    for (i, y) in v
        .iter()
        .enumerate()
        .filter(|(i, x)| *i > 1 || **x > 2.5)
        .map(|(i, x)| (i, x * 10.0))
    {
        if i == 2 {
            continue;
        }
        o[9] += y;
    }
    o[10] = (0..10).filter(|i| i % 3 == 0).count() as f32;
    o[11] = ps
        .iter()
        .enumerate()
        .find(|(_, p)| p.w == 4)
        .map(|(i, _)| i)
        .unwrap_or(7) as f32;
    o[12] = v
        .iter()
        .take_while(|x| **x < 4.5)
        .map(|x| x * 1.0)
        .product::<f32>();
}
"""
ORDERS = """
use spirv_std::spirv;
#[derive(Copy, Clone)]
struct P {
    x: f32,
    w: u32,
}
fn nearest(ps: &[P; 3], at: f32) -> usize {
    ps.iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (a.x - at).abs().partial_cmp(&(b.x - at).abs()).unwrap())
        .map(|(i, _)| i)
        .unwrap()
}
#[spirv(compute(threads(1)))]
pub fn k(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] o: &mut [f32]) {
    let v = [3.0f32, 1.0, 4.0, 1.0];
    let w = [7u32, 2, 9, 9];
    let ps = [P { x: 1.0, w: 2 }, P { x: 3.0, w: 4 }, P { x: 5.5, w: 4 }];
    o[0] = *w.iter().max().unwrap() as f32 + w.iter().copied().min().unwrap() as f32 * 10.0;
    o[1] = nearest(&ps, 4.0) as f32;
    o[2] = ps.iter().max_by_key(|p| p.w).unwrap().x;
    o[3] = v.iter().copied().reduce(|a, b| a.max(b)).unwrap_or(0.0)
        + v.iter().copied().reduce(f32::min).unwrap();
    o[4] = v.iter().copied().max_by(|a, b| a.total_cmp(b)).unwrap();
    o[5] = v[1..3].iter().sum::<f32>();
    let mut n = 0;
    while w.iter().any(|&x| x > n) {
        n += 3;
    }
    o[6] = n as f32;
    let table: [f32; 4] = core::array::from_fn(|i| i as f32 * 0.5);
    o[7] = table[3];
    o[8] = v
        .iter()
        .rev()
        .skip(1)
        .step_by(2)
        .map(|&x| x)
        .fold(0.0, |acc, x| acc * 10.0 + x);
    let sq = v.map(|x| x * x);
    o[9] = sq[2];
    o[10] = w
        .iter()
        .filter_map(|&x| if x > 5 { Some(x as f32) } else { None })
        .sum::<f32>();
    o[11] = v
        .iter()
        .map(|x| {
            let y = x + 1.0;
            if y > 3.0 {
                return 0.0;
            }
            y
        })
        .sum::<f32>();
    o[12] = v.contains(&4.0) as u32 as f32 + w.first().map_or(0, |x| *x) as f32;
}
"""
# Printed by the same functions, compiled with rustc 1.97.0 for the host.
EXPECTED = {
    "consumers": [14.0, 26.0, 4.0, 4.5, 6.0, 1.0, 2.0, 11.0, 6.0, 80.0, 4.0, 1.0, 24.0],
    "orders": [29.0, 1.0, 5.5, 5.0, 4.0, 5.0, 9.0, 1.5, 43.0, 16.0, 25.0, 4.0, 8.0],
}


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("name", EXPECTED)
def test_values_are_those_of_rustc(tmp_path, name, target):
    source = CONSUMERS if name == "consumers" else ORDERS
    buffers = [("f", [0.0] * 13)]
    values = kernel_values(tmp_path, source, target, buffers, 1, suffix=".rs")
    assert values[0] == EXPECTED[name]


@pytest.mark.parametrize("target", ("metal", "cuda", "hip", "opencl", "mojo"))
@pytest.mark.parametrize("source", (CONSUMERS, ORDERS), ids=EXPECTED)
def test_other_targets_take_the_loops(tmp_path, source, target):
    path = tmp_path / "iterators.rs"
    path.write_text(source, encoding="utf-8")
    written = crosstl.translate(str(path), backend=target, format_output=False)
    assert "lambda" not in written


def test_an_early_exit_leaves_the_loop(tmp_path):
    path = tmp_path / "any.rs"
    path.write_text(
        "fn f(v: &[f32; 4], k: f32) -> bool { v.iter().any(|x| *x > k) }",
        encoding="utf-8",
    )
    written = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert "break;" in written and "> k" in written
