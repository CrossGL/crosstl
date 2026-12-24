"""Rust input writes the glam functions that CrossGL has no expression for as CrossGL functions.

``glam_values.json`` holds what glam 0.34.1 itself computes, built with rustc for the host, for the expressions and the
operands of :data:`OPERANDS`. Each row is the Rust type, the expression and its components, an integer's as its bits.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from crosstl.backend.import_refusals import RustImportRefused
from crosstl.backend.Rust.glam_functions import euler_function, glam_functions
from tests.conformance.runtimes import provision
from tests.test_backend.test_rust.test_rust_input_exact_semantics import float_kernel
from tests.test_backend.test_rust.test_rust_input_round_trip import (
    round_trip,
    translate,
)
from tools.coverage import execution, lowering

VALUES = json.loads(Path(__file__).with_name("glam_values.json").read_text())
INPUTS = (0.7, -1.3, 0.45, 2.1, -0.6, 0.9, 1.7, -0.25, 0.33, -2.2, 0.8)
OPERANDS = """
    let a2 = Vec2::new(fin[0], fin[1]);
    let b2 = Vec2::new(fin[2], fin[3]);
    let c2 = Vec2::new(fin[4], fin[5]);
    let a3 = Vec3::new(fin[0], fin[1], fin[2]);
    let b3 = Vec3::new(fin[3], fin[4], fin[5]);
    let c3 = Vec3::new(fin[6], fin[7], fin[8]);
    let a4 = Vec4::new(fin[0], fin[1], fin[2], fin[3]);
    let b4 = Vec4::new(fin[4], fin[5], fin[6], fin[7]);
    let c4 = Vec4::new(fin[8], fin[9], fin[0], fin[1]);
    let s = fin[10];
    let q = Quat::from_xyzw(fin[0], fin[1], fin[2], fin[3]).normalize();
    let r = Quat::from_xyzw(fin[4], fin[1], fin[6], fin[7]).normalize();
    let m2 = Mat2::from_cols(a2, b2);
    let m3 = Mat3::from_cols(a3, b3, c3);
    let m4 = Mat4::from_cols(a4, b4, c4, Vec4::new(fin[4], fin[2], fin[9], fin[6]));
    let i = IVec3::new((fin[0] * 100.0) as i32, (fin[1] * 90.0) as i32, (fin[2] * 77.0) as i32);
"""
BATCH = 41
_INTEGERS = {"u32", "i32", "IVec3"}


def _components(kind, name):
    """The Rust expressions of the ``f32`` components of ``name``, an integer's by its bits."""
    if kind == "f32":
        return [name]
    if kind in {"u32", "i32"}:
        return [f"f32::from_bits({name} as u32)"]
    if kind == "IVec3":
        return [f"f32::from_bits({name}.{axis} as u32)" for axis in "xyz"]
    if kind.startswith("Mat"):
        axes = "xyzw"[: int(kind[3])]
        return [f"{name}.{column}_axis.{row}" for column in axes for row in axes]
    return [
        f"{name}.{axis}" for axis in "xyzw"[: 4 if kind == "Quat" else int(kind[3])]
    ]


def _program(rows):
    lines, count = [], 0
    for index, (kind, expression, _) in enumerate(rows):
        lines.append(f"    let e{index}: {kind} = {expression};")
        for component in _components(kind, f"e{index}"):
            lines.append(f"    outp[{count}] = {component};")
            count += 1
    return (
        f"""#![no_std]
use spirv_std::glam::*;
use spirv_std::num_traits::Float;
use spirv_std::spirv;
#[spirv(compute(threads(1)))]
pub fn main_cs(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] fin: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] outp: &mut [f32],
) {{{OPERANDS}""" + "\n".join(lines) + "\n}\n",
        count,
    )


def _vulkan_runtime():
    for runtime in ("vulkan-lavapipe", "vulkan-moltenvk"):
        provisioned = provision(runtime)
        if provisioned.available and provisioned.mode == "host":
            env = dict(provisioned.env)
            if env.get("CROSSTL_CONFORMANCE_VKRUN"):
                return env
    return None


def _run(tmp_path, env, assembly, count):
    source, binary = tmp_path / "out.spvasm", tmp_path / "out.spv"
    source.write_text(assembly)
    subprocess.run(["spirv-as", str(source), "-o", str(binary)], check=True)
    given, computed = tmp_path / "in.bin", tmp_path / "out.bin"
    given.write_bytes(struct.pack(f"<{len(INPUTS)}f", *INPUTS))
    computed.write_bytes(bytes(4 * count))
    entry = re.search(r'OpEntryPoint GLCompute %\S+ "([^"]+)"', assembly).group(1)
    command = [env["CROSSTL_CONFORMANCE_VKRUN"], str(binary), entry, "1", "1", "1"]
    command += [f"0:inout:{given}", f"1:inout:{computed}"]
    ran = subprocess.run(command, capture_output=True, text=True, env=env)
    assert ran.returncode == 0, ran.stderr
    return struct.unpack(f"<{count}I", computed.read_bytes())


def _agrees(kind, words, expected):
    if kind in _INTEGERS:
        return list(words) == expected
    values = struct.unpack(f"<{len(words)}f", struct.pack(f"<{len(words)}I", *words))
    expected = [float(value) for value in expected]
    limit = 1e-6 + 2e-5 * max((abs(x) for x in expected if math.isfinite(x)), default=0)
    return all(
        x == y or (math.isnan(x) and math.isnan(y)) or abs(x - y) <= limit
        for x, y in zip(values, expected)
    )


@pytest.mark.parametrize("start", range(0, len(VALUES), BATCH))
def test_a_translation_computes_what_glam_computes(tmp_path, start):
    rows = VALUES[start : start + BATCH]
    program, count = _program(rows)
    glsl = translate(program, "opengl")
    if not shutil.which("spirv-as") or not lowering.can_lower("glsl"):
        pytest.skip("glslang or spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    words = _run(tmp_path, env, execution.as_spirv("glsl", glsl), count)
    different, position = [], 0
    for kind, expression, expected in rows:
        part = words[position : position + len(expected)]
        position += len(expected)
        if not _agrees(kind, part, expected):
            different.append((expression, part, expected))
    assert not different


def test_a_program_gets_each_function_it_needs_once_and_after_its_callees(tmp_path):
    source = float_kernel("""    let v = Vec3::new(fin[i], fin[i + 1], fin[i + 2]);
    let n = v.rotate_towards(Vec3::Y, 0.1) + v.rotate_towards(Vec3::Z, 0.2);
    outp[i] = n.angle_between(v);""")
    crossgl, rust = round_trip(source, tmp_path)
    names = re.findall(r"^    \w+ (glam_\w+)\(", crossgl, re.MULTILINE)
    assert len(names) == len(set(names))
    for position, name in enumerate(names):
        function = glam_functions()[name.removeprefix("glam_")]
        assert {f"glam_{called}" for called in function.calls} & set(names) <= set(
            names[:position]
        )
    assert crossgl.index("glam_float_acos_approx(float") < crossgl.index(
        "compute probe"
    )
    assert "glam_vec3_rotate_towards(v, vec3(0.0, 1.0, 0.0), 0.1)" in crossgl
    assert "fn glam_vec3_rotate_towards" in rust


def test_a_quaternion_multiplies_as_a_rotation(tmp_path):
    source = float_kernel(
        """    let q = Quat::from_rotation_x(fin[i]);
    let mut p = Pose { turn: q * q, at: Vec3::X };
    p.turn *= q;
    outp[i] = (p.turn * p.at).x + (p.turn * 2.0).w + (p.turn + q).y;""",
        "struct Pose { turn: Quat, at: Vec3 }\n",
    )
    crossgl, _ = round_trip(source, tmp_path)
    assert "vec4 turn;" in crossgl
    assert "p.turn = glam_quat_mul_quat(p.turn, q);" in crossgl
    assert "glam_quat_mul_vec3(p.turn, p.at)" in crossgl
    assert "(p.turn * 2.0)" in crossgl and "(p.turn + q)" in crossgl


def test_a_structure_named_like_a_glam_type_is_the_programs_own(tmp_path):
    source = float_kernel(
        """    let q = Quat { x: fin[i], w: 1.0 };
    outp[i] = q.inverse().x;""",
        """#[derive(Clone, Copy)]
struct Quat { x: f32, w: f32 }
impl Quat { fn inverse(self) -> Quat { Quat { x: -self.x, w: self.w } } }
""",
    )
    crossgl, _ = round_trip(source, tmp_path)
    assert "struct Quat" in crossgl
    assert "glam_" not in crossgl


def test_arrays_and_slices_are_read_element_by_element(tmp_path):
    source = float_kernel("""    let v = Vec3::from_slice(&fin[i..i + 3]);
    let w = Vec2::from_array([fin[i], 2.0]);
    let m = Mat2::from_cols_array_2d(&[[1.0, 2.0], [3.0, fin[i]]]);
    let e = m.to_cols_array();
    outp[i] = v.z + w.y + e[2] + m.to_cols_array_2d()[1][0];""")
    crossgl, _ = round_trip(source, tmp_path)
    assert "vec3 v = vec3(fin[i], fin[(i + 1)], fin[(i + 2)]);" in crossgl
    assert "vec2(fin[i], 2.0)" in crossgl
    assert "mat2(1.0, 2.0, 3.0, fin[i])" in crossgl
    assert "{m[0][0], m[0][1], m[1][0], m[1][1]}" in crossgl


def test_an_array_with_side_effects_is_refused():
    with pytest.raises(RustImportRefused, match="from_array"):
        translate(
            float_kernel(
                "    outp[i] = Vec2::from_array(pair(fin[i])).x;",
                "fn pair(a: f32) -> [f32; 2] { [a, a] }\n",
            ),
            "cgl",
        )


def test_signum_is_one_at_zero(tmp_path):
    source = float_kernel("""    let v = Vec2::new(fin[i], 0.0);
    let k = iin[i];
    outp[i] = fin[i].signum() + v.signum().y + k.signum() as f32;""")
    crossgl, _ = round_trip(source, tmp_path)
    assert "glam_float_signum(fin[i])" in crossgl
    assert "glam_vec2_signum(v).y" in crossgl
    assert "sign(k)" in crossgl


def test_double_functions_leave_out_what_crossgl_has_for_float_only():
    functions = glam_functions()
    assert "dvec3_project_onto" in functions and "dquat_mul_vec3" in functions
    assert "vec3_rotate_x" in functions and "dvec3_rotate_x" not in functions
    for function in functions.values():
        assert not any(
            called.startswith("d") and "_" in called and called not in functions
            for called in function.calls
        )


def test_euler_orders_are_the_ones_glam_names():
    assert euler_function("quat", "XYZ") is not None
    assert euler_function("mat4", "ZXZEx") is not None
    assert euler_function("quat", "XXY") is None
    assert euler_function("vec3", "XYZ") is None
