"""Complete Euler rotations and the axis-angle tuple in Rust coverage."""

from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import execution, lowering, probes, runner, rustgpu, semantic
from tools.coverage.features import glam


@pytest.fixture(scope="module")
def rotations():
    sources = {owner: f"impl {owner} {{\n}}\n" for owner in glam.SOURCES}
    for owner in ("Mat4", "Quat"):
        extra = (
            "pub fn to_axis_angle(self) -> (Vec3, f32) { todo!() }"
            if owner == "Quat"
            else ""
        )
        sources[owner] = f"""
impl {owner} {{
    pub fn from_euler(order: EulerRot, a: f32, b: f32, c: f32) -> Self {{ todo!() }}
    pub fn to_euler(self, order: EulerRot) -> (f32, f32, f32) {{ todo!() }}
    {extra}
}}
"""
    return {f.name: f for f in glam.parse(sources)}


@pytest.mark.parametrize(
    "name", ("Mat4::from_euler", "Quat::from_euler", "Quat::to_axis_angle")
)
def test_rotation_probes_store_every_result_word(rotations, name):
    feature = rotations[name]
    native = probes.build(feature, "rust")
    cgl = probes.build(feature, "crossgl")
    assert native.reads and native.reads == cgl.reads
    assert "outp: &mut [Vec4]" in native.source
    if name.endswith("from_euler"):
        assert f"{name}(EulerRot::XYZ, fin[i], fin[i + 1], fin[i + 2])" in native.source
        assert "vec3 c = cos(angles);" in cgl.source
        assert "vec3 s = sin(angles);" in cgl.source
        if name.startswith("Mat4"):
            for k, axis in enumerate("xyzw"):
                assert f"outp[i * 4 + {k}] = r.{axis}_axis;" in native.source
                assert f"outp[i * 4u + {k}u] = r[{k}];" in cgl.source
        else:
            assert "outp[i] = Vec4::from(Quat::from_euler(" in native.source
            assert "vec3(fin[i], -fin[i + 1], fin[i + 2]) * 0.5" in cgl.source
    else:
        assert (
            "let (axis, angle) = Quat::from_vec4(q).to_axis_angle();" in native.source
        )
        assert "outp[i] = axis.extend(angle);" in native.source
        assert "2.0 * atan(len, q.w)" in cgl.source
    for language in ("rust", "crossgl"):
        baseline = probes.build(feature, language, baseline=True)
        assert (
            "EulerRot" not in baseline.source and "to_axis_angle" not in baseline.source
        )
        assert "sin(" not in baseline.source and "atan(" not in baseline.source
        assert "fin[" in baseline.source
    translated = runner.translate(cgl.source, cgl.suffix, "rust", "cgl")
    assert "outp:" in translated and "outp[" in translated


@pytest.mark.parametrize(
    "name, params, start, width",
    (
        ("from_axis_angle", "axis: Vec3, angle: f32", 0, 3),
        ("from_quat", "rotation: Quat", 0, 4),
        ("from_rotation_translation", "rotation: Quat, translation: Vec3", 0, 4),
        (
            "from_scale_rotation_translation",
            "scale: Vec3, rotation: Quat, translation: Vec3",
            3,
            4,
        ),
    ),
)
def test_every_lane_reads_a_unit_axis_or_quaternion(name, params, start, width):
    sources = {owner: f"impl {owner} {{\n}}\n" for owner in glam.SOURCES}
    sources["Mat4"] = f"""
impl Mat4 {{
    pub fn {name}({params}) -> Self {{ todo!() }}
}}
"""
    feature = next(f for f in glam.parse(sources) if f.name == f"Mat4::{name}")
    original = execution.inputs("fin")
    data = execution.probe_inputs(feature, "fin")
    bound = start + execution.THREADS + width - 1
    args = np.lib.stride_tricks.sliding_window_view(data[start:bound], width)
    assert args.shape == (execution.THREADS, width)
    np.testing.assert_allclose(np.linalg.norm(args, axis=1), 1, atol=1e-7)
    assert len(np.unique(args, axis=0)) >= 16
    np.testing.assert_array_equal(np.signbit(data), np.signbit(original))
    np.testing.assert_array_equal(data[:start], original[:start])
    np.testing.assert_array_equal(data[bound:], original[bound:])
    for other in (replace(feature, signature=None), replace(feature, group="vec4")):
        np.testing.assert_array_equal(execution.probe_inputs(other, "fin"), original)
    for dialect in ("rust", "crossgl"):
        source = probes.build(feature, dialect).source
        suffix = "" if dialect == "rust" else "u"
        for index in range(start, start + width):
            assert f"fin[i + {index}{suffix}]" in source


def test_rotation_inputs_cover_identity_quarter_turns_and_both_sides_of_the_cutoff(
    rotations,
):
    for name in ("Mat4::from_euler", "Quat::from_euler"):
        data = execution.probe_inputs(rotations[name], "fin")
        np.testing.assert_array_equal(data[:3], [0, 0, 0])
        assert data[3] == pytest.approx(np.pi / 2)
    q = execution.probe_inputs(rotations["Quat::to_axis_angle"], "fin").reshape(-1, 4)
    assert len(q) == execution.THREADS
    np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1, atol=1e-7)
    assert np.any(np.linalg.norm(q[:, :3], axis=1) < 1e-8)
    assert np.any(np.linalg.norm(q[:, :3], axis=1) > 1e-8)
    np.testing.assert_array_equal(q[5], -q[6])


@pytest.mark.parametrize("owner", ("Mat4", "Quat"))
def test_inverse_euler_rotation_preserves_the_three_angles(rotations, owner):
    feature = rotations[f"{owner}::to_euler"]
    assert feature.target == rustgpu.OPTIMIZED
    assert not rotations[f"{owner}::from_euler"].target
    assert not rotations["Quat::to_axis_angle"].target
    native, cgl = (probes.build(feature, language) for language in ("rust", "crossgl"))
    assert native.reads and native.reads == cgl.reads
    assert "let (x, y, z) = a.to_euler(EulerRot::XYZ);" in native.source
    assert "outp[i] = Vec4::new(x, y, z, 0.0);" in native.source
    assert "cy > 0.0000019073486328125" in cgl.source
    assert "regular ? -atan(m[1].x, m[0].x) : -0.0" in cgl.source
    for language in ("rust", "crossgl"):
        baseline = probes.build(feature, language, baseline=True).source
        assert "to_euler" not in baseline and "atan(" not in baseline
    assert "outp[i as usize]" in runner.translate(cgl.source, cgl.suffix, "rust", "cgl")


def test_euler_matrices_are_proper_rotations_with_singular_cases(rotations):
    data = execution.probe_inputs(rotations["Mat4::to_euler"], "fin")
    columns = data.reshape(execution.THREADS, 4, 4)
    for m in columns:
        np.testing.assert_allclose(m @ m.T, np.eye(4), atol=2e-7)
        assert np.linalg.det(m) == pytest.approx(1.0)
    np.testing.assert_allclose(columns[2:4, 2, 0], [1.0, -1.0], atol=2e-7)


def test_inverse_euler_profile_is_shared_with_the_semantic_baseline(
    rotations, monkeypatch
):
    profiles = []

    def lower(language, source, entry, stage, **options):
        profiles.append(options["rust_profile"])
        op = "OpFNegate" if "to_euler" in source else "OpLoad"
        return (
            f"%1 = OpFunction %void None %type\n%2 = {op} %float %x\nOpFunctionEnd",
            "",
        )

    monkeypatch.setattr(lowering, "can_lower", lambda language: True)
    monkeypatch.setattr(lowering, "lower", lower)
    assert semantic.lower(rotations["Quat::to_euler"]) == ("OpFNegate", "")
    assert profiles == [rustgpu.OPTIMIZED] * 2
