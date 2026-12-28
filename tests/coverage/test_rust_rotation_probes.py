"""Complete Euler rotations and the axis-angle tuple in Rust coverage."""

import numpy as np
import pytest

from tools.coverage import execution, probes, runner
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
