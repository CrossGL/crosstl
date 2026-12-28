"""Complete tuple readback for glam's orthonormal bases and affine decompositions."""

from functools import lru_cache

import numpy as np
import pytest

from tools.coverage import execution, lowering, probes, runner
from tools.coverage.features import glam, rust
from tools.coverage.model import Result

BASIS = "Vec3::any_orthonormal_pair"
DECOMPOSE = "Mat4::to_scale_rotation_translation"


@pytest.fixture(scope="module")
def tuples():
    sources = {owner: f"impl {owner} {{\n}}\n" for owner in glam.SOURCES}
    sources["Mat4"] = """
impl Mat4 {
    pub fn to_scale_rotation_translation(&self) -> (Vec3, Quat, Vec3) { todo!() }
}
"""
    sources["Vec3"] = """
impl Vec3 {
    pub fn any_orthonormal_pair(self) -> (Self, Self) { todo!() }
}
"""
    methods = rust.parse({}, "pub trait Float {}", sources["Vec3"]) + glam.parse(
        sources
    )
    return {f.name: f for f in methods}


@pytest.mark.parametrize("name,shape", [(BASIS, (2, 3)), (DECOMPOSE, (3, 4))])
def test_both_sides_read_one_receiver_and_store_every_tuple_member(tuples, name, shape):
    feature = tuples[name]
    assert not feature.note and not feature.target
    assert feature.counterpart.result.shape == shape
    native, cgl = (probes.build(feature, language) for language in ("rust", "crossgl"))
    assert native.reads and native.reads == cgl.reads
    width = 3 if name == BASIS else 16
    for word in range(width):
        load = f"fin[i * {width} + {word}]"
        assert load in native.source and load in cgl.source
    if name == BASIS:
        assert "let (u, v) = n.any_orthonormal_pair();" in native.source
        assert "copysign(1.0, n.z)" in cgl.source
        outputs = ("u.extend(0.0)", "v.extend(0.0)")
    else:
        assert "let (s, q, t) = m.to_scale_rotation_translation();" in native.source
        assert "copysign(1.0, determinant(basis))" in cgl.source
        assert "mat3x4(vec4(scale, 0.0), q, vec4(m[3].xyz, 0.0))" in cgl.source
        outputs = ("s.extend(0.0)", "Vec4::from(q)", "t.extend(0.0)")
    for k, value in enumerate(outputs):
        assert f"outp[i * {len(outputs)} + {k}] = {value};" in native.source
        assert f"outp[i * {len(outputs)}u + {k}u] =" in cgl.source
        assert f"r[{k}]" in cgl.source
    for language in ("rust", "crossgl"):
        baseline = probes.build(feature, language, baseline=True).source
        assert feature.spelling not in baseline and "copysign" not in baseline
        assert baseline.count("outp[") == len(outputs)
    imported = runner.translate(native.source, native.suffix, "cgl", "rust")
    for translated in (
        runner.translate(imported, ".cgl", "rust", "cgl"),
        runner.translate(cgl.source, cgl.suffix, "rust", "cgl"),
    ):
        assert translated.count("outp[") == len(outputs)


def test_unit_normals_include_the_poles_and_both_signs_of_zero(tuples):
    data = execution.probe_inputs(tuples[BASIS], "fin")
    normals = data.reshape(execution.THREADS, 3)
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-7)
    np.testing.assert_array_equal(normals[:2], [[0, 0, 1], [0, 0, -1]])
    np.testing.assert_array_equal(normals[2:4], [[1, 0, 0], [1, 0, 0]])
    assert np.signbit(normals[2:4, 2]).tolist() == [False, True]


def test_decomposition_inputs_are_invertible_affine_transforms_without_shear(tuples):
    data = execution.probe_inputs(tuples[DECOMPOSE], "fin")
    columns = data.reshape(execution.THREADS, 4, 4)
    np.testing.assert_array_equal(columns[0], np.eye(4))
    assert np.any(columns[1:, 3, :3] != 0)
    det = np.linalg.det(columns)
    assert np.all(det != 0) and det.min() < 0 < det.max()
    for matrix in columns:
        np.testing.assert_array_equal(matrix[:, 3], [0, 0, 0, 1])
        basis = matrix[:3, :3]
        axes = basis / np.linalg.norm(basis, axis=1)[:, None]
        np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=3e-7)


@pytest.mark.parametrize("name,columns", [(BASIS, 2), (DECOMPOSE, 3)])
def test_each_member_changes_the_observed_device_result(
    tuples, name, columns, monkeypatch
):
    if not lowering.can_lower("rust"):
        pytest.skip("rust-gpu or spirv-dis is not installed")
    feature = tuples[name]
    native = probes.build(feature, "rust").source
    source = probes.build(feature, "crossgl")

    def result(text):
        translated = runner.translate(text, source.suffix, "rust", "cgl")
        return Result(feature, "output", "supported", sources=(native, translated))

    # Compile the shared reference once. Each mutation replaces just one column.
    monkeypatch.setattr(execution, "as_spirv", lru_cache(None)(execution.as_spirv))
    cases = [result(source.source)]
    for k in range(columns):
        swapped = source.source.replace(f"r[{k}]", f"r[{(k + 1) % columns}]")
        cases.append(result(swapped))
    (correct, *mutations), used = execution.run(cases, workers=1)
    if not used:
        pytest.skip("no Vulkan runtime")
    assert (correct.outcome, correct.runtime) == ("supported", used[0])
    for mutation in mutations:
        assert (mutation.outcome, mutation.runtime) == ("wrong", used[0])
        assert execution.found(mutation.detail)
