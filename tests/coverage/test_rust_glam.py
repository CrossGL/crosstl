"""glam's types besides Vec3 and spirv_std::float's packing functions in the Rust feature list."""

import pytest

from tools.coverage import glam_arrays, probes, rustgpu, validators
from tools.coverage.features import glam, rust
from tools.coverage.model import Param, Signature, Type

VEC3 = """
impl Vec3 {
    pub fn dot(self, rhs: Self) -> f32 {
        0.0
    }
}
"""
VEC2 = """
impl Vec2 {
    pub fn dot(self, rhs: Self) -> f32 {
        0.0
    }

    pub fn perp(self) -> Self {
        self
    }

    pub fn perp_dot(self, rhs: Self) -> f32 {
        0.0
    }
}
"""
IVEC3 = """
impl IVec3 {
    pub fn dot(self, rhs: Self) -> i32 {
        0
    }

    pub fn perp(self) -> Self {
        self
    }

    pub const fn wrapping_add(self, rhs: Self) -> Self {
        self
    }

    pub const fn checked_add(self, rhs: Self) -> Option<Self> {
        None
    }
}
"""
MAT4 = """
impl Mat4 {
    pub const fn from_cols_array(m: &[f32; 16]) -> Self {
        Self::ZERO
    }

    pub const fn from_cols_array_2d(m: &[[f32; 4]; 4]) -> Self {
        Self::ZERO
    }

    pub const fn to_cols_array(&self) -> [f32; 16] {
        [0.0; 16]
    }

    pub const fn to_rows_array(&self) -> [f32; 16] {
        [0.0; 16]
    }

    pub const fn to_cols_array_2d(&self) -> [[f32; 4]; 4] {
        [[0.0; 4]; 4]
    }

    pub fn col(&self, index: usize) -> Vec4 {
        self.x_axis
    }

    pub fn col_mut(&mut self, index: usize) -> &mut Vec4 {
        &mut self.x_axis
    }

    pub fn write_cols_to_slice(&self, slice: &mut [f32]) {
        slice[0] = self.x_axis.x;
    }

    pub const fn from_cols_slice(slice: &[f32]) -> Self {
        Self::ZERO
    }

    pub fn from_quat(rotation: Quat) -> Self {
        Self::ZERO
    }

    pub fn mul_mat4(&self, rhs: &Self) -> Self {
        *self
    }

    pub fn transpose(&self) -> Self {
        *self
    }

    pub fn try_inverse(&self) -> Option<Self> {
        None
    }

    pub fn to_euler(&self, order: EulerRot) -> (f32, f32, f32) {
        (0.0, 0.0, 0.0)
    }
}
"""
MAT3 = """
impl Mat3 {
    pub fn from_mat4(m: Mat4) -> Self {
        Self::ZERO
    }

    pub fn mul_mat3(&self, rhs: &Self) -> Self {
        *self
    }

    pub fn mul_vec3a(&self, rhs: Vec3A) -> Vec3A {
        rhs
    }
}
"""
QUAT = """
impl Quat {
    pub fn mul_vec3(self, rhs: Vec3) -> Vec3 {
        rhs
    }

    pub fn slerp(self, end: Self, s: f32) -> Self {
        self
    }

    pub fn as_dquat(self) -> DQuat {
        DQuat::IDENTITY
    }

    pub fn from_affine3(a: &crate::Affine3) -> Self {
        Self::IDENTITY
    }

    pub fn from_affine3a(a: &crate::Affine3A) -> Self {
        Self::IDENTITY
    }

    pub fn to_array(self) -> [f32; 4] {
        [self.x, self.y, self.z, self.w]
    }

    pub fn write_to_slice(self, slice: &mut [f32]) {
        slice[0] = self.x;
    }
}
"""
PACKING = """
#[cfg(target_arch = "spirv")]
impl f32 {
    pub fn powi(self, n: i32) -> f32 {
        intrinsics::powif32(self, n)
    }
}

#[spirv_std_macros::gpu_only]
pub fn vec2_to_f16x2(vec: Vec2) -> u32 {
    0
}

#[spirv_std_macros::gpu_only]
pub fn f32_to_f16(float: f32) -> u32 {
    vec2_to_f16x2(crate::glam::Vec2::new(float, 0.))
}
"""
FLOAT4 = Type("float", (4,))
MAT4_TYPE = Type("float", (4, 4))


def parse(**texts):
    sources = {name: f"impl {name} {{\n}}\n" for name in glam.SOURCES}
    sources.update(Vec3=VEC3, Vec2=VEC2, IVec3=IVEC3, Mat4=MAT4, Mat3=MAT3, Quat=QUAT)
    sources.update(texts)
    return {f.name: f for f in glam.parse(sources, frozenset({"dot"}))}


def test_glam_counts_a_method_once_in_each_family():
    features = parse()
    # Vec3's methods are rust.parse's, and later vectors take a method only when no earlier one has it.
    assert "Vec3::dot" not in features
    assert "Vec2::dot" not in features and "IVec3::dot" not in features
    assert "Vec2::perp" in features and "IVec3::perp" not in features
    assert features["IVec3::wrapping_add"].group == "ivec3"
    # Families are separate: Mat3::mul_mat3 is not Mat4::mul_mat4.
    assert {"Mat4::mul_mat4", "Mat3::mul_mat3", "Mat3::from_mat4"} <= set(features)


def test_glam_sources_are_pinned_for_every_type():
    from tools.coverage import upstream

    for key in glam.SOURCES.values():
        source = upstream.SOURCES[key]
        assert source.repository == "bitshifter/glam-rs"
        assert source.commit == upstream.SOURCES["rust-vec3"].commit
        assert len(source.sha256) == 64


def test_glam_methods_take_crossgl_spellings_or_say_why_not():
    features = parse()
    assert features["Vec2::perp"].crossgl == "vec2(-{0}.y, {0}.x)"
    assert features["IVec3::wrapping_add"].crossgl == "({0} + {1})"
    checked = features["IVec3::checked_add"]
    assert checked.signature.result == Type.other("Option<IVec3>")
    assert checked.counterpart.result == Type("int", (4,))
    assert "int64_t" in checked.crossgl
    # slerp is written with glam's own operations, its approximate arc cosine among them.
    slerp = features["Quat::slerp"]
    assert "0.99999988" in slerp.crossgl and "-0.0012624911" in slerp.crossgl
    assert "sin(" in probes.build(slerp, "crossgl").source
    euler = features["Mat4::to_euler"]
    assert euler.counterpart.params == (Param(MAT4_TYPE),)
    assert "regular ? -atan(m[2].y, m[2].z)" in probes.build(euler, "crossgl").source


def test_glam_setters_preserve_the_full_mutated_value():
    features = parse(
        BVec3="""impl BVec3 {
    pub fn set(&mut self, index: usize, value: bool) {
    }
}
""",
        Mat4="""impl Mat4 {
    pub fn set_row(&mut self, index: usize, row: Vec4) {
    }
}
""",
    )
    mask = features["BVec3::set"]
    source = probes.build(mask, "crossgl").source
    assert "uint a1 = (uint(uin[i + 0u])) % 3;" in source
    assert "a0[a1] = a2;" in source
    for i, axis in enumerate("xyz"):
        assert f"outp[i * 3 + {i}] = a0.{axis} ? 1 : 0;" in source
    matrix = features["Mat4::set_row"]
    native = probes.build(matrix, "rust").source
    source = probes.build(matrix, "crossgl").source
    assert "outp: &mut [Vec4]" in native
    assert "a0.set_row(a1, a2);" in native
    assert "uint a1 = (uint(uin[i + 0u])) % 4;" in source
    for i, axis in enumerate("xyzw"):
        assert f"a0[{i}][a1] = a2.{axis};" in source
        assert f"outp[i * 4 + {i}] = a0[{i}];" in source
        assert f"outp[i * 4 + {i}] = a0.{axis}_axis;" in native
    for feature in (mask, matrix):
        for language in ("crossgl", "rust"):
            baseline = probes.build(feature, language, baseline=True).source
            assert "outp[i *" not in baseline
            assert "outp[i] = outp[i];" in baseline


def test_glam_matrices_are_crossgl_matrices():
    features = parse()
    mul = features["Mat4::mul_mat4"]
    # A shared reference is a value the method reads; the probe passes it by reference.
    assert mul.signature == Signature(
        MAT4_TYPE, (Param(MAT4_TYPE), Param(MAT4_TYPE, "address"))
    )
    source = probes.build(mul, "rust").source
    assert "let r: Mat4 = a0.mul_mat4(&a1);" in source
    crossgl = probes.build(mul, "crossgl").source
    assert "mat4 r = (a0 * a1);" in crossgl
    assert (
        "mat3 r = mat3(a0);" in probes.build(
            features["Mat3::from_mat4"], "crossgl"
        ).source
    )


@pytest.mark.parametrize("size", [2, 3, 4])
def test_glam_matrices_keep_every_column_and_its_own_padding(size):
    features = parse(Mat2="""
impl Mat2 {
    pub fn mul_mat2(&self, rhs: &Self) -> Self {
        *self
    }
}
""")
    feature = features[f"Mat{size}::mul_mat{size}"]
    native = probes.build(feature, "rust")
    crossgl = probes.build(feature, "crossgl")
    assert native.reads == crossgl.reads
    for column, axis in enumerate("xyzw"[:size]):
        slot = f"outp[i * {size} + {column}]"
        pad = f".extend({slot}.w)" if size == 3 else ""
        assert f"{slot} = r.{axis}_axis{pad};" in native.source
        assert f"{slot} = r[{column}];" in crossgl.source
    for language, probe in (("rust", native), ("crossgl", crossgl)):
        baseline = probes.build(feature, language, baseline=True)
        assert baseline.reads == native.reads
        assert "mul_mat" not in baseline.source and "a0 * a1" not in baseline.source
        for column in range(size):
            slot = f"outp[i * {size} + {column}]"
            value = f"{slot}.w" if language == "rust" and size == 3 else "0.0"
            assert f"{slot}.x = {value};" in baseline.source
            assert baseline.source.count(slot) == probe.source.count(slot)
    words = size * (4 if size == 3 else size)
    with pytest.raises(probes.ProbeError, match="matrix result exceeds"):
        glam_arrays.matrix_result(feature, words - 1)


@pytest.mark.parametrize(
    "method, operations",
    [
        ("Mat4::mul_mat4", {"OpFAdd", "OpFMul"}),
        ("Mat4::transpose", {"OpCompositeConstruct"}),
        ("Mat3::from_angle", {"GLSL.std.450:Cos", "GLSL.std.450:Sin", "OpFNegate"}),
        ("Mat4::from_cols_slice", {"OpArrayLength", "OpULessThan"}),
    ],
)
def test_only_output_addressing_is_removed_from_matrix_semantics(method, operations):
    from tools.coverage import lowering, semantic

    if not lowering.can_lower("rust"):
        pytest.skip("requires rust-gpu and spirv-dis")
    features = parse(Mat3="""
impl Mat3 {
    pub fn from_angle(angle: f32) -> Self {
        Self::IDENTITY
    }
}
""")
    # Negation is in the second column. The slice length comparison belongs
    # to the method itself, even though output indexing also checks bounds.
    key, reason = semantic.lower(features[method])
    assert not reason
    assert set(key.split("+")) == operations


def test_glam_dmat_results_convert_each_column_to_the_buffer_element_type():
    feature = parse(Mat3="""
impl Mat3 {
    pub fn as_dmat3(&self) -> DMat3 {
        DMat3::ZERO
    }
}
""")["Mat3::as_dmat3"]
    native = probes.build(feature, "rust").source
    crossgl = probes.build(feature, "crossgl").source
    for column, axis in enumerate("xyz"):
        slot = f"outp[i * 3 + {column}]"
        assert f"{slot} = r.{axis}_axis.as_vec3().extend({slot}.w);" in native
        assert f"{slot} = vec3(r[{column}]);" in crossgl


def test_glam_translation_in_the_last_column_reaches_lavapipe(monkeypatch):
    from tests.conformance import runtimes
    from tools.coverage import execution, lowering, runner
    from tools.coverage.model import Result

    host = "vulkan-lavapipe"
    if not lowering.can_lower("rust"):
        pytest.skip("requires rust-gpu and spirv-dis")
    if not runtimes.provision(runtimes.RUNTIMES[host]).available:
        pytest.skip("requires lavapipe")
    feature = parse(Mat4="""
impl Mat4 {
    pub fn from_translation(offset: Vec3) -> Self {
        Self::IDENTITY
    }
}
""")["Mat4::from_translation"]
    native = probes.build(feature, "rust").source
    crossgl = probes.build(feature, "crossgl").source
    # The first three columns are identical for every possible offset.
    wrong = crossgl.replace("vec4(a0, 1.0)", "vec4(a0.x, a0.y, -a0.z, 1.0)")
    assert wrong != crossgl
    cases = [
        Result(
            feature,
            "output",
            "supported",
            sources=(native, runner.translate(source, ".cgl", "rust", "cgl")),
        )
        for source in (crossgl, wrong)
    ]
    # If both shaders flip the Z component, comparison alone would pass.
    flipped = native.replace("fin[i + 2]", "(-fin[i + 2])")
    assert flipped != native
    cases.append(
        Result(feature, "output", "supported", sources=(flipped, cases[1].sources[1]))
    )
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    (good, bad, matched_error), _ = execution.run(cases, host, workers=1)
    assert good.runtime == bad.runtime == host
    assert good.outcome == "supported" and bad.outcome == "wrong"
    assert execution.failure(bad.detail) == execution.DIVERGED
    assert "word 14," in bad.detail
    assert matched_error.outcome == "supported" and not matched_error.runtime
    assert "native probe diverged from the expected output" in matched_error.unrun
    assert "the native Mat4::from_translation wrote" in matched_error.unrun
    assert "word 14," in matched_error.unrun


def test_glam_arrays_and_slices_are_read_as_glam_reads_them():
    features = parse()
    array = features["Mat4::from_cols_array"]
    source = probes.build(array, "rust").source
    assert "let a0: [f32; 16] = [fin[i + 0]," in source
    assert "Mat4::from_cols_array(&a0)" in source
    crossgl = probes.build(array, "crossgl").source
    assert "mat4 r = mat4(a0, a1, a2, a3, a4, a5, a6, a7, a8" in crossgl
    # Every invocation reads a slice's first elements, so CrossGL reads them from the buffer.
    crossgl = probes.build(features["Mat4::from_cols_slice"], "crossgl").source
    assert "mat4 r = mat4(fin[0], fin[1]," in crossgl
    # Column arrays are made from the flat array's elements, which CrossGL reads as from_cols_array's.
    columns = features["Mat4::from_cols_array_2d"]
    source = probes.build(columns, "rust").source
    assert "let a0: [f32; 16] = [fin[i + 0]," in source
    assert (
        "Mat4::from_cols_array_2d(&[[a0[0], a0[1], a0[2], a0[3]], [a0[4], a0[5], a0[6], a0[7]], "
        "[a0[8], a0[9], a0[10], a0[11]], [a0[12], a0[13], a0[14], a0[15]]])"
    ) in source
    assert (
        probes.build(columns, "crossgl").source == probes.build(array, "crossgl").source
    )


@pytest.mark.parametrize(
    "method", ["to_cols_array", "to_rows_array", "to_cols_array_2d"]
)
def test_glam_matrix_array_results_keep_the_shape_and_memory_order(method):
    feature = parse()[f"Mat4::{method}"]
    native = probes.build(feature, "rust").source
    crossgl = probes.build(feature, "crossgl").source
    nested = method == "to_cols_array_2d"
    kind = "[[f32; 4]; 4]" if nested else "[f32; 16]"
    assert f"let r: {kind} = a0.{method}();" in native
    if nested:
        assert "float r[4][4] = {{a0[0][0], a0[0][1]" in crossgl
        assert "a0[2][3]}, {a0[3][0]" in crossgl
    elif method == "to_rows_array":
        assert (
            "float r[16] = {a0[0][0], a0[1][0], a0[2][0], a0[3][0], a0[0][1]" in crossgl
        )
    else:
        assert (
            "float r[16] = {a0[0][0], a0[0][1], a0[0][2], a0[0][3], a0[1][0]" in crossgl
        )
    for i in range(16):
        index = f"[{i // 4}][{i % 4}]" if nested else f"[{i}]"
        store = f"outp[i * 16 + {i}] = r{index};"
        assert store in native and store in crossgl
    for language in ("rust", "crossgl"):
        baseline = probes.build(feature, language, baseline=True).source
        assert method not in baseline and "outp[i *" not in baseline


def test_glam_array_results_must_fit_the_per_invocation_output_range():
    with pytest.raises(probes.ProbeError, match="exceeds 16 words"):
        glam_arrays.dimensions(Type("float", count=17), 16)
    with pytest.raises(probes.ProbeError, match="exceeds 15 words"):
        glam_arrays.dimensions(Type("", opaque="[[f32; 4]; 4]"), 15)
    assert glam_arrays.dimensions(Type("float", (4,)), 16) == ()


def test_glam_quaternion_returns_all_four_array_elements():
    feature = parse()["Quat::to_array"]
    native = probes.build(feature, "rust").source
    crossgl = probes.build(feature, "crossgl").source
    assert "let r: [f32; 4] = Quat::from_vec4(a0).to_array();" in native
    assert "float r[4] = {a0.x, a0.y, a0.z, a0.w};" in crossgl
    for i in range(4):
        store = f"outp[i * 4 + {i}] = r[{i}];"
        assert store in native and store in crossgl


@pytest.mark.parametrize(
    ("name", "call", "components"),
    [
        (
            "Mat4::write_cols_to_slice",
            "a0.write_cols_to_slice(outp);",
            [f"[{i // 4}][{i % 4}]" for i in range(16)],
        ),
        (
            "Quat::write_to_slice",
            "Quat::from_vec4(a0).write_to_slice(outp);",
            [".x", ".y", ".z", ".w"],
        ),
    ],
)
def test_glam_slice_probes_observe_all_stores_from_one_invocation(
    name, call, components
):
    feature = parse()[name]
    assert feature.signature.params[-1] == Param(
        Type("float", count=len(components)), "slice output"
    )
    assert not feature.signature.atomic
    source = probes.build(feature, "rust").source
    assert "outp: &mut [f32]" in source
    assert (
        source.index("if i != 0 { return; }")
        < source.index("fin[i")
        < source.index(call)
    )
    assert "outp[" not in source
    crossgl = probes.build(feature, "crossgl").source
    assert crossgl.index("if (i != 0u) { return; }") < crossgl.index("fin[i")
    assert crossgl.count("outp[") == len(components)
    for i, component in enumerate(components):
        assert f"outp[{i}] = a0{component};" in crossgl
    for language in ("rust", "crossgl"):
        baseline = probes.build(feature, language, baseline=True).source
        assert "outp[i] = outp[i];" in baseline
        assert call not in baseline
        assert "outp[0]" not in baseline


def test_glam_read_only_column_still_returns_a_value():
    column = parse()["Mat4::col"]
    native = probes.build(column, "rust").source
    assert "let r: Vec4 = a0.col(a1);" in native
    assert "workgroup" not in native
    assert "vec4 r = a0[a1];" in probes.build(column, "crossgl").source


def test_glam_column_references_write_back_to_the_matrix():
    column = parse()["Mat4::col_mut"]
    source = probes.build(column, "rust").source
    assert "VariablePointers" in rustgpu.CAPABILITIES
    assert "#[spirv(compute(threads(1)))]" in source
    assert "#[spirv(workgroup)] a0: &mut Mat4" in source
    assert "*a0 = Mat4::from_cols(" in source
    assert "let a1: usize = ((uin[i + 0]) as usize) % 4;" in source
    assert "let column = a0.col_mut(a1);" in source
    assert "*column = -*column;" in source
    crossgl = probes.build(column, "crossgl").source
    assert "a0[a1] = -a0[a1];" in crossgl
    for i, axis in enumerate("xyzw"):
        assert f"outp[i * 4 + {i}] = a0.{axis}_axis;" in source
        assert f"outp[i * 4 + {i}] = a0[{i}];" in crossgl
    for language in ("rust", "crossgl"):
        baseline = probes.build(column, language, baseline=True).source
        assert "col_mut" not in baseline and "a0[a1] =" not in baseline
        assert "outp[i] = outp[i];" in baseline


def test_glam_affine_transforms_are_made_from_their_matrix():
    features = parse()
    source = probes.build(features["Quat::from_affine3"], "rust").source
    assert "let a0: Mat3 = Mat3::from_cols(" in source
    assert (
        "Vec4::from(Quat::from_affine3(&Affine3 { matrix3: a0, translation: Vec3::ZERO }))"
        in source
    )
    source = probes.build(features["Quat::from_affine3a"], "rust").source
    assert (
        "Quat::from_affine3a(&Affine3A { matrix3: Mat3A::from(a0), translation: Vec3A::ZERO })"
        in source
    )


def test_glam_quaternions_are_crossgl_vec4s():
    features = parse()
    rotate = features["Quat::mul_vec3"]
    assert rotate.counterpart == Signature(
        Type("float", (3,)), (Param(FLOAT4), Param(Type("float", (3,))))
    )
    source = probes.build(rotate, "rust").source
    # A quaternion argument is made from the vector of its components.
    assert "let a0: Vec4 = Vec4::new(" in source
    assert "Quat::from_vec4(a0).mul_vec3(a1)" in source
    crossgl = probes.build(rotate, "crossgl").source
    assert "vec4 a0 = vec4(" in crossgl
    assert "cross(a0.xyz, a1) * (a0.w * 2.0)" in crossgl
    # A quaternion result is stored as the vector of its components.
    source = probes.build(features["Mat4::from_quat"], "rust").source
    assert "Mat4::from_quat(Quat::from_vec4(a0))" in source
    source = probes.build(features["Quat::as_dquat"], "rust").source
    assert "DVec4::from(Quat::from_vec4(a0).as_dquat())" in source
    assert features["Quat::as_dquat"].counterpart.result == Type("double", (4,))


def test_glam_aligned_types_are_made_from_and_read_as_plain_ones():
    vec3a = parse()["Mat3::mul_vec3a"]
    source = probes.build(vec3a, "rust").source
    assert "Vec3::from(a0.mul_vec3a(Vec3A::from(a1)))" in source
    assert vec3a.counterpart.params[1] == Param(Type("float", (3,)))


@pytest.mark.skipif(
    not validators.available("rust"), reason="rust-gpu is not installed"
)
@pytest.mark.parametrize(
    "name",
    [
        "Mat4::from_cols_array_2d",
        "Mat4::to_cols_array_2d",
        "Mat4::col_mut",
        "Mat4::write_cols_to_slice",
        "Quat::write_to_slice",
        "Quat::from_affine3",
        "Quat::from_affine3a",
    ],
)
@pytest.mark.parametrize("baseline", [False, True], ids=["probe", "baseline"])
def test_glam_array_reference_and_affine_probes_compile_with_rust_gpu(name, baseline):
    probe = probes.build(parse()[name], "rust", baseline=baseline)
    verdict = validators.validate("rust", probe.source, entry=probe.entry)
    assert verdict.accepted, verdict.log


def test_glam_options_and_tuples_of_matrices_are_read():
    features = parse()
    source = probes.build(features["Mat4::try_inverse"], "rust").source
    assert "let r: Mat4 = a0.try_inverse().unwrap_or_default();" in source
    source = probes.build(features["Mat4::to_euler"], "rust").source
    assert "let (x, y, z) = a.to_euler(EulerRot::XYZ);" in source
    assert "outp[i] = Vec4::new(x, y, z, 0.0);" in source


def test_rust_packing_functions_are_glsl_packing_functions():
    found = {f.name: f for f in rust.packing(PACKING, frozenset({"packHalf2x16"}))}
    # f32's powi is the method a Float::powi probe already calls.
    assert set(found) == {"vec2_to_f16x2", "f32_to_f16"}
    packed = found["vec2_to_f16x2"]
    assert packed.group == "packing" and packed.crossgl == "packHalf2x16"
    source = probes.build(packed, "rust").source
    assert "let r: u32 = spirv_std::float::vec2_to_f16x2(a0);" in source
    half = found["f32_to_f16"]
    assert half.crossgl == "packHalf2x16(vec2({0}, 0.0))"
    assert (
        "uint r = packHalf2x16(vec2(a0, 0.0));" in probes.build(half, "crossgl").source
    )
