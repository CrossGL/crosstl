"""The Rust feature list read from spirv-std: functions, methods, generics and their CrossGL spellings."""

from dataclasses import replace

import pytest

from tools.coverage import probes, runner, rustgpu, spellings
from tools.coverage.features import rust
from tools.coverage.model import Feature, Param, Signature, Type

from .rust_sources import ARCH, DERIVATIVE, FLOAT, VEC3, VEC3_TYPE


def parse(glsl_names=frozenset({"dFdx", "log", "fract", "mix", "dot"})):
    found = rust.parse(
        {"arch": ARCH, "derivative": DERIVATIVE}, FLOAT, VEC3, glsl_names
    )
    return {f.name: f for f in found}


def test_rust_reads_spirv_std_arch_and_expands_its_macros():
    features = parse()
    arch = sorted(n for n, f in features.items() if f.group == "arch")
    # The macro's scalar argument (bool) and private items are not functions.
    assert arch == [
        "Derivative::dfdx",
        "any",
        "atomic_i_add",
        "emit_stream_vertex",
        "kill",
        "memory_barrier",
        "read_clock_khr",
        "subgroup_ballot",
        "subgroup_f_add",
        "subgroup_inclusive_f_add",
        "subgroup_logical_and",
        "unsigned_max",
        "vector_extract_dynamic",
        "vector_insert_dynamic",
    ]
    assert features["unsigned_max"].signature == Signature(
        Type("uint"), (Param(Type("uint")), Param(Type("uint")))
    )
    assert features["subgroup_f_add"].signature.result == Type("float")
    assert features["subgroup_logical_and"].signature.result == Type("bool")
    assert features["subgroup_ballot"].signature.result == Type("uint", (4,))
    assert features["any"].signature.params == (Param(Type("bool", (3,))),)
    assert features["kill"].stage == "fragment"
    assert features["Derivative::dfdx"].stage == "fragment"
    assert features["Derivative::dfdx"].spelling == ".dfdx"
    assert features["Derivative::dfdx"].crossgl == "dFdx"


def test_rust_fills_in_constant_generic_parameters():
    features = parse()
    atomic = features["atomic_i_add"]
    assert atomic.signature.params == (
        Param(Type("uint"), "inout"),
        Param(Type("uint")),
    )
    assert atomic.spelling == (
        "unsafe atomic_i_add::<_, { Scope::Subgroup as u32 }, { Semantics::NONE.bits() }>"
    )
    assert "ACQUIRE_RELEASE" in features["memory_barrier"].spelling
    assert features["emit_stream_vertex"].spelling == "unsafe emit_stream_vertex::<0>"
    _, _, note = rust.signature("f", ("const WIDTH: u32", "", ""))
    assert note == "no probe value for the constant parameter WIDTH"


def test_rust_geometry_stream_is_a_crossgl_argument():
    stream = parse()["emit_stream_vertex"]
    assert stream.crossgl == "EmitStreamVertex"
    assert (
        "unsafe { emit_stream_vertex::<0>() };" in probes.build(stream, "rust").source
    )
    assert "EmitStreamVertex(0);" in probes.build(stream, "crossgl").source


def test_rust_subgroup_functions_take_crossgl_wave_names():
    features = parse()
    assert features["subgroup_f_add"].crossgl == "WaveActiveSum"
    assert features["subgroup_inclusive_f_add"].crossgl == "WavePrefixInclusiveSum"
    # A bool operand makes CrossGL's bitwise wave operation the logical one.
    assert features["subgroup_logical_and"].crossgl == "WaveActiveBitAnd"
    assert features["subgroup_ballot"].crossgl == "WaveActiveBallot"
    assert spellings.WAVES["rust"]["subgroup_exclusive_i_add"] == "WavePrefixSum"
    assert spellings.WAVES["rust"]["subgroup_exclusive_u_min"] == (
        "WavePrefixExclusiveMin"
    )
    # rust-gpu's constant generic cluster size is an argument in CrossGL; the probe passes 4, the size the native
    # probe's CLUSTER_SIZE sets, so that both reduce the same clusters.
    clustered = rust._feature(
        "subgroup_clustered_s_max",
        "arch",
        Signature(Type("int"), (Param(Type("int")),)),
        "unsafe subgroup_clustered_s_max::<4, _>",
        "",
        "compute",
        frozenset(),
    )
    assert clustered.crossgl == "WaveClusteredMax({0}, 4u)"
    assert (
        "int r = WaveClusteredMax(a0, 4u);" in probes.build(clustered, "crossgl").source
    )


def test_float_abs_sub_keeps_the_native_call_and_uses_crossgl_positive_difference():
    scalar = Type("float")
    feature = rust._feature(
        "Float::abs_sub",
        "float",
        Signature(scalar, (Param(scalar), Param(scalar))),
        ".abs_sub",
        "",
        "compute",
        frozenset(),
    )
    assert "let r: f32 = a0.abs_sub(a1);" in probes.build(feature, "rust").source
    assert "float r = fdim(a0, a1);" in probes.build(feature, "crossgl").source


def test_rust_functions_take_the_crossgl_names_of_other_languages():
    features = parse(frozenset({"max", "min"}))
    # spirv-std's OpKill is CrossGL's discard, and its unsigned maximum GLSL's max.
    assert features["kill"].crossgl == "discard"
    assert "discard();" in probes.build(features["kill"], "crossgl").source
    assert features["unsigned_max"].crossgl == "max"
    assert spellings.spelling("rust", "Float::exp_m1", frozenset()) == "expm1"
    assert spellings.spelling("rust", "Vec3::is_finite_mask", frozenset()) == "isfinite"
    # glam's Vec3::is_finite answers for the whole vector, where isfinite answers for each element.
    assert spellings.spelling("rust", "Vec3::is_finite", frozenset()) == (
        "all(isfinite({0}))"
    )
    vec3 = Type("float", (3,))
    extend = rust._feature(
        "Vec3::extend",
        "vec3",
        Signature(Type("float", (4,)), (Param(vec3), Param(Type("float")))),
        ".extend",
        "",
        "compute",
        frozenset(),
    )
    assert extend.crossgl == "vec4"
    assert "vec4 r = vec4(a0, a1);" in probes.build(extend, "crossgl").source


def test_rust_reads_float_and_vec3_methods():
    features = parse()
    assert "Float::hidden" not in features
    assert "Vec3::private_helper" not in features
    assert features["Float::sin"].spelling == ".sin"
    assert features["Float::sin"].signature == Signature(
        Type("float"), (Param(Type("float")),)
    )
    assert features["Float::nan"].spelling == "f32::nan"
    assert features["Float::nan"].signature == Signature(Type("float"), ())
    assert features["Float::ln"].crossgl == "log"
    assert features["Float::powi"].signature.params[1] == Param(Type("int"))
    assert features["Float::sin_cos"].signature.unsupported == "(f32, f32)"
    assert features["Float::to_degrees"].group == "float"
    vec3 = Type("float", (3,))
    assert features["Vec3::dot"].signature == Signature(
        Type("float"), (Param(vec3), Param(vec3))
    )
    assert features["Vec3::select"].spelling == "Vec3::select"
    assert features["Vec3::select"].signature.params[0] == Param(Type("bool", (3,)))
    assert features["Vec3::to_array"].signature.result == Type("float", count=3)
    assert features["Vec3::lerp"].crossgl == "mix"
    assert features["Vec3::new"].crossgl == "vec3"


def test_rust_leaves_out_glam_methods_spirv_std_does_not_enable():
    features = parse()
    # spirv-std builds glam with i32, u32 and f64 vectors only.
    assert features["Vec3::as_ivec3"].signature == Signature(
        Type("int", (3,)), (Param(VEC3_TYPE),)
    )
    assert "Vec3::as_i16vec3" not in features


def test_rust_probes_64_bit_integer_results():
    clock = parse()["read_clock_khr"]
    assert clock.signature == Signature(Type("uint64"), ())
    source = probes.build(clock, "rust").source
    assert (
        "let r: u64 = unsafe { read_clock_khr::<{ Scope::Subgroup as u32 }>() };"
        in source
    )
    assert "outp[i] = (r) as u32;" in source
    # At the subgroup scope the probe passes, OpReadClockKHR is GL_ARB_shader_clock's clockARB.
    assert clock.crossgl == "clockARB"
    assert "uint64_t r = clockARB();" in probes.build(clock, "crossgl").source


def _method(name, result, *params):
    signature = Signature(result, tuple(Param(p) for p in params))
    return rust._feature(name, "vec3", signature, "", "", "compute", frozenset())


def test_rust_writes_glam_arithmetic_and_float_constants_as_crossgl_expressions():
    vec3, scalar = Type("float", (3,)), Type("float")
    # glam's with_x replaces the receiver's x, and element_sum adds its elements.
    with_x = _method("Vec3::with_x", vec3, vec3, scalar)
    assert "vec3 r = vec3(a1, a0.y, a0.z);" in probes.build(with_x, "crossgl").source
    element_sum = _method("Vec3::element_sum", scalar, vec3)
    assert (
        "float r = (a0.x + a0.y + a0.z);" in probes.build(element_sum, "crossgl").source
    )
    # A constant without arguments is the literal itself.
    max_value = _method("Float::max_value", scalar)
    assert "float r = (3.40282347e38);" in probes.build(max_value, "crossgl").source
    cbrt = _method("Float::cbrt", scalar, scalar)
    powi = _method("Float::powi", scalar, scalar, Type("int"))
    assert "float r = cbrt(a0);" in probes.build(cbrt, "crossgl").source
    assert "float r = powi(a0, a1);" in probes.build(powi, "crossgl").source
    for name in ("Vec3::with_x", "Float::max_value", "Float::cbrt", "Float::powi"):
        assert spellings.is_expression(spellings.OTHER_NAMES["rust"][name])


def test_rust_compare_exchange_passes_the_comparator_first_in_crossgl():
    word = Type("uint")
    exchange = rust._feature(
        "atomic_compare_exchange",
        "atomics",
        Signature(word, (Param(word, "inout"), Param(word), Param(word))),
        "",
        "",
        "compute",
        frozenset(),
    )
    # spirv-std takes (pointer, value, comparator); atomicCompSwap takes (pointer, comparator, value).
    assert (
        "atomicCompSwap(outp[i], a2, a1);" in probes.build(exchange, "crossgl").source
    )


def test_rust_probes_constant_generic_operations_as_the_crossgl_built_in_they_are():
    features = parse()
    # The probe's subgroup scope and acquire-release uniform-memory semantics make memory_barrier the barrier
    # GL_KHR_shader_subgroup calls subgroupMemoryBarrierBuffer.
    assert features["memory_barrier"].crossgl == "subgroupMemoryBarrierBuffer"
    callable_data = Type("", (), "udt")
    call = rust._feature(
        "execute_callable",
        "ray_tracing",
        Signature(Type("", (), "void"), (Param(callable_data, "inout"),)),
        "",
        "",
        "callable",
        frozenset(),
    )
    assert "CallShader(0u, payload);" in probes.build(call, "crossgl").source
    # A mesh dispatch that hands over a payload is OpEmitMeshTasksEXT with a payload operand, CrossGL's DispatchMesh.
    assert spellings.spelling("rust", "emit_mesh_tasks_ext_payload", frozenset()) == (
        "DispatchMesh"
    )


def test_rust_probes_pointer_sized_integers():
    features = parse()
    position = features["Vec3::max_position"]
    assert position.signature == Signature(Type("usize"), (Param(VEC3_TYPE),))
    source = probes.build(position, "rust").source
    assert "let r: usize = a0.max_position();" in source
    assert "outp[i] = (r) as u32;" in source
    # glam keeps the first of equal elements, so CrossGL compares as glam does and writes the index as a uint.
    crossgl = probes.build(position, "crossgl").source
    assert (
        "uint r = (a0.z > (a0.y > a0.x ? a0.y : a0.x) ? 2u : (a0.y > a0.x ? 1u : 0u));"
        in crossgl
    )
    extract = features["vector_extract_dynamic"]
    source = probes.build(extract, "rust").source
    assert "let a1: usize = ((uin[i + 0]) as usize) % 3;" in source
    assert "let r: f32 = unsafe { vector_extract_dynamic(a0, a1) };" in source
    # rust-gpu's usize is 32 bits wide, and the Rust importer writes it as CrossGL's uint.
    crossgl = probes.build(extract, "crossgl").source
    assert "uint a1 = (uint(uin[i + 0u])) % 3;" in crossgl
    assert "float r = a0[a1];" in crossgl
    with pytest.raises(probes.ProbeError, match="no pointer-sized integer type"):
        probes.spell(Type("usize"), "glsl")


def test_rust_probes_an_element_insert_as_an_assignment():
    insert = parse()["vector_insert_dynamic"]
    # V: Vector<T, N> is a vector of T's probe scalar.
    assert insert.signature == Signature(
        VEC3_TYPE, (Param(VEC3_TYPE), Param(Type("usize")), Param(Type("float")))
    )
    source = probes.build(insert, "rust").source
    assert "let r: Vec3 = unsafe { vector_insert_dynamic(a0, a1, a2) };" in source
    # CrossGL replaces an element by assigning to a copy of the vector, a statement rather than an expression.
    crossgl = probes.build(insert, "crossgl").source
    assert "vec3 w = a0;\n" in crossgl
    assert "w[a1] = a2;\n" in crossgl
    assert "vec3 r = w;\n" in crossgl


def test_rust_has_no_probe_for_vectors_spirv_std_lacks():
    with pytest.raises(probes.ProbeError, match="no int16 vectors"):
        probes.spell(Type("int16", (3,)), "rust")
    assert probes.spell(Type("int16"), "rust") == "i16"


def test_rust_probes_read_the_first_value_of_other_tuples():
    features = parse()
    vec3 = probes.build(features["Vec3::sin_cos"], "rust").source
    assert "let (a1, a2) = a0.sin_cos();" in vec3
    assert "outp[i * 6 + 5] = a2.z;" in vec3


@pytest.mark.parametrize("method", ["normalize_and_length", "try_normalize"])
def test_vec3_normalization_reads_the_direction_and_second_result(method):
    feature = parse()[f"Vec3::{method}"]
    native = probes.build(feature, "rust").source
    crossgl = probes.build(feature, "crossgl").source
    assert native.count(f"a0.{method}()") == 1
    assert "let r: Vec4 =" in native and "outp[i] = r;" in native
    assert "vec4 r =" in crossgl and "outp[i] = r;" in crossgl
    assert "isfinite(" in crossgl and "> 0.0" in crossgl
    assert crossgl.count("length(a0)") == 1
    assert "float scale = 1.0 / size;" in crossgl
    if method == "normalize_and_length":
        assert feature.signature.unsupported == "(Vec3, f32)"
        assert (
            "let (axis, size) = a0.normalize_and_length(); axis.extend(size)" in native
        )
        assert ", size) : vec4(1.0, 0.0, 0.0, 0.0)" in crossgl
    else:
        assert "let normalized = a0.try_normalize();" in native
        assert "normalized.unwrap_or_default().extend(if normalized.is_some()" in native
        assert ", 1.0) : vec4(0.0)" in crossgl
    assert method not in probes.build(feature, "rust", baseline=True).source
    assert "length(a0)" not in probes.build(feature, "crossgl", baseline=True).source


def test_integer_decode_stores_both_mantissa_words_exponent_and_sign():
    feature = parse()["Float::integer_decode"]
    native = probes.build(feature, "rust")
    crossgl = probes.build(feature, "crossgl")
    assert native.reads == crossgl.reads
    assert native.source.count("a0.integer_decode()") == 1
    assert "let (m, e, s) = a0.integer_decode();" in native.source
    assert "m as u32, (m >> 32u32) as u32" in native.source
    assert "e as u16 as u32, s as u8 as u32" in native.source
    assert "uvec4 r = uvec4(" in crossgl.source
    assert "0x7FFFFFu) << 1u" in crossgl.source
    assert "0x7FFFFFu) | 0x800000u" in crossgl.source
    assert "- 150) & 0xFFFFu" in crossgl.source
    assert "== 0u ? 1u : 255u" in crossgl.source
    for language in ("rust", "crossgl"):
        baseline = probes.build(feature, language, baseline=True).source
        assert "integer_decode" not in baseline and "floatBitsToUint" not in baseline
    imported = runner.translate(native.source, native.suffix, "cgl", "rust")
    for text in (imported, crossgl.source):
        translated = runner.translate(text, ".cgl", "rust", "cgl")
        assert "outp: &mut [UVec4]" in translated
        assert "outp[i as usize] = r;" in translated


def test_rust_sin_cos_is_crossgl_sincos_with_output_parameters():
    features = parse()
    assert features["Float::sin_cos"].crossgl == "sincos"
    source = probes.build(features["Float::sin_cos"], "crossgl").source
    assert "sincos(a0, a1, a2);" in source
    vec3 = probes.build(features["Vec3::sin_cos"], "crossgl").source
    assert "vec3 a1;\n" in vec3
    assert "vec3 a2;\n" in vec3


CONVERTED_FLOAT = """
pub trait Float: Num + Copy {
    fn classify(self) -> FpCategory;
}
"""

CONVERTED_VEC3 = """
impl Vec3 {
    pub fn to_vec3a(self) -> Vec3A {
        Vec3A::from(self)
    }
}
"""


def test_rust_probes_convert_a_float_category_and_an_aligned_vector():
    found = rust.parse({}, CONVERTED_FLOAT, CONVERTED_VEC3, frozenset({"dot"}))
    features = {f.name: f for f in found}
    category = features["Float::classify"]
    source = probes.build(category, "rust").source
    assert "let r: u32 = (a0.classify()) as u32;" in source
    classified = probes.build(category, "crossgl").source
    assert "uint r = ((floatBitsToUint(a0) & 0x7F800000u)" in classified
    assert "floatBitsToUint(a0) & 0x007FFFFFu" in classified
    assert "outp[i] = r;" in classified
    assert (
        "floatBitsToUint" not in probes.build(category, "crossgl", baseline=True).source
    )
    aligned = features["Vec3::to_vec3a"]
    source = probes.build(aligned, "rust").source
    assert "let r: Vec3 = Vec3::from(a0.to_vec3a());" in source
    assert aligned.crossgl == "vec3"
    assert "vec3 r = vec3(a0);" in probes.build(aligned, "crossgl").source


ARRAY_VEC3 = """
impl Vec3 {
    pub const fn from_array(a: [f32; 3]) -> Self {
        Self::new(a[0], a[1], a[2])
    }
    pub const fn to_array(&self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }
    pub const fn from_slice(slice: &[f32]) -> Self {
        Self::new(slice[0], slice[1], slice[2])
    }
    pub fn write_to_slice(self, slice: &mut [f32]) {
        slice[..3].copy_from_slice(&self.to_array());
    }
}
"""


def test_rust_probes_pass_arrays_and_slices():
    found = rust.parse({}, "pub trait Float: Num + Copy {}", ARRAY_VEC3, frozenset())
    features = {f.name: f for f in found}
    built = features["Vec3::from_array"]
    source = probes.build(built, "rust").source
    assert "let a0: [f32; 3] = [fin[i + 0], fin[i + 1], fin[i + 2]];" in source
    assert "let r: Vec3 = Vec3::from_array(a0);" in source
    assert "vec3 r = vec3(a0, a1, a2);" in probes.build(built, "crossgl").source
    # A slice the function reads is the probe's input buffer.
    sliced = features["Vec3::from_slice"]
    source = probes.build(sliced, "rust").source
    assert "let r: Vec3 = Vec3::from_slice(fin);" in source
    # Every invocation reads the slice's first elements, so CrossGL reads them from the buffer too.
    crossgl = probes.build(sliced, "crossgl").source
    assert "vec3 r = vec3(fin[0], fin[1], fin[2]);" in crossgl
    # Keep the complete result array, including non-leading lanes.
    result = features["Vec3::to_array"]
    source = probes.build(result, "rust").source
    assert "let r: [f32; 3] = a0.to_array();" in source
    crossgl = probes.build(result, "crossgl").source
    assert "float r[3] = {a0.x, a0.y, a0.z};" in crossgl
    for i in range(3):
        store = f"outp[i * 3 + {i}] = r[{i}];"
        assert store in source and store in crossgl
    # Pass the output buffer itself to keep the write live. Only one invocation may write its start.
    written = features["Vec3::write_to_slice"]
    assert [f.name for f in found if f.target == rustgpu.SLICE_COPY] == [written.name]
    with pytest.raises(probes.ProbeError, match="fixed output extent"):
        probes.build(replace(built, target=rustgpu.SLICE_COPY), "rust")
    source = probes.build(written, "rust").source
    assert "outp: &mut [f32; 3]" in source
    assert "fin: &[f32]" in source
    assert source.index("if i != 0 { return; }") < source.index("let a0: Vec3")
    assert "a0.write_to_slice(outp);" in source
    assert "outp[i] =" not in source
    crossgl = probes.build(written, "crossgl").source
    assert crossgl.index("if (i != 0u) { return; }") < crossgl.index("vec3 a0")
    assert "outp[0] = a0.x; outp[1] = a0.y; outp[2] = a0.z;" in crossgl


def test_rust_functions_that_compute_something_else_are_written_as_rust_computes_them():
    features = parse()
    # Rust's fract truncates where CrossGL's floors, and Float::log divides by the logarithm of its base.
    assert features["Float::fract"].crossgl == "({0} - trunc({0}))"
    vec3 = Type("float", (3,))
    fract = _method("Vec3::fract", vec3, vec3)
    assert "vec3 r = (a0 - trunc(a0));" in probes.build(fract, "crossgl").source
    log = _method("Float::log", Type("float"), Type("float"), Type("float"))
    assert "float r = (log(a0) / log(a1));" in probes.build(log, "crossgl").source
    # glam's Euclidean division and remainder correct Rust's truncating ones per element.
    div_euclid = probes.build(
        _method("Vec3::div_euclid", vec3, vec3, vec3), "crossgl"
    ).source
    assert (
        "(fmod(a0.y, a1.y) < 0.0 ? trunc(a0.y / a1.y) + (a1.y > 0.0 ? -1.0 : 1.0) : trunc(a0.y / a1.y))"
        in div_euclid
    )
    rem_euclid = probes.build(
        _method("Vec3::rem_euclid", vec3, vec3, vec3), "crossgl"
    ).source
    assert (
        "(fmod(a0.z, a1.z) < 0.0 ? fmod(a0.z, a1.z) + abs(a1.z) : fmod(a0.z, a1.z)))"
        in rem_euclid
    )
    orthonormal = probes.build(
        _method("Vec3::any_orthonormal_vector", vec3, vec3), "crossgl"
    ).source
    assert ", -a0.y);" in orthonormal
    # A function without a GLSL counterpart is probed under its own name.
    assert features["Float::sin"].crossgl == "sin"
    assert features["unsigned_max"].crossgl == "unsigned_max"


BROADCAST = """
pub unsafe fn subgroup_broadcast<I: ScalarOrVector>(value: I, id: u32) -> I {
    value
}

pub fn subgroup_shuffle<I: ScalarOrVector>(value: I, id: u32) -> I {
    value
}
"""


def test_rust_passes_a_broadcast_lane_id_as_a_literal():
    found = rust.parse({"arch": BROADCAST}, FLOAT, VEC3)
    features = {f.name: f for f in found}
    # Before SPIR-V 1.5 a broadcast's lane id must be a constant; a shuffle's need not be.
    assert features["subgroup_broadcast"].signature.params[1] == Param(
        Type("uint"), "const"
    )
    assert features["subgroup_shuffle"].signature.params[1] == Param(Type("uint"))
    source = probes.build(features["subgroup_broadcast"], "rust").source
    assert "let r: f32 = unsafe { subgroup_broadcast(a0, 1) };" in source


def test_rust_baseline_keeps_its_boolean_arguments_in_use():
    # rust-gpu removes unused values, so a baseline that only declared the argument would lose its comparisons, and
    # they would join the id of every call that takes a boolean (OpAll+OpFOrdGreaterThan for any's).
    vector = probes.build(parse()["any"], "rust", baseline=True).source
    assert "any(" not in vector
    for component in "xyz":
        assert f"if a0.{component} {{ outp[i] = outp[i]; }}" in vector
    scalar = Signature(Type("bool"), (Param(Type("bool")), Param(Type("float"))))
    flag = Feature("rust", "function", "subgroup_all", scalar, crossgl="allInvocations")
    source = probes.build(flag, "rust", baseline=True).source
    assert source.count("if a0 { outp[i] = outp[i]; }") == 1
    assert "if a1" not in source
    # The CrossGL probe's translation keeps unused values, so its baseline does not need the guards.
    crossgl = probes.build(flag, "crossgl", baseline=True).source
    assert "bool a0 = (fin[i + 0u] > 0.0);" in crossgl
    assert "if (a0" not in crossgl
