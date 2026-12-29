"""The WGSL feature list read from Tint's ``wgsl.def``."""

from tools.coverage import probes, spellings
from tools.coverage.features import wgsl
from tools.coverage.languages import WGSL
from tools.coverage.model import Param, Signature, Type


def by_name(features):
    return {feature.name: feature for feature in features}


WGSL_DEF = """
match fa_f32_f16: fa | f32 | f16
match iu32: i32 | u32
match fiu32: f32 | i32 | u32

////////////////////////////////////////////////////////////////////////////////
// Builtin Functions                                                          //
////////////////////////////////////////////////////////////////////////////////
@must_use @const implicit(T: fa_f32_f16)
  fn atan2(T, T) -> T
@must_use @const implicit(T: fa_f32_f16, N: num)
  fn atan2(vec<N, T>, vec<N, T>) -> vec<N, T>
@must_use @const implicit(U: fiu32)
  fn bitcast<T: fiu32>(U) -> T
@must_use @stage("fragment")
  fn dpdx(f32) -> f32

//////////////////////////////////////////
// atomics
//////////////////////////////////////////
@stage("fragment", "compute") implicit(T: iu32, S: workgroup_or_storage)
  fn atomicAdd(ptr<S, atomic<T>, read_write>, T) -> T

//////////////////////////////////////////
// subgroup matrix
//////////////////////////////////////////
@must_use fn subgroupMatrixLoad(f32) -> f32

////////////////////////////////////////////////////////////////////////////////
// Value constructors                                                         //
////////////////////////////////////////////////////////////////////////////////
@must_use @const fn i32() -> i32
"""


def test_wgsl_reads_builtin_functions_only():
    features = by_name(wgsl.parse(WGSL_DEF, {"atan", "dFdx", "atomicAdd"}))
    assert sorted(features) == ["atan2", "atomicAdd", "bitcast", "dpdx"]
    assert features["atomicAdd"].group == "atomics"
    assert features["dpdx"].stage == "fragment"


def test_wgsl_makes_templates_concrete():
    features = by_name(wgsl.parse(WGSL_DEF, {"atan", "dFdx", "atomicAdd"}))
    assert features["atan2"].signature.result == Type("float", (3,))
    atomic = features["atomicAdd"].signature
    assert atomic.params[0] == Param(Type("int"), "inout")
    # An explicit template argument takes the unsigned member, so the cast changes the type.
    assert features["bitcast"].signature.result == Type("uint")
    assert features["bitcast"].spelling == "bitcast<u32>"


def test_wgsl_takes_crossgl_spellings_from_the_template_layer():
    features = by_name(wgsl.parse(WGSL_DEF, {"atan", "dFdx", "atomicAdd"}))
    assert features["atan2"].crossgl == "atan"
    assert features["dpdx"].crossgl == "dFdx"


def test_wgsl_counts_zero_bits_with_the_crossgl_functions_metal_names():
    assert spellings.spelling("wgsl", "countLeadingZeros", set()) == "clz"
    assert spellings.spelling("wgsl", "countTrailingZeros", set()) == "ctz"
    assert spellings.spelling("mojo", "count_leading_zeros", set()) == "clz"


def test_wgsl_packs_8_bit_integers_with_the_hlsl_functions():
    assert spellings.spelling("wgsl", "pack4xI8", set()) == "pack_s8"
    assert spellings.spelling("wgsl", "unpack4xU8", set()) == "unpack_u8u32"
    # pack_clamp_u8 clamps signed components, so pack4xU8Clamp packs unsigned ones min() has clamped to 255.
    assert (
        spellings.spelling("wgsl", "pack4xU8Clamp", set())
        == "pack_u8(min({0}, uvec4(255u)))"
    )
    assert (
        spellings.spelling("wgsl", "dot4I8Packed", set())
        == "dot4add_i8packed({0}, {1}, 0)"
    )


WGSL_TEXTURES = """
match fiu32: f32 | i32 | u32
match iu32: i32 | u32

////////////////////////////////////////////////////////////////////////////////
// Builtin Functions                                                          //
////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////
// Textures
/////////////////////////////////////////
@must_use implicit(T: fiu32, C: iu32, L: iu32) fn textureLoad(texture: texture_1d<T>, coords: C, level: L) -> vec4<T>
@must_use implicit(T: fiu32, C: iu32, L: iu32) fn textureLoad(texture: texture_2d<T>, coords: vec2<C>, level: L) -> vec4<T>
@must_use fn textureSampleCompareLevel(texture: texture_depth_2d, sampler: sampler_comparison, coords: vec2<f32>,
                                       depth_ref: f32) -> f32
@must_use @stage("fragment") fn textureSampleBaseClampToEdge(texture: texture_2d<f32>, sampler: sampler,
                                                             coords: vec2<f32>) -> vec4<f32>
"""


def test_wgsl_texture_functions_take_a_2d_texture_and_call_glsl_from_crossgl():
    features = by_name(wgsl.parse(WGSL_TEXTURES))
    load = features["textureLoad"]
    assert load.signature.params[0].type == Type.other("texture_2d<T>")
    assert load.signature.result == Type("float", (4,))
    assert load.crossgl == "texelFetch"
    assert [p.type for p in load.counterpart.params] == [
        Type.other("sampler2D"),
        Type("int", (2,)),
        Type("int"),
    ]
    compare = features["textureSampleCompareLevel"].counterpart
    # WGSL always samples level 0, so the CrossGL probe passes the level as a constant.
    assert compare.params[-1] == Param(Type("float"), "const")
    clamped = features["textureSampleBaseClampToEdge"]
    # CrossGL samples level 0 at coordinates clamped half a texel inside the edge, with a combined sampler.
    assert [p.type for p in clamped.counterpart.params] == [
        Type.other("sampler2D"),
        Type("float", (2,)),
    ]
    assert clamped.crossgl.startswith("textureLod({0}, clamp({1}, vec2(0.5) / ")
    assert clamped.crossgl.endswith(", 0.0)")
    assert spellings.named(clamped.crossgl) == [
        "textureLod",
        "clamp",
        "textureSize",
        "textureSize",
    ]


WGSL_WORKGROUP = """
match iu32: i32 | u32

////////////////////////////////////////////////////////////////////////////////
// Builtin Functions                                                          //
////////////////////////////////////////////////////////////////////////////////
@must_use @stage("compute") implicit(T: __constructible)
  fn workgroupUniformLoad(ptr<workgroup, T, read_write>) -> T
@must_use @stage("compute") implicit(T: iu32)
  fn workgroupUniformLoad(ptr<workgroup, atomic<T>, read_write>) -> T
"""


def test_wgsl_workgroup_pointer_takes_a_workgroup_variable():
    load = by_name(wgsl.parse(WGSL_WORKGROUP))["workgroupUniformLoad"]
    assert load.signature == Signature(
        Type("float"), (Param(Type("float"), "workgroup"),)
    )


WGSL_ARRAY_LENGTH = """
////////////////////////////////////////////////////////////////////////////////
// Builtin Functions                                                          //
////////////////////////////////////////////////////////////////////////////////
@must_use implicit(AS: uniform_or_storage, T, R: read)
  fn arrayLength(ptr<AS, runtime_array<T>, R>) -> u32
"""


def test_wgsl_array_length_reads_the_probe_buffer_as_crossgl_buffer_dimensions():
    length = by_name(wgsl.parse(WGSL_ARRAY_LENGTH))["arrayLength"]
    assert length.signature == Signature(Type("uint"), (Param(Type("uint"), "buffer"),))
    assert length.crossgl == "buffer_dimensions"
    native = probes.build(length, "wgsl").source
    assert "var<storage, read_write> uin: array<u32>;" in native
    assert "var r: u32 = arrayLength(&uin);" in native
    crossgl = probes.build(length, "crossgl").source
    assert "uint r = buffer_dimensions(uin);" in crossgl


WGSL_RESULT_STRUCTURES = """
match fa_f32_f16: fa | f32 | f16
match iu32: i32 | u32

////////////////////////////////////////////////////////////////////////////////
// Builtin Functions                                                          //
////////////////////////////////////////////////////////////////////////////////
@must_use @const implicit(T: fa_f32_f16)
  fn frexp(T) -> __frexp_result<T>
@must_use @const implicit(N: num, T: fa_f32_f16)
  fn frexp(vec<N, T>) -> __frexp_result_vec<N, T>
@must_use @const implicit(N: num, T: fa_f32_f16)
  fn modf(@test_value(-1.5) vec<N, T>) -> __modf_result_vec<N, T>

//////////////////////////////////////////
// atomics
//////////////////////////////////////////
@stage("fragment", "compute") implicit(T: iu32, S: workgroup_or_storage)
  fn atomicCompareExchangeWeak(ptr<S, atomic<T>, read_write>, T, T) -> __atomic_compare_exchange_result<T>
"""


def test_wgsl_result_structures_name_their_concrete_types_and_probes_read_them():
    features = by_name(wgsl.parse(WGSL_RESULT_STRUCTURES, {"frexp", "modf"}))
    frexp, modf = features["frexp"], features["modf"]
    exchange = features["atomicCompareExchangeWeak"]
    # Tint's generic structures become the predeclared ones WGSL section 17.5 names.
    assert frexp.signature.result == Type.other("__frexp_result_vec3_f32")
    assert modf.signature.result == Type.other("__modf_result_vec3_f32")
    assert exchange.signature.result == Type.other(
        "__atomic_compare_exchange_result_i32"
    )
    # Read both fields from a single call and keep the lanes in separate output slots.
    for feature, second in ((frexp, "vec3<f32>(pair.exp)"), (modf, "pair.whole")):
        source = probes.build(feature, "wgsl").source
        assert source.count(f"{feature.name}(") == 1
        assert f"let pair = {feature.name}(a0);" in source
        assert "outp[2u * i] = pair.fract;" in source
        assert f"outp[2u * i + 1u] = {second};" in source
    # An atomic probe keeps its buffer element, so it drops the structure.
    exchanged = probes.build(exchange, "wgsl").source
    assert "_ = atomicCompareExchangeWeak(&outp[i], a1, a2);" in exchanged
    dialect = WGSL()
    assert dialect.reading("__frexp_result_f32") == (Type("float"), "{}.fract")
    assert dialect.reading("__atomic_compare_exchange_result_u32") == (
        Type("uint"),
        "{}.old_value",
    )
    assert dialect.reading("__frexp_result_vec<N, T>") is None
