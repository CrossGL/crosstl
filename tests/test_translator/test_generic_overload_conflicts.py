"""Calls of overloaded generic functions whose arguments contradict one of the overloads.

PyTorch's ``pos_from_thread_index`` and MLX's ``elem_to_loc`` take a position as a number or as a vector.
"""

import re

import pytest

import crosstl
from crosstl.translator.semantics.function_table_calls import FunctionTableCallError
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

TARGETS = [target for target in VALUE_TARGETS if target != "rust"]
PRELUDE = "#include <metal_stdlib>\nusing namespace metal;\n"

ARRAYS = """
constant constexpr unsigned kRank = 4;
template <typename T>
inline void place(T index, thread T pos[kRank], constant int* sizes, uint rank) {
  for (uint i = 0; i < rank; ++i) { pos[i] = index % T(sizes[i]); index /= T(sizes[i]); }
}
template <typename T>
inline void place(uint2 at, thread T pos[kRank], constant int* sizes, uint rank) {
  pos[0] = static_cast<T>(at.x);
  auto index = static_cast<T>(at.y);
  for (uint i = 1; i < rank; ++i) { pos[i] = index % T(sizes[i]); index /= T(sizes[i]); }
}
kernel void run(constant int* sizes [[buffer(0)]], device int* o [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
  int a[kRank], b[kRank];
  place(uint2(i + 20, 17), a, sizes, 3u);
  place(int(i + 20), b, sizes, 3u);
  o[i] = (a[0] + a[1] * 100 + a[2] * 1000) * 1000 + b[0] + b[1] * 10 + b[2] * 100;
}
"""

LISTS = """
template <typename T>
inline T locate(T at, constant int* strides, int rank) { return at * T(strides[rank - 1]); }
template <typename T>
inline T locate(uint3 at, constant int* strides, int rank) {
  return T(at.x) * T(strides[rank - 1]) + T(at.y) * T(strides[rank - 2]) + T(at.z);
}
kernel void run(constant int* strides [[buffer(0)]], device int* o [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
  o[i] = locate<int>({4 * i, i, 1}, strides, 2) * 1000 + locate<int>(int(i), strides, 2);
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_an_array_argument_decides_between_the_overloads(tmp_path, target):
    buffers = [("i", [3, 5, 7]), ("i", [0] * 2)]
    values = kernel_values(tmp_path, PRELUDE + ARRAYS, target, buffers, 2)
    # 17 = 2 + 3 * 5; 20 = 2 + 1 * 3 + 1 * 15 and 21 = 0 + 2 * 3 + 1 * 15.
    assert values[1] == [3_220_112, 3_221_120]


@pytest.mark.parametrize("target", TARGETS)
def test_a_list_of_numbers_is_a_vector(tmp_path, target):
    buffers = [("i", [3, 5]), ("i", [0] * 3)]
    values = kernel_values(tmp_path, PRELUDE + LISTS, target, buffers, 3)
    assert values[1] == [1_000, 24_005, 47_010]


@pytest.mark.parametrize(
    "source,call,vector",
    [(ARRAYS, r"(\w+)\(uint2\(", "uint2 at"), (LISTS, r"(\w+)\(\{", "uint3 at")],
)
def test_metal_output_calls_the_overload_for_vectors(tmp_path, source, call, vector):
    path = tmp_path / "kernel.metal"
    path.write_text(PRELUDE + source, encoding="utf-8")
    output = crosstl.translate(str(path), "metal", format_output=False)
    assert f" {re.search(call, output)[1]}({vector}" in output


WIDENED = """
template <typename T> inline float size_of(T value) { return float(sizeof(T)); }
template <typename T> inline float sizes(T x) {
  return size_of(x * M_SQRT1_2_F) + size_of(x * 0.5f) * 10.0f + size_of(x * x) * 100.0f;
}
kernel void run(device const half* a [[buffer(0)]], device const bfloat* b [[buffer(1)]],
                device float* o [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  o[i] = sizes(a[i]) * 1000.0f + sizes(b[i]);
}
"""


def test_a_narrow_number_times_a_float_is_a_float(tmp_path):
    """candle's ``gelu_erf`` calls ``erf(x * M_SQRT1_2_F)`` for ``bfloat``: ``erf<float>``, not ``erf<bfloat>``."""
    path = tmp_path / "kernel.metal"
    path.write_text(PRELUDE + WIDENED, encoding="utf-8")
    code = crosstl.translate(str(path), "metal", format_output=False)
    assert code.count("size_of_float(x * M_SQRT1_2_F)") == 2
    assert len(re.findall(r"size_of_float\(x \* 0\.5f?\)", code)) == 2


BOUNDS = """
template <typename V> inline bool inside(V at, V size) { return all((at >= 0) & (at < size)); }
kernel void run(device const int* a [[buffer(0)]], device int* o [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
  o[i] = int(inside(int2(a[i], 1), int2(3))) + int(inside(int3(1, 2, a[i]), int3(4))) * 10
       + int(inside(a[i], 2)) * 100;
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_comparisons_of_an_open_type_stay_vectors(tmp_path, target):
    """PyTorch's ``within_bounds``: the comparisons give a ``bool2`` for an ``int2``, not a number."""
    buffers = [("i", [-1, 1, 2, 3, 4]), ("i", [0] * 5)]
    values = kernel_values(tmp_path, PRELUDE + BOUNDS, target, buffers, 5)
    assert values[1] == [0, 111, 11, 10, 0]


def test_metal_output_compares_vectors(tmp_path):
    path = tmp_path / "kernel.metal"
    path.write_text(PRELUDE + BOUNDS, encoding="utf-8")
    code = crosstl.translate(str(path), "metal", format_output=False)
    assert "all((at >= 0) & (at < size))" in code
    assert "int(at >= 0)" not in code


INTEGRAL_CONSTANTS = """
template <typename T, T v> struct integral_constant {
  static constexpr constant T value = v; using value_type = T; using type = integral_constant;
  constexpr operator value_type() const thread noexcept { return value; }
};
template <int val> using Int = integral_constant<int, val>;
template <typename T, T tv, typename U, U uv>
constexpr auto operator+(integral_constant<T, tv>, integral_constant<U, uv>) { constexpr auto res = tv + uv; return integral_constant<decltype(res), res>{}; }
template <typename T, T tv, typename U, U uv>
constexpr auto operator*(integral_constant<T, tv>, integral_constant<U, uv>) { constexpr auto res = tv * uv; return integral_constant<decltype(res), res>{}; }
struct Frag {
  template <typename SrcPtr, typename StrX, typename StrY, typename OffX = Int<0>, typename OffY = Int<0>>
  static constexpr float load(SrcPtr src, StrX str_x, StrY str_y, OffX off_x = {}, OffY off_y = {}) {
    src += off_x * str_x + off_y * str_y;
    return src[0];
  }
};
kernel void run(device const float* a [[buffer(0)]], device float* o [[buffer(1)]], constant int& ld [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  o[i] = Frag::load(a + i, ld, Int<1>{}) + Frag::load(a + i, ld, Int<2>{}, Int<1>{}, Int<1>{}) + Frag::load(a, Int<2>{}, Int<1>{}, Int<1>{}, int(i));
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_integral_constants_beside_numbers_are_numbers(tmp_path, target):
    """MLX's ``off_x * str_x + off_y * str_y``: ``Int<0>{}`` beside a number converts to its value."""
    buffers = [
        ("f", [float(4**k) for k in range(8)]),
        ("f", [0.0] * 2),
        ("i", [3]),
    ]
    values = kernel_values(tmp_path, PRELUDE + INTEGRAL_CONSTANTS, target, buffers, 2)
    # Offsets of the three loads: i, i + ld + 2 and 2 + i.
    assert values[1] == [4.0**i + 4.0 ** (i + 5) + 4.0 ** (2 + i) for i in range(2)]


TABLE_CALL = """
struct Hit { bool accept; float distance; };
typedef Hit HitFunction(float3, float);
kernel void run(visible_function_table<HitFunction> table [[buffer(0)]], device float* o [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
  Hit hit = table[i](float3(1), 2.0);
  o[i] = hit.accept ? hit.distance : 0;
}
"""


def test_a_call_through_a_table_of_functions_is_no_array_constructor(tmp_path):
    """``table[i](x)`` was read as an array constructor, which gave the aggregate ``{x}``."""
    path = tmp_path / "kernel.metal"
    path.write_text(PRELUDE + TABLE_CALL, encoding="utf-8")
    code = crosstl.translate(str(path), "metal", format_output=False)
    assert "visible_function_table<Hit(float3, float)> table" in code
    assert "Hit hit = table[i](float3(1), 2.0)" in code


def test_a_call_through_a_table_without_a_signature_is_refused(tmp_path):
    path = tmp_path / "kernel.metal"
    path.write_text(PRELUDE + TABLE_CALL, encoding="utf-8")
    program = crosstl.translate(str(path), "cgl", format_output=False)
    signed = "visible_function_table<Hit, vec3, float>"
    assert signed in program
    path = tmp_path / "kernel.cgl"
    path.write_text(program.replace(signed, "visible_function_table"), encoding="utf-8")
    with pytest.raises(FunctionTableCallError, match="signature"):
        crosstl.translate(str(path), "metal", format_output=False)


TWO_NAMES = """
typedef bfloat bfloat16_t;
template <typename OutT, typename InT> struct Scale {
  float alpha;
  static OutT apply(InT x) { return static_cast<OutT>(x); }
  OutT apply(InT x, OutT c) const thread { return static_cast<OutT>(x * static_cast<InT>(alpha) + c); }
};
template <typename OutT, typename InT>
[[kernel]] void run(device const InT* a [[buffer(0)]], device float* o [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
  Scale<OutT, InT> op{2.0f};
  InT x = a[i];
  const array<OutT, 2> c = {OutT(1.5f), OutT(0.5f)};
  o[i] = float(op.apply(x, c[i]));
}
template [[host_name("run_bfloat")]] [[kernel]] void run<bfloat16_t, float>(
    device const float*, device float*, uint);
"""


@pytest.mark.parametrize("target", TARGETS)
def test_two_names_of_bfloat_are_one_type(tmp_path, target):
    """MLX adds the parts of a split matrix product this way, with ``bfloat16_t`` for ``bfloat``."""
    buffers = [("f", [1.0, 3.0]), ("f", [0.0, 0.0])]
    values = kernel_values(tmp_path, PRELUDE + TWO_NAMES, target, buffers, 2)
    assert values[1] == [3.5, 6.5]


@pytest.mark.parametrize("target", ["opengl", "directx"])
def test_an_element_of_a_bfloat_buffer_calls_a_declared_overload(tmp_path, target):
    source = TWO_NAMES.replace("device float*", "device bfloat16_t*")
    source = source.replace("c[i]", "o[i]").replace("float(op", "(op")
    path = tmp_path / "kernel.metal"
    path.write_text(PRELUDE + source, encoding="utf-8")
    code = crosstl.translate(str(path), target, format_output=False)
    called = re.search(r"(\w+)\(op, x, ", code).group(1)
    assert re.search(rf"^\w+ {called}\([^,]+, float \w+, \w+ \w+\)", code, re.M)
