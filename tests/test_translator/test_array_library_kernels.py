"""Forms of MLX's Metal kernels that SPIR-V, WGSL and Slang output takes, with the values they compute."""

import pytest

from tests.test_translator.test_memory_views import _results
from tests.test_translator.test_pytorch_kernel_forms import (
    METAL,
    TARGETS,
    _floats,
    _translate,
    _word,
)
from tools.coverage import validators

# ``GEMVKernel::run`` repeats the bindings of its kernel, which moves its pointers before the call.
HELPER_BINDINGS = METAL + """
template <typename T, int N> struct Kernel {
  static void run(const device T* m [[buffer(0)]], const constant int& n [[buffer(1)]], device T* o [[buffer(2)]],
                  threadgroup T* held [[threadgroup(0)]], uint3 lane [[thread_position_in_threadgroup]]) {
    if (N != 0) { held[lane.x] = m[1]; o[0] = held[lane.x] + n; } else { o[0] = m[0] + n + lane.x; }
  }
};
template <typename T, int N>
[[kernel]] void run(const device T* m [[buffer(0)]], const constant int& n [[buffer(1)]], device T* o [[buffer(2)]],
                    uint3 lane [[thread_position_in_threadgroup]]) {
  threadgroup T held[N == 0 ? 1 : N];
  m += n;
  o += 1;
  Kernel<T, N>::run(m, n, o, N == 0 ? nullptr : held, lane);
}
template [[host_name("run")]] [[kernel]] decltype(run<float, COUNT>) run<float, COUNT>;
"""

# ``random.metal`` names a union and a kernel ``rbits``.
ENTRY_AND_STRUCTURE = METAL + """
union run { uint2 value; uchar4 bytes[2]; };
run make(uint2 value) { run made; made.value = value; return made; }
kernel void run(device uint* o [[buffer(0)]]) {
  auto made = make(uint2(o[0], o[1]));
  o[0] = made.bytes[1].x;
}
"""


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("count, expected", [(0, 32.0), (4, 42.0)])
def test_bindings_on_the_parameters_of_a_helper(tmp_path, target, count, expected):
    source = HELPER_BINDINGS.replace("COUNT", str(count))
    memory = [[_word(v) for v in (10.0, 20.0, 30.0, 40.0)], [2], [0, 0]]
    result = _results(tmp_path, target, source, ".metal", memory)
    assert _floats(result[2]) == [0.0, expected]


@pytest.mark.parametrize("target", TARGETS)
def test_a_structure_with_the_name_of_an_entry_point(tmp_path, target):
    result = _results(tmp_path, target, ENTRY_AND_STRUCTURE, ".metal", [[1, 0x0203]])
    assert result[0] == [3, 0x0203]


# ``cexpf.h`` names an infinity.
INFINITIES = METAL + """
constant float inf = as_type<float>(0x7f800000);
constant float unknown = NAN;
constant float2 both = float2(-INFINITY, inf);
constant float same = inf * 2;
constant float table[2] = {1.0f, 2.0f};
kernel void run(device float* o [[buffer(0)]]) {
  o[0] = o[0] == inf ? both.x : same;
  o[1] = isnan(unknown) ? table[1] : inf;
  o[2] = same;
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_constants_that_are_not_finite(tmp_path, target):
    infinity = 0x7F800000
    result = _results(tmp_path, target, INFINITIES, ".metal", [[infinity, 0, 0]])
    assert result[0] == [0xFF800000, _word(2.0), infinity]


# MLX's quantized vector matrix product reads its packed weights into a structure and hands their bytes on.
BYTES = METAL + """
void add(const thread uint8_t* w, uint x, thread uint* result) {
  for (int i = 0; i < 8; i++) result[i & 3] += x * w[i];
}
template <typename W, int n>
void run_as(const device uint* v, device uint* o) {
  typedef struct { W wi[n]; } Pack;
  thread Pack pack;
  thread uint result[4] = {0};
  const device W* ws = (const device W*)v;
  for (int k = 0; k < 2; k++) {
    pack = *((device Pack*)ws);
    add((thread uint8_t*)&pack, k + 1, result);
    ws += n;
  }
  for (int k = 0; k < 4; k++) o[k] = result[k];
}
kernel void run(const device uint* v [[buffer(0)]], device uint* o [[buffer(1)]]) { run_as<TYPE>(v, o); }
"""


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("packed", ["uint, 2", "uint8_t, 8"])
def test_the_bytes_of_a_local_structure_as_an_argument(tmp_path, target, packed):
    values = [[0x04030201, 0x08070605, 0x01010101, 0x02020202], [0] * 4]
    found = _results(tmp_path, target, BYTES.replace("TYPE", packed), ".metal", values)
    assert found[1] == [1 + 5 + 6, 2 + 6 + 6, 3 + 7 + 6, 4 + 8 + 6]


@pytest.mark.parametrize("target", TARGETS)
def test_the_bytes_of_a_local_word_as_an_argument(tmp_path, target):
    source = BYTES.split("template")[0].replace("i < 8", "i < 4") + """
    kernel void run(const device uint* v [[buffer(0)]], device uint* o [[buffer(1)]]) {
      thread uint result[4] = {0};
      uint word = v[1];
      add((thread uint8_t*)&word, 3, result);
      for (int k = 0; k < 4; k++) o[k] = result[k];
    }"""
    values = [[0, 0x08070605], [0] * 4]
    assert _results(tmp_path, target, source, ".metal", values)[1] == [15, 18, 21, 24]


@pytest.mark.parametrize("target", ["slang", "wgsl"])
def test_the_quad_of_a_thread_comes_from_its_place_in_the_subgroup(tmp_path, target):
    source = (
        METAL
        + """
    kernel void run(device uint* o [[buffer(0)]], uint quad [[quadgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_quadgroup]]) { o[quad] = quad_sum(lane); }"""
    )
    code = _translate(tmp_path, source, target)
    if validators.available(target):
        result = validators.validate(target, code, "compute")
        assert result.accepted, result.log


# The conversion of a float to MLX's 8-bit formats, whose constants wrap around.
WRAPPED = METAL + """
kernel void run(constant uint* v [[buffer(0)]], device uint* o [[buffer(1)]]) {
  const int seven = 7;
  o[0] = v[0] + ((uint32_t)(7 - 127) << 23) + 0x7FFFF;
  o[1] = uint(seven - 11) << 4;
  o[2] = 4294967295u * 3u;
  o[3] = 5u << 2;
  o[4] = uint(1 << 31);
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_constants_that_wrap_around(tmp_path, target):
    found = _results(tmp_path, target, WRAPPED, ".metal", [[1], [0] * 5])
    expected = [1 + (((7 - 127) << 23) + 0x7FFFF), -4 << 4, -3, 20, 1 << 31]
    assert found[1] == [value % 2**32 for value in expected]


def test_two_copies_of_a_function_rename_their_own_parameters(tmp_path):
    source = METAL + """
    void both(uchar w, threadgroup float* held) { held[0] = w & 15; held[1] = w >> 4; }
    kernel void a(const device uchar* w [[buffer(0)]], device float* o [[buffer(1)]],
                  uint l [[thread_index_in_threadgroup]]) {
      threadgroup float held[64];
      both(w[l], held + l * 2);
      o[l] = held[l * 2];
    }
    kernel void b(const device uchar* w [[buffer(0)]], device float* o [[buffer(1)]],
                  uint l [[thread_index_in_threadgroup]]) {
      threadgroup float held[64];
      both(w[l] + 1, held + l * 2);
      o[l] = held[l * 2 + 1];
    }"""
    code = _translate(tmp_path, source, "slang")
    if validators.available("slang"):
        result = validators.validate("slang", code, "compute")
        assert result.accepted, result.log


# MLX's row reductions: rows found from one another, from a pointer moved before, or a single one passed as an array.
ROWS = METAL + """
constant int ROWS = 3;
template <int rows>
void reduce(thread uint totals[rows], const device uint* inputs[rows], int blocks) {
  for (int i = 0; i < blocks; i++) {
    for (int j = 0; j < rows; j++) {
      totals[j] = totals[j] * 10 + inputs[j][0];
      inputs[j] += 1;
    }
  }
}
template <int rows>
void reduce(thread uint totals[rows], const device uint* in, const constant int& width, int blocks) {
  const device uint* inputs[rows];
  inputs[0] = in + 1;
  for (int i = 1; i < rows; i++) { inputs[i] = inputs[i - 1] + width; }
  reduce<rows>(totals, inputs, blocks);
}
template <int rows>
void reduce(thread uint totals[rows], const device uint* in, int first, const constant int& width, int blocks) {
  const device uint* inputs[rows];
  in += first;
  for (int i = 0; i < rows; i++) { inputs[i] = in + (rows - 1 - i) * width; }
  reduce<rows>(totals, inputs, blocks);
}
kernel void run(const device uint* in [[buffer(0)]], const constant int& width [[buffer(1)]], device uint* o [[buffer(2)]]) {
  uint totals[ROWS] = {0};
  reduce<ROWS>(totals, in, width, 2);
  for (int i = 0; i < ROWS; i++) o[i] = totals[i];
  uint others[ROWS] = {0};
  reduce<ROWS>(others, in, 0, width, 2);
  for (int i = 0; i < ROWS; i++) o[i + 3] = others[i];
  in += width;
  const device uint* row;
  uint total = 5;
  for (int i = 0; i < 2; i++) {
    row = in + i;
    reduce<1>(&total, &row, 2);
  }
  o[6] = total;
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_rows_as_arrays_of_pointers(tmp_path, target):
    values = [[1, 2, 3, 4, 5, 6, 7, 8, 9], [3], [0] * 7]
    found = _results(tmp_path, target, ROWS, ".metal", values)
    assert found[2] == [23, 56, 89, 78, 45, 12, 54556]
