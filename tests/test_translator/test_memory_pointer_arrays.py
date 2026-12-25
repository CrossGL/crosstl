"""Local arrays of pointers into one buffer, whose elements are casts, sums and results of helpers.

llama.cpp's matrix products keep a pointer to each row they read, take it from a helper, cast it, step it and pass the
array on. No target but Metal, CUDA and OpenCL C has arrays of pointers, so the arrays hold offsets there.
"""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

DATA = ("f", [k + 0.5 for k in range(64)])
OUT = ("f", [0.0] * 4)

ROWS = """
kernel void k(device const char* src [[buffer(0)]], device float* out [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
  device const ushort* x[2];
  for (short t = 0; t < 2; ++t) x[t] = (device const ushort*)row(src, i + t) + 1;
  device const float2* y[2][2];
  for (short t = 0; t < 2; ++t)
    for (short e = 0; e < 2; ++e) y[t][e] = (device const float2*)(row(src, 2 * t + 4 * e) + 8);
  out[i] = float(x[0][0] + x[1][2]) + y[1][0][i].y;
}
"""

PROGRAMS = {
    "a cast of a helper's result": (
        "inline device const char* row(device const char* s, int r) { return s + 4 * r; }"
        + ROWS
    ),
    "a cast of a macro's sum": "#define row(s, r) (s + 4 * (r))" + ROWS,
    "a cast of a cast that was stepped": (
        """
inline device const float* row(device const char* s, int r) { return (device const float*)(s + 4 * r); }
template<short R>
inline void load(device const float2* const y[R][2], int ip, thread float2 (*xs)[2][2][2]) {
  for (short r = 0; r < R; ++r)
    for (short e = 0; e < 2; ++e)
      for (short h = 0; h < 2; ++h) {
        xs[r][e][h][0] = y[r][e][ip * 2 + h + 0];
        xs[r][e][h][1] = y[r][e][ip * 2 + h + 2];
      }
}
kernel void k(device const char* src [[buffer(0)]], device float* out [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
  device const float2* y[2][2];
  for (short r = 0; r < 2; ++r)
    for (short e = 0; e < 2; ++e) y[r][e] = (device const float2*)(row(src, i + r) + 2 * e);
  float2 xs[2][2][2][2];
  load<2>(y, 1, xs);
  out[i] = xs[0][0][0][0].x + 10 * xs[1][0][1][1].y + 100 * xs[1][1][0][1].x + 1000 * xs[0][1][1][0].y;
}
"""
    ),
    "a helper that steps the pointers it is given": (
        """
struct Tile { int first; short shift; ulong offset; };
inline device const char* row(thread const Tile& tile, device const char* s, short r) {
  const int q = min(r + tile.first, 7);
  return s + tile.offset + (ulong)q * 4;
}
template<short N>
inline void load(device const ushort* const x[N], int at, short shift, thread ushort2* q, thread float* d) {
  for (short t = 0; t < N; ++t) {
    device const ushort* words = x[t] + at;
    q[t] = ushort2(words[0], words[1]);
    d[t] = float(*(words - (1 + shift)));
  }
}
kernel void k(device const char* src [[buffer(0)]], device float* out [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
  Tile tile;
  tile.first = i;
  tile.shift = 2;
  tile.offset = 4;
  device const ushort* x[2];
  for (short t = 0; t < 2; ++t) x[t] = (device const ushort*)row(tile, src, t) + (1 + tile.shift);
  ushort2 q[2];
  float d[2];
  load<2>(x, 8, tile.shift, q, d);
  out[i] = float(q[0].x) + float(q[1].y) + d[0];
  load<2>(x, 16, tile.shift, q, d);
  out[i] += d[1];
}
"""
    ),
    "structures of bytes read as words": (
        """
struct Block { uchar d[2]; uchar dm[2]; uchar scales[12]; uchar qh[16]; uchar qs[32]; };
struct Row { uint2 q; uint2 h; uint scales[3]; uint first; };
template<short N>
inline void load(device const Block* const x[N], int ip, short shift, thread Row* rows) {
  for (short t = 0; t < N; ++t) {
    device const Block* block = x[t] + ip / 2;
    device const uint* scales = (device const uint*)block->scales;
    rows[t].q = *((device const uint2*)(block->qs + 16 * (ip % 2)) + shift / 2);
    rows[t].h = *((device const uint2*)block->qh + shift / 2);
    for (int s = 0; s < 3; ++s) rows[t].scales[s] = scales[s];
    rows[t].first = *((device const uint*)block);
  }
}
kernel void k(device const char* src [[buffer(0)]], device float* out [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
  device const Block* x[2];
  for (short t = 0; t < 2; ++t) x[t] = (device const Block*)(src + 64 * (i % 2 + t));
  Row rows[2];
  load<2>(x, 1, 2, rows);
  out[i] = float((rows[0].q.x + 3 * rows[1].q.y + 5 * rows[0].h.x + 7 * rows[1].h.y + 11 * rows[0].scales[0]
                  + 13 * rows[1].scales[2] + 17 * rows[1].first) >> 12);
}
"""
    ),
}

# From the same programs compiled as C++.
VALUES = dict(
    zip(
        PROGRAMS,
        [
            [32549.5, 32807.5, 32953.5, 33051.5],
            [32549.5, 32807.5, 32953.5, 33051.5],
            [10779.5, 11890.5, 13001.5, 14112.5],
            [16592.0, 16624.0, 16648.0, 16664.0],
            [538624.0, 712192.0, 538624.0, 712192.0],
        ],
    )
)

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("name", PROGRAMS)
def test_every_pointer_of_the_array_reads_its_own_place(tmp_path, name, target):
    values = kernel_values(tmp_path, HEADER + PROGRAMS[name], target, [DATA, OUT], 4)

    assert values[1] == VALUES[name]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_the_pointers_of_an_array_may_point_into_two_buffers(tmp_path, target):
    source = HEADER + """
kernel void k(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
              device float* out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  device const float* rows[2] = {a, b + 1};
  out[i] = rows[i % 2][i];
}
"""
    buffers = [("f", [1.0, 2.0, 3.0, 4.0]), ("f", [10.0, 20.0, 30.0, 40.0, 50.0]), OUT]

    values = kernel_values(tmp_path, source, target, buffers, 4)

    assert values[2] == [1.0, 30.0, 3.0, 50.0]
