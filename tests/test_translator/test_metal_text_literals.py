"""Character literals are numbers, and texts reach the helpers that copy them into a buffer."""

import pytest

import crosstl
from crosstl.translator.semantics.text_literals import character_code

from .test_memory_views import _results

TARGETS = ("directx", "opengl", "vulkan", "slang", "wgsl")
PRELUDE = "#include <metal_stdlib>\nusing namespace metal;\n"

CHARACTERS = PRELUDE + """
constant char newline = '\\n';
kernel void run(device int* q [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  char c = 'a';
  auto slash = '\\\\';
  int digit = '0' + q[0];
  int kind = q[1];
  switch (kind) {
    case 'b': q[1] = 1; break;
    case '\\'': q[1] = 2; break;
    default: q[1] = 3; break;
  }
  q[2] = c;
  q[3] = slash;
  q[4] = newline;
  q[5] = '\\x41';
  q[6] = '\\0' == q[0] ? 1 : 0;
  q[7] = sizeof('a');
  q[0] = digit;
}
"""

# How PyTorch's kernels report an error.
REPORT = PRELUDE + """
inline uint copy_text(device uint* dst, constant const char* src, uint len) {
  uint i = 0;
  while (src[i] != 0 && i < len - 1) {
    dst[i] = src[i];
    i++;
  }
  dst[i] = 0;
  return i;
}
inline uint print_arg(device uint* p, uint len, constant const char* arg) { return copy_text(p, arg, len); }
inline uint print_arg(device uint* p, uint len, int arg) { p[0] = '0' + arg; p[1] = 0; return 1; }
template <typename T>
inline void print_args(device uint* p, uint len, T arg) { print_arg(p, len, arg); }
template <typename T, typename... Args>
inline void print_args(device uint* p, uint len, T arg, Args... args) {
  const auto count = print_arg(p, len, arg);
  print_args(p + count, len - count, args...);
}
template <typename... Args>
static void report(device uint* messages, constant const char* name, Args... args) {
  copy_text(messages, name, 4);
  print_args(messages + 4, 8, args...);
}
kernel void run(device uint* messages [[buffer(0)]], device const int* n [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
  report(messages, __func__, "at ", n[i], "!");
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_character_literals_are_numbers(tmp_path, target):
    result = _results(
        tmp_path, target, CHARACTERS, ".metal", [[5, 98, 0, 0, 0, 0, 9, 0]]
    )
    assert result[0] == [53, 1, 97, 92, 10, 65, 0, 1]


def test_metal_output_has_no_text_for_a_character(tmp_path):
    path = tmp_path / "kernel.metal"
    path.write_text(CHARACTERS)
    assert '"' not in crosstl.translate(str(path), backend="metal", format_output=False)


@pytest.mark.parametrize("target", TARGETS)
def test_helpers_copy_texts_into_a_buffer(tmp_path, target):
    buffers = [[1] * 12, [7]]
    result = _results(tmp_path, target, REPORT, ".metal", buffers)[0]
    assert result[:4] == [*b"run", 0]
    assert result[4:] == [*b"at 7!", 0, 1, 1]


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("a", 97),
        ("\\n", 10),
        ("\\0", 0),
        ("\\101", 65),
        ("\\xff", -1),
        ("\\'", 39),
        ("\\\\", 92),
        ("é", None),
    ],
)
def test_the_code_of_a_character(text, code):
    assert character_code(text) == code
