"""Function templates with parameter packs, and the messages that library headers pass through them."""

import re
import textwrap

import crosstl

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"


def _translate(tmp_path, source, backend="metal"):
    path = tmp_path / "kernel.metal"
    path.write_text(HEADER + textwrap.dedent(source), encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def test_a_recursive_pack_is_written_once_per_argument_count(tmp_path):
    output = _translate(
        tmp_path,
        """\
        template <typename T> inline T sum(T x) { return x; }
        template <typename T, typename... Us> inline T sum(T x, Us... us) { return x + sum(us...); }
        kernel void k(device float* o [[buffer(0)]]) { o[0] = sum(o[0], 1.0f, 3.0f); }
        """,
    )

    definitions = re.findall(r"float (sum\w*)\(([^)]*)\) \{\s*return ([^;]*);", output)
    assert sorted(parameters.count("float") for _, parameters, _ in definitions) == [
        1,
        2,
        3,
    ]
    assert "..." not in output


def test_folds_sizes_and_expanded_patterns(tmp_path):
    output = _translate(
        tmp_path,
        """\
        template <typename... Ts> inline bool positive(Ts... v) { return (... && (v > 0)); }
        template <typename... Ts> inline float total(float x, Ts... v) { return (x + ... + v) * float(sizeof...(Ts)); }
        template <typename T, typename... Ts> inline T largest(T first, Ts... rest) {
          T values[] = {first, T(rest)...};
          T m = values[0];
          for (int i = 1; i < 1 + int(sizeof...(Ts)); i++) { m = max(m, values[i]); }
          return m;
        }
        kernel void k(device float* o [[buffer(0)]]) {
          if (positive(o[0], o[1])) o[2] = total(o[2], 1.0f, 3.0f) + total(o[1]) + largest(o[1], 2, o[3]);
        }
        """,
    )

    flat = re.sub(r"[()\s]", "", output)
    assert "returnv_0>0&&v_1>0;" in flat
    assert "returnx+v_0+v_1*float2;" in flat
    # `(x + ... + v)` of an empty pack is `x`.
    assert "returnx*float0;" in flat
    assert "={first,floatrest_0,floatrest_1};" in flat


REPORT = """\
struct Message { char func[16]; char text[32]; uint line; };
struct Messages { atomic<unsigned int> count; Message entries[4]; };
namespace lib { namespace detail {
inline uint print_one(device char* dst, unsigned len, constant const char* src) {
  uint i = 0;
  while (src[i] != 0 && i < len - 1) { dst[i] = src[i]; i++; }
  dst[i] = 0;
  return i;
}
// Converts a signed integer to string
inline uint print_one(device char* dst, unsigned len, long v) { dst[0] = '0' + v % 10; dst[1] = 0; return 1; }
template <typename T> inline void print_all(device char* dst, unsigned len, T arg) { print_one(dst, len, arg); }
template <typename T, typename... Args> inline void print_all(device char* dst, unsigned len, T arg, Args... args) {
  const auto written = print_one(dst, len, arg);
  print_all(dst + written, len - written, args...);
}
}
template <typename... Args>
static void report(device Messages* messages, constant const char* func, uint line, Args... args) {
  const auto index = atomic_fetch_add_explicit(&messages->count, 1, memory_order_relaxed);
  if (index >= 4) { return; }
  device auto* message = &messages->entries[index];
  detail::print_one(message->func, 16, func);
  detail::print_all(message->text, 32, args...);
  message->line = line;
}
}
kernel void check(device Messages* messages [[buffer(0)]], constant long* v [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  if (v[i] < 0) { lib::report(messages, __func__, 7, "index ", v[i], " is negative"); }
}
"""


def test_a_message_of_strings_and_numbers_keeps_its_address_spaces(tmp_path):
    output = _translate(tmp_path, REPORT)

    # `__func__` is the name in the source.
    assert '"check"' in output
    signatures = re.findall(r"void print_all\w*\(([^)]*)\)", output)
    assert len(signatures) == 3
    for signature in signatures:
        # A string literal is a constant array of `const char` (MSL 4.2), the destination is in the buffer.
        assert signature.startswith("device char* dst, uint len, ")
        assert not re.search(r"(?<!constant const )(?<!device )\bchar\*", signature)
        assert "string" not in signature
    assert any(
        "constant const char* arg, int64_t args_0" in text for text in signatures
    )


def test_the_name_of_the_enclosing_function_in_members_and_templates(tmp_path):
    output = _translate(
        tmp_path,
        """\
        inline uint first(constant const char* s) { return uint(s[0]); }
        struct Probe { uint name() const { if (true) { return first(__func__); } return 0; } };
        template <typename T> uint typed(T x) { return first(__FUNCTION__); }
        kernel void k(device uint* o [[buffer(0)]]) { Probe p; o[0] = p.name() + typed(o[1]) + first(__func__); }
        """,
    )

    assert {'"name"', '"typed"', '"k"'} <= set(re.findall(r'"\w+"', output))
