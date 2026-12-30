"""CUDA's matrix library, ``nvcuda::wmma`` of ``mma.h``, as CUDA source without tensor cores.

A ``fragment`` holds the part of a matrix that one thread of a warp has in registers. Which elements those are is not
specified (CUDA C++ Programming Guide, "Warp Matrix Functions"): a program may change each one of ``x`` in place, but
may not know its row and column. So the fragments here have a mapping of their own, which suits ``mma_sync``: with
``c = num_elements``, lane ``l`` holds the elements ``c * l`` to ``c * l + c - 1`` of the ``m x k`` matrix A by rows, of
the ``k x n`` matrix B by columns, and of the ``m x n`` accumulator by rows.

A program whose fragments are whole halves is left to :mod:`.wmma`. One that uses their elements (``f.x[i]``) or products
of bytes is read together with :func:`matrix_library`. The shapes are those that the guide
lists for elements of 8 and 16 bits. ``mma_sync`` reads the row and the columns that it needs from the other lanes with
``__shfl_sync``.
"""

from __future__ import annotations

__all__ = ["is_unused_library_template", "matrix_library_tokens"]

_SHAPES = ((16, 16, 16), (32, 8, 16), (8, 32, 16))
_FUNCTIONS = frozenset(
    {
        "fill_fragment",
        "load_matrix_sync",
        "store_matrix_sync",
        "mma_sync",
    }
)
_BYTES = frozenset({"int8_t", "uint8_t", "char"})

_TYPES = """
struct row_major {}; struct col_major {};
struct matrix_a {}; struct matrix_b {}; struct accumulator {};
enum layout_t { mem_row_major, mem_col_major };
template <typename Use, int m, int n, int k, typename T, typename Layout = void> struct fragment {
  static constexpr int num_elements =
    (std::is_same<Use, matrix_a>::value ? m * k : std::is_same<Use, matrix_b>::value ? k * n : m * n) / 32;
  T x[num_elements];
};
static __device__ int cgl_matrix_lane() {
  return (threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)) & 31;
}
template <typename Use, int m, int n, int k, typename T, typename Layout, typename V>
static __device__ void fill_fragment(fragment<Use, m, n, k, T, Layout>& f, V value) {
  for (int i = 0; i < fragment<Use, m, n, k, T, Layout>::num_elements; ++i) f.x[i] = (T) value;
}
template <int m, int n, int k, typename T, typename Layout, typename P>
static __device__ void load_matrix_sync(fragment<matrix_a, m, n, k, T, Layout>& f, const P* p, unsigned int stride) {
  constexpr int count = m * k / 32;
  const int first = cgl_matrix_lane() * count, row = first / k, column = first % k;
  for (int i = 0; i < count; ++i) {
    if constexpr (std::is_same<Layout, row_major>::value) f.x[i] = p[row * stride + column + i];
    else f.x[i] = p[(column + i) * stride + row];
  }
}
template <int m, int n, int k, typename T, typename Layout, typename P>
static __device__ void load_matrix_sync(fragment<matrix_b, m, n, k, T, Layout>& f, const P* p, unsigned int stride) {
  constexpr int count = k * n / 32;
  const int first = cgl_matrix_lane() * count, column = first / k, row = first % k;
  for (int i = 0; i < count; ++i) {
    if constexpr (std::is_same<Layout, row_major>::value) f.x[i] = p[(row + i) * stride + column];
    else f.x[i] = p[column * stride + row + i];
  }
}
template <int m, int n, int k, typename T, typename Layout, typename P>
static __device__ void load_matrix_sync(
    fragment<accumulator, m, n, k, T, Layout>& f, const P* p, unsigned int stride, layout_t layout) {
  constexpr int count = m * n / 32;
  const int first = cgl_matrix_lane() * count, row = first / n, column = first % n;
  for (int i = 0; i < count; ++i)
    f.x[i] = p[layout == mem_row_major ? row * stride + column + i : (column + i) * stride + row];
}
template <int m, int n, int k, typename T, typename Layout, typename P>
static __device__ void store_matrix_sync(
    P* p, const fragment<accumulator, m, n, k, T, Layout> f, unsigned int stride, layout_t layout) {
  constexpr int count = m * n / 32;
  const int first = cgl_matrix_lane() * count, row = first / n, column = first % n;
  for (int i = 0; i < count; ++i)
    p[layout == mem_row_major ? row * stride + column + i : (column + i) * stride + row] = f.x[i];
}
"""

# Two or four elements of a fragment as a word for ``__shfl_sync``, and one element of a word as a number.
_HALF_WORDS = """
static __device__ unsigned int cgl_matrix_word(__half a, __half b) {
  return (unsigned int) __half_as_ushort(a) | ((unsigned int) __half_as_ushort(b) << 16);
}
static __device__ float cgl_matrix_number(__half, unsigned int bits) {
  return __half2float(__ushort_as_half((unsigned short) (bits & 0xFFFFu)));
}
"""
_BFLOAT_WORDS = _HALF_WORDS.replace("ushort_as_half", "ushort_as_bfloat16")
_BFLOAT_WORDS = _BFLOAT_WORDS.replace("__half_as_", "__bfloat16_as_")
_BFLOAT_WORDS = _BFLOAT_WORDS.replace("__half2float", "__bfloat162float")
_BFLOAT_WORDS = _BFLOAT_WORDS.replace("__half", "__nv_bfloat16")
_BYTE_WORDS = """
template <typename T> static __device__ unsigned int cgl_matrix_bytes(T a, T b, T c, T d) {
  return ((unsigned int) a & 255u) | (((unsigned int) b & 255u) << 8) | (((unsigned int) c & 255u) << 16)
    | ((unsigned int) d << 24);
}
template <typename T> static __device__ int cgl_matrix_integer(T, unsigned int bits) {
  return (int) (T) (bits & 255u);
}
"""
# Elements in a word -> the functions that pack them and that read one.
_PACKING = {
    2: ("cgl_matrix_word", "cgl_matrix_number"),
    4: ("cgl_matrix_bytes", "cgl_matrix_integer"),
}


def _products(shape, packed, number):
    """The statements of ``mma_sync`` for ``packed`` elements of A and B in a word."""
    m, n, k = shape
    left, right, held = m * k // 32, k * n // 32, m * n // 32
    pack, unpack = _PACKING[packed]
    lines = []
    for name, count, first, needed in (
        ("a", left, f"first / {n} * {k // left}", k),
        ("b", right, f"first % {n} * {k} / {right}", held * k),
    ):
        lines.append(f"    const int {name}_lane = {first};\n")
        lines.append(f"    unsigned int {name}_words[{needed // packed}];\n")
        for word in range(count // packed):
            parts = ", ".join(
                f"{name}.x[{word * packed + part}]" for part in range(packed)
            )
            lines.append(f"    const unsigned int {name}_{word} = {pack}({parts});\n")
            for lane in range(needed // count):
                lines.append(
                    f"    {name}_words[{lane * count // packed + word}] = "
                    f"__shfl_sync(0xFFFFFFFFu, {name}_{word}, {name}_lane + {lane});\n"
                )
    bits = 32 // packed
    factors = " * ".join(
        f"{unpack}(T(), {name}_words[{at} / {packed}] >> ({at} % {packed} * {bits}))"
        for name, at in (("a", "j"), ("b", f"(i * {k} + j)"))
    )
    lines.append(f"""    for (int i = 0; i < {held}; ++i) {{
      {number} sum = 0;
      for (int j = 0; j < {k}; ++j) sum += {factors};
      d.x[i] = (R) (({number}) c.x[i] + sum);
    }}
""")
    return "".join(lines)


def _multiply(shape, bytes_too):
    """``mma_sync`` for fragments of ``shape``."""
    m, n, k = shape
    size = f"{m}, {n}, {k}"
    body = f"  {{\n{_products(shape, 2, 'float')}  }}\n"
    if bytes_too:
        body = (
            f"  if constexpr (std::is_integral<T>::value) {{\n{_products(shape, 4, 'int')}  }}\n"
            f"  else\n{body}"
        )
    return f"""
template <typename T, typename R, typename LayoutA, typename LayoutB>
static __device__ void mma_sync(
    fragment<accumulator, {size}, R>& d, const fragment<matrix_a, {size}, T, LayoutA> a,
    const fragment<matrix_b, {size}, T, LayoutB> b, const fragment<accumulator, {size}, R> c) {{
  const int first = cgl_matrix_lane() * {m * n // 32};
{body}}}
"""


def matrix_library(names):
    """The source of ``nvcuda::wmma`` for a program with the identifiers ``names``."""
    parts = [_TYPES, _HALF_WORDS]
    if any("bfloat16" in name for name in names):
        parts.append(_BFLOAT_WORDS)
    if names & _BYTES:
        parts.append(_BYTE_WORDS)
    parts += [_multiply(shape, bool(names & _BYTES)) for shape in _SHAPES]
    return f"namespace nvcuda {{ namespace wmma {{\n{''.join(parts)}}} }}\n"


def is_unused_library_template(function, functions):
    """Whether ``function``, of which the program made no instance, is one of the matrix library among ``functions``."""
    return str(function.name) in _FUNCTIONS and any(
        item.name == "cgl_matrix_lane" for item in functions
    )


def matrix_library_tokens(tokens, value, renamed, tokenize):
    """``tokens`` of a program, after those of the matrix library when the program names ``nvcuda::wmma``."""
    names = {value(token) for token in tokens}
    if (
        not {"nvcuda", "wmma"} <= names
        or _declares(tokens, value, "{")
        or not _opens_fragments([value(token) for token in tokens])
    ):
        return tokens
    source = matrix_library(names)
    if not _declares(tokens, value, "="):
        source += "namespace wmma = nvcuda::wmma;\n"
    # ``fragment`` is a word of CrossGL.
    return [
        renamed(token, "matrix_fragment") if value(token) == "fragment" else token
        for token in (*tokenize(source), *tokens)
    ]


def _opens_fragments(words):
    """Whether a program needs more than the whole fragments of halves that :mod:`.wmma` reads.

    Those have a form in cooperative matrices. The elements of a fragment and products of bytes do not.
    """
    if "num_elements" in words:
        return True
    for place, word in enumerate(words):
        if word in (".", "->") and words[place + 1 : place + 3] == ["x", "["]:
            return True
        if word == "fragment" and words[place + 1 : place + 2] == ["<"]:
            end = words.index(">", place) if ">" in words[place:] else len(words)
            if _BYTES & {*words[place:end]}:
                return True
    return False


def _declares(tokens, value, mark):
    """Whether the program itself has a ``namespace wmma`` that ``mark`` follows."""
    return any(
        value(first) == "namespace" and value(second) == "wmma" and value(third) == mark
        for first, second, third in zip(tokens, tokens[1:], tokens[2:])
    )
