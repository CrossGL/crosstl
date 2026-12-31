"""The values that a compute kernel in Metal output leaves in its buffers, computed on the CPU.

Clang compiles the kernel as C++, with stand-ins for the types and functions of Metal that the kernels of these tests
use. The buffers are bytes on both sides, so the test sees where the output places the members of a structure.
"""

import re
import shutil
import struct
import subprocess

import pytest

__all__ = ["run_metal_kernel"]

STAND_INS = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include <vector>
using std::exp; using std::fabs;
typedef unsigned int uint;
typedef unsigned char uchar;
typedef unsigned short ushort;
#define VECTORS(T) typedef T T##2 __attribute__((ext_vector_type(2))); typedef T T##3 __attribute__((ext_vector_type(3))); \
    typedef T T##4 __attribute__((ext_vector_type(4)));
// Metal's long has 64 bits, that of Windows 32, and int64_t is another type on each system.
typedef long long long_;
typedef unsigned long long ulong_;
#define long long_
#define ulong ulong_
#define int64_t long_
#define uint64_t ulong_
VECTORS(char) VECTORS(uchar) VECTORS(short) VECTORS(ushort)
VECTORS(float) VECTORS(uint) VECTORS(int) VECTORS(long) VECTORS(ulong)
// ``signed char`` and ``char`` are two types, so the vectors of bool have a type of their own.
typedef signed char bool2 __attribute__((ext_vector_type(2)));
typedef signed char bool3 __attribute__((ext_vector_type(3)));
typedef signed char bool4 __attribute__((ext_vector_type(4)));
template <class T, int N> struct members { T v[N]; };
template <class T> struct members<T, 2> { union { T v[2]; struct { T x, y; }; }; };
template <class T> struct members<T, 3> { union { T v[3]; struct { T x, y, z; }; }; };
template <class T> struct members<T, 4> { union { T v[4]; struct { T x, y, z, w; }; }; };
template <class T, int N> struct packed : members<T, N> {
    typedef T V __attribute__((ext_vector_type(N)));
    packed() = default;
    packed(V value) { for (int i = 0; i < N; ++i) this->v[i] = value[i]; }
    operator V() const { V value; for (int i = 0; i < N; ++i) value[i] = this->v[i]; return value; }
    T& operator[](int i) { return this->v[i]; }
};
#define PACKED(T) typedef packed<T, 2> packed_##T##2; typedef packed<T, 3> packed_##T##3; typedef packed<T, 4> packed_##T##4;
PACKED(float) PACKED(uint) PACKED(int) PACKED(long) PACKED(ulong)
template <class T> struct width_of { static constexpr int value = 1; };
template <class T, int N> struct width_of<T __attribute__((ext_vector_type(N)))> { static constexpr int value = N; };
template <class T, int N> struct width_of<packed<T, N>> { static constexpr int value = N; };
template <class R, class Part> void append(R& result, int& at, Part part) {
    constexpr bool boolean = std::is_same_v<R, bool2> || std::is_same_v<R, bool3> || std::is_same_v<R, bool4>;
    auto converted = [](auto x) { if constexpr (boolean) return x != 0; else return x; };
    if constexpr (width_of<Part>::value == 1) result[at++] = converted(part);
    else for (int i = 0; i < width_of<Part>::value; ++i) result[at++] = converted(part[i]);
}
template <class R, class... Parts> R vector_of(Parts... parts) {
    R result{};
    int at = 0;
    (append(result, at, parts), ...);
    if constexpr ((width_of<Parts>::value + ...) == 1) for (int i = 1; i < width_of<R>::value; ++i) result[i] = result[0];
    return result;
}
template <int C, int R> struct matrix {
    typedef float V __attribute__((ext_vector_type(R)));
    V columns[C];
    matrix() = default;
    template <class... Parts> matrix(Parts... parts) {
        if constexpr ((width_of<Parts>::value + ...) == 1) {
            for (int i = 0; i < C * R; ++i) columns[i / R][i % R] = i / R == i % R ? (parts, ...) : 0;
            return;
        }
        int at = 0;
        float all[C * R];
        (append(all, at, parts), ...);
        for (int i = 0; i < C * R; ++i) columns[i / R][i % R] = all[i];
    }
    V& operator[](int i) { return columns[i]; }
    const V& operator[](int i) const { return columns[i]; }
};
#define MATRICES(R) typedef matrix<2, R> float2x##R; typedef matrix<3, R> float3x##R; typedef matrix<4, R> float4x##R;
MATRICES(2) MATRICES(3) MATRICES(4)
template <int C, int R> matrix<R, C> transpose(matrix<C, R> m) {
    matrix<R, C> result;
    for (int c = 0; c < C; ++c) for (int r = 0; r < R; ++r) result[r][c] = m[c][r];
    return result;
}
template <int C, int R> typename matrix<C, R>::V operator*(matrix<C, R> m, typename matrix<R, C>::V v) {
    typename matrix<C, R>::V result{};
    for (int c = 0; c < C; ++c) result += m[c] * v[c];
    return result;
}
template <int C, int R> typename matrix<R, C>::V operator*(typename matrix<C, R>::V v, matrix<C, R> m) {
    return transpose(m) * v;
}
// The integer functions, whose operands Metal does not convert to one type. Some C libraries declare abs in their way.
#define abs abs_
#define FUNCTIONS(T) \
    inline T min(T a, T b) { return b < a ? b : a; } \
    inline T max(T a, T b) { return a < b ? b : a; } \
    inline T clamp(T a, T low, T high) { return min(max(a, low), high); } \
    inline T abs(T a) { return a < T(0) ? T(-a) : a; } \
    inline T select(T a, T b, bool c) { return c ? b : a; } \
    VECTOR_FUNCTIONS(T, 2) VECTOR_FUNCTIONS(T, 3) VECTOR_FUNCTIONS(T, 4)
#define VECTOR_FUNCTIONS(T, N) \
    inline T##N min(T##N a, T##N b) { for (int i = 0; i < N; ++i) a[i] = min((T)a[i], (T)b[i]); return a; } \
    inline T##N max(T##N a, T##N b) { for (int i = 0; i < N; ++i) a[i] = max((T)a[i], (T)b[i]); return a; } \
    inline T##N clamp(T##N a, T##N low, T##N high) { return min(max(a, low), high); } \
    inline T##N abs(T##N a) { for (int i = 0; i < N; ++i) a[i] = abs((T)a[i]); return a; } \
    inline T##N select(T##N a, T##N b, bool##N c) { for (int i = 0; i < N; ++i) a[i] = c[i] ? b[i] : a[i]; return a; }
FUNCTIONS(char) FUNCTIONS(uchar) FUNCTIONS(short) FUNCTIONS(ushort) FUNCTIONS(int) FUNCTIONS(uint)
inline float abs(float value) { return std::fabs(value); }
namespace metal { using ::min; using ::max; using ::clamp; using ::abs; using ::select; }
template <class T, class F> T as_type(F value) { return __builtin_bit_cast(T, value); }
#define kernel
#define constant const
#define device
#define thread
#define threadgroup
"""
# The host has one address space, where these helpers are the ones for ``thread`` references.
_OTHER_SPACES = re.compile(
    r"inline (?:constant|(?:const )?(?:device|threadgroup)) \w+ ?& ?\w+\([^)]*\) \{\n.*?\n\}\n",
    re.S,
)
_VECTOR_CALL = re.compile(r"\b((?:float|u?char|u?short|u?int|u?long|bool)[234])\(")
_PARAMETER = re.compile(
    r"(constant|device|u(?:int|short)[23]?) ?([^,\[]*?)\s*\[\[(?:buffer\((\d+)\)|(thread_position_in_grid))\]\]"
)


def run_metal_kernel(tmp_path, metal, buffers, threads=1):
    """The contents of ``buffers``, ``(struct format, values)`` each, after ``threads`` threads of the kernel ``metal``.

    ``buffers`` maps the index of each buffer to its contents, or lists them from index 0 on.
    """
    clang = shutil.which("clang++")
    if clang is None:
        pytest.skip("needs clang++")
    numbered = buffers if isinstance(buffers, dict) else dict(enumerate(buffers))
    code = metal.replace("#include <metal_stdlib>\nusing namespace metal;\n", "")
    code = _VECTOR_CALL.sub(r"vector_of<\1>(", _OTHER_SPACES.sub("", code))
    signature = re.search(r"\nkernel void (\w+)\((.*?)\) \{\n", metal, re.S)
    arguments = []
    for space, declared, index, _position in _PARAMETER.findall(signature.group(2)):
        if not index:
            position = f"{space}{{({space[:-1]})i}}" if space[-1] in "23" else "i"
            arguments.append(position)
            continue
        kind = declared.rsplit("&" if "&" in declared else "*", 1)[0].strip()
        pointer = f"reinterpret_cast<{kind}*>(buffers[{index}].data())"
        arguments.append(f"*{pointer}" if "&" in declared else pointer)
    names = [str(tmp_path / f"buffer{index}") for index in numbered]
    main = f"""
int main(int, char** files) {{
    std::vector<std::vector<char>> buffers({max(numbered) + 1});
    const int indices[] = {{{", ".join(map(str, numbered))}}};
    for (int index : indices) {{
        FILE* file = fopen(*++files, "rb");
        for (int c; (c = fgetc(file)) != EOF;) buffers[index].push_back((char)c);
        fclose(file);
    }}
    for (uint i = 0; i < {threads}; ++i) {signature.group(1)}({", ".join(arguments)});
    files -= {len(numbered)};
    for (int index : indices) {{
        FILE* file = fopen(*++files, "wb");
        fwrite(buffers[index].data(), 1, buffers[index].size(), file);
        fclose(file);
    }}
}}
"""
    source, program = tmp_path / "kernel.cpp", tmp_path / "kernel"
    source.write_text(STAND_INS + code + main)
    built = subprocess.run(
        [clang, "-std=c++20", "-O1", "-w", "-o", str(program), str(source)],
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stderr[:4000] + metal
    formats = {
        index: f"<{len(values)}{kind}" for index, (kind, values) in numbered.items()
    }
    for name, (index, (_kind, values)) in zip(names, numbered.items()):
        with open(name, "wb") as file:
            file.write(struct.pack(formats[index], *values))
    subprocess.run([str(program), *names], check=True, timeout=60)
    result = []
    for name, index in zip(names, numbered):
        with open(name, "rb") as file:
            result.append(list(struct.unpack(formats[index], file.read())))
    return result
