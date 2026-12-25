"""Structures that hold pointers, in every target whose structures cannot."""

import re
import shutil

import pytest

import crosstl
from tests.test_translator.test_memory_pointers import _run, _vulkan_runtime
from tools.coverage import execution

_IN = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
_METAL = """#include <metal_stdlib>
using namespace metal;
{declarations}
kernel void run(const device float* in [[buffer(0)]], device float* out [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {{
{body}
}}
"""
_CUDA = """{declarations}
__global__ void run(const float* in, float* out) {{
  int i = blockIdx.x;
{body}
}}
"""
_OPENCL = """{declarations}
__kernel void run(__global const float* in, __global float* out) {{
  int i = get_global_id(0);
{body}
}}
"""
_KERNELS = {"metal": _METAL, "cu": _CUDA, "cl": _OPENCL}

_CURSOR = "struct Cursor { const float* src; int n; };"
_METAL_CURSOR = "struct Cursor { const device float* src; int n; };"

# Name -> (language, declarations, body, the first three values the kernel writes).
KERNELS = {
    "two returns": (
        "cu",
        _CURSOR + "__device__ Cursor pick(const float* p, int n) {"
        " if (n > 1) return Cursor{p + 1, n}; return Cursor{p, 5}; }",
        "Cursor c = pick(in, i); out[i] = c.src[0] * (float)(c.n);",
        [5.0, 5.0, 4.0],
    ),
    "initializer list": (
        "cu",
        _CURSOR,
        "Cursor c{in + i, 2}; out[i] = c.src[0] * (float)(c.n);",
        [2.0, 4.0, 6.0],
    ),
    "assigned members": (
        "cl",
        "struct Cursor { __global const float* src; uint n; };",
        "struct Cursor c; c.n = 2; c.src = in + i; c.src++; out[i] = c.src[0] * (float)(c.n);",
        [4.0, 6.0, 8.0],
    ),
    "null at first": (
        "metal",
        _METAL_CURSOR,
        "Cursor c{nullptr, 2}; c.src = in + i; out[i] = c.src[0] * float(c.n);",
        [2.0, 4.0, 6.0],
    ),
    "methods": (
        "cu",
        """
struct Cursor { const float* src; int n;
  __device__ float at(int k) const { return src[k]; }
  __device__ void step(int k) { src += k; n++; } };
__device__ Cursor make(const float* p, int n) { return {p, n}; }
__device__ float first(const Cursor& c) { return c.at(0) + c.n; }""",
        "Cursor c = make(in, i); c.step(1); Cursor d = c; c.step(1); out[i] = first(c) + 10 * d.src[0];",
        [25.0, 26.0, 27.0],
    ),
    "nested structures": (
        "cu",
        """
struct Shape { int rows; int cols; };
struct View { const float* data; Shape shape;
  __device__ float get(int r, int c) const { return data[r * shape.cols + c]; } };
struct Sink { float* data; Shape shape;
  __device__ void set(int r, int c, float v) { data[r * shape.cols + c] = v; } };
struct Pair { View a; Sink b; float scale; };
__device__ void copy(Pair p, int r) {
  for (int c = 0; c < p.a.shape.cols; ++c) { float v = p.a.get(r, c); p.b.set(r, c, p.scale * v); }
}""",
        """View a{in, {3, 1}}; Sink b{out, {3, 1}};
  Pair p{a, b, 2.0f}; copy(p, i);""",
        [2.0, 4.0, 6.0],
    ),
    "exchanged and chosen": (
        "cu",
        "struct Two { const float* a; const float* b; };",
        """Two t{in, in + 4}; t = Two{t.b, t.a};
  Two u = (i & 1) ? t : Two{in + 1, in};
  const float* k = u.a;
  out[i] = t.a[i] + 10 * t.b[i] + 100 * k[0];""",
        [215.0, 526.0, 237.0],
    ),
    "array": (
        "cu",
        _CURSOR,
        """Cursor c[2] = {{in, 1}, {in + 3, 2}}; c[1].src += 1;
  Cursor d = c[i & 1]; out[i] = d.src[0] * d.n;""",
        [1.0, 10.0, 1.0],
    ),
    "passed by address": (
        "cl",
        """
typedef struct { __global const float* src; int left; } Cursor;
float next(Cursor* c) { c->left--; return *c->src++; }
float drain(Cursor* c) { float s = 0; while (c->left > 0) { s += next(c); } return s; }""",
        """Cursor c = { in + i, 3 };
  float first = next(&c); float rest = drain(&c);
  out[i] = first + 10 * rest + 100 * c.left;""",
        [51.0, 72.0, 93.0],
    ),
    "constructor and conditions": (
        "metal",
        """
struct Cursor { const device float* src; int left;
  Cursor(const device float* p, int n) : src(p), left(n) {}
  float next() { left--; return *src++; }
  bool more() const { return left > 0; } };
struct Sink { device float* out; void put(uint i, float v) thread { out[i] = v; } };""",
        """Cursor c(in + i, 3); float s = 0;
  while (c.more()) s = s * 10 + c.next();
  Sink sink{out}; sink.put(i, s);""",
        [123.0, 234.0, 345.0],
    ),
    "workgroup and local memory": (
        "cu",
        """
struct Buf { float* p; int n; };
__device__ float sum(const Buf& b) { float s = 0; for (int k = 0; k < b.n; ++k) s += b.p[k]; return s; }""",
        """__shared__ float tmp[4]; Buf b{tmp, 4};
  for (int k = 0; k < 4; ++k) b.p[k] = in[i + k];
  __syncthreads();
  float local[2] = {1.0f, 2.0f}; Buf l{local, 2};
  out[i] = sum(b) + 100 * sum(l);""",
        [310.0, 314.0, 318.0],
    ),
    "functions that return one": (
        "metal",
        _METAL_CURSOR + """
Cursor make(const device float* p, int n) { Cursor c; c.src = p + 1; c.n = n; return c; }
Cursor skip(Cursor c, int k) { c.src += k; c.n -= k; return c; }
Cursor longer(Cursor a, Cursor b) { return a.n > b.n ? a : b; }
void reset(thread Cursor& c, const device float* p) { c = Cursor{p, 4}; }
float take(thread Cursor* c) { float v = c->src[0]; *c = skip(*c, 1); return v; }""",
        """float s = 0;
  for (Cursor c = {in, 3}; c.n > 0; c.n--) { s += *c.src++; }
  Cursor a = make(in, 5);
  Cursor b = skip(skip(a, 1), 1);
  { Cursor a = b; a.src += 1; s += 10 * a.src[0]; }
  Cursor best = longer(b, a);
  switch (i) { case 0: { Cursor q = b; s += q.src[0]; break; } case 1: reset(best, in + 5); break; default: s += 7; }
  s += 100 * take(&best) + 1000 * float(best.n);
  out[i] = s;""",
        [4260.0, 3656.0, 4263.0],
    ),
    "static members beside it": (
        "metal",
        """
struct Tag { static constant constexpr int value = 4; };
struct Both { static constant constexpr int value = 2; float scale; };
struct Copy { const device float* src; threadgroup float* dst; };
void copy(Copy c, Tag tag, Both both) { c.dst[tag.value - 3] = c.src[both.value] * both.scale; }""",
        """threadgroup float t[2]; Copy c{in + i, t};
  copy(c, {}, {3}); out[i] = t[1] + Tag::value;""",
        [13.0, 16.0, 19.0],
    ),
    "only a pointer": (
        "metal",
        """
struct Only { device float* p; };
Only at(Only o, int i) { return Only{o.p + i}; }
void put(Only o, float v) { *o.p = v; }""",
        "Only o{out}; put(at(o, i), in[i] * 2); Only q = at(o, i); q.p[0] += 1;",
        [3.0, 5.0, 7.0],
    ),
}


def _translate(tmp_path, language, declarations, body, target):
    path = tmp_path / f"kernel.{language}"
    path.write_text(_KERNELS[language].format(declarations=declarations, body=body))
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", ["slang", "wgsl", "rust", "directx", "opengl"])
@pytest.mark.parametrize("name", KERNELS)
def test_a_structure_keeps_no_pointer(tmp_path, name, target):
    language, declarations, body, _expected = KERNELS[name]
    code = _translate(tmp_path, language, declarations, body, target)
    assert "ptr<f32>" not in code and "float*" not in code and "nullptr" not in code


@pytest.mark.parametrize(
    "name", [name for name in KERNELS if KERNELS[name][0] != "metal"]
)
def test_metal_output_names_the_memory_of_each_pointer(tmp_path, name):
    language, declarations, body, _expected = KERNELS[name]
    code = _translate(tmp_path, language, declarations, body, "metal")
    assert "ptr<" not in code
    for line in code.splitlines():
        if re.search(r"\bfloat\s*\*", line):
            assert re.search(r"\b(device|threadgroup|thread) float\s*\*", line), line


@pytest.mark.parametrize("name", KERNELS)
def test_the_pointers_reach_the_memory_they_reach_in_the_source(tmp_path, name):
    tools = ("spirv-as", "dxc", "glslangValidator")
    env = _vulkan_runtime() if all(map(shutil.which, tools)) else None
    if env is None:
        pytest.skip(
            "needs lavapipe and vkrun (CROSSTL_CONFORMANCE_VKRUN), DXC and Tint"
        )
    language, declarations, body, expected = KERNELS[name]
    buffers = [("f", _IN), ("f", [0.0] * 9)]
    results = {}
    for target, compiled in (
        ("vulkan", None),
        ("directx", "hlsl"),
        ("opengl", "glsl"),
        ("wgsl", "wgsl"),
    ):
        code = _translate(tmp_path, language, declarations, body, target)
        assembly = execution.as_spirv(compiled, code) if compiled else code
        _read, written = _run(tmp_path, env, assembly, buffers, groups=3)
        results[target] = written[:3]
    assert results == dict.fromkeys(results, expected)


@pytest.mark.parametrize("target", ["wgsl", "slang", "directx", "opengl", "vulkan"])
@pytest.mark.parametrize(
    "declarations, body",
    [
        # A return inside a loop: the function cannot be written out where it is called.
        (
            _CURSOR + "__device__ Cursor pick(const float* p, int n) {"
            " for (int k = 0; k < n; k++) if (p[k] > 3.0f) return Cursor{p + k, n};"
            " return Cursor{p, 0}; }",
            "Cursor c = pick(in, i); out[i] = c.src[0];",
        ),
        # Another thread could change the pointer.
        (
            _CURSOR,
            "__shared__ Cursor c[2]; c[i & 1].src = in; __syncthreads(); out[i] = c[0].src[0];",
        ),
    ],
    ids=["return in a loop", "workgroup memory"],
)
def test_other_uses_are_refused(tmp_path, declarations, body, target):
    with pytest.raises(ValueError):
        _translate(tmp_path, "cu", declarations, body, target)


def test_moved_parameters_and_pointer_arrays_in_metal_output(tmp_path):
    code = _translate(
        tmp_path,
        "cu",
        "__device__ float last(const float* p, int n) { p += n; --p; return *p; }",
        "const float* a = in; const float* b = in + 1; const float* t = a; a = b; b = t;\n"
        "  const float* rows[2] = {in, b}; rows[1] += 1; out[i] = last(rows[i & 1], 2) + *a;",
        "metal",
    )
    assert "const device float* rows[2]" in code
    assert "p += n;" in code
    assert "ptr<" not in code


@pytest.mark.parametrize("language", ["cu", "metal"])
def test_brace_lists_that_functions_return(tmp_path, language):
    device = "__device__ " if language == "cu" else ""
    declarations = f"""
struct P {{ float x; int n; }};
struct Q {{ P p; float2 v; }};
{device}P both(float x) {{ return {{x, 2}}; }}
{device}P none() {{ return {{}}; }}
{device}P one(float x) {{ return {{x}}; }}
{device}float2 pair(float x) {{ return {{x, 1.0f}}; }}
{device}float single(float x) {{ return {{x}}; }}
{device}int zero() {{ return {{}}; }}
{device}Q nested(float x) {{ return {{{{x, 1}}, {{x, x}}}}; }}
template <typename T> {device}T same(T x) {{ return {{x}}; }}"""
    body = """  float x = in[i];
  out[i] = both(x).n + none().n + one(x).x + 10 * (pair(x).y + single(x) + zero())
    + 100 * (nested(x).p.n + nested(x).v.y) + 1000 * same(x);"""
    code = _translate(tmp_path, language, declarations, body, "vulkan")
    env = _vulkan_runtime() if shutil.which("spirv-as") else None
    if env is None:
        pytest.skip("needs lavapipe and vkrun (CROSSTL_CONFORMANCE_VKRUN)")
    buffers = [("f", _IN), ("f", [0.0] * 9)]
    _read, written = _run(tmp_path, env, code, buffers, groups=3)
    assert written[:3] == [1223.0, 2334.0, 3445.0]


def test_conditional_pointers_in_hlsl_become_one_index(tmp_path):
    same = """
  const device float* a = in; const device float* b = in + 4;
  const device float* t = a; a = b; b = t;
  const device float* u = (i & 1) ? a : in + 1;
  out[i] = a[i] + 10 * b[i] + 100 * u[0] + ((i & 1) ? in + 1 : in)[1];"""
    code = _translate(tmp_path, "metal", "", same, "directx")
    assert "int64_t u_offset = int64_t(((i & 1) ? a_offset : 1));" in code
    assert "in_[uint(" in code and "float*" not in code
    # The condition changes a variable, so it is evaluated once.
    once = (
        "int n = i; const device float* w = (n++ > 1) ? in : in + 1; out[i] = *w + n;"
    )
    code = _translate(tmp_path, "metal", "", once, "directx")
    assert code.count("n++") == 1 and "float*" not in code


@pytest.mark.parametrize("target", ["slang", "rust"])
def test_a_structure_that_keeps_its_pointers_is_refused(tmp_path, target):
    # The assignment drops the ``const`` of the pointer, which Metal rejects, so the structure stays as it is.
    declarations = "struct Cursor { const device float* src; device float* dst; };"
    body = "Cursor c{in, out}; c.dst = c.src; out[i] = c.src[i];"
    with pytest.raises(ValueError, match="pointer"):
        _translate(tmp_path, "metal", declarations, body, target)
