"""CUDA and HIP templates that need one copy for each use: kernels, specializations and function arguments."""

import re

import pytest

import crosstl
from tools.coverage import validators

KERNEL_TEMPLATE = """
#include <RUNTIME>
template <typename T> __global__ void scale(T* d, T f, int n) {
  int i = threadIdx.x;
  if (i < n) d[i] = d[i] * f;
}
template <int N, typename T> void run(T* d, T f, int n) { scale<T><<<N, 32>>>(d, f, n); }
template __global__ void scale<unsigned>(unsigned* d, unsigned f, int n);
void go(float* d, int* e) {
  scale<float><<<1, 32>>>(d, 2.0f, 4);
  scale<<<1, 32>>>(d, 3.0f, 4);
  run<3>(e, 2, 4);
}
"""

SPECIALIZED = """
#include <cuda_runtime.h>
#include <stdint.h>
template <typename T> constexpr T limit();
template <> constexpr int32_t limit<int32_t>() { return 2147483647; }
template <> constexpr uint32_t limit<uint32_t>() { return 4294967295u; }
template <typename T, typename I>
__device__ void pick(const T* in, const I* ids, T* out, int n) {
  int i = threadIdx.x;
  if (i < n && ids[i] != limit<I>()) out[i] = in[ids[i]];
}
__global__ void gather(const float* in, const unsigned int* ids, const int* more, float* out, int n) {
  pick(in, ids, out, n);
  pick<float, int32_t>(in, more, out, n);
}
"""

FUNCTION_ARGUMENT = """
#include <cuda_runtime.h>
typedef void (*load_t)(const float* p, int i, float& v);
static __device__ void plain(const float* p, int i, float& v) { v = p[i]; }
static __device__ void square(const float* p, int i, float& v) { v = p[i] * p[i]; }
template <const int N, load_t load, bool twice = false>
__device__ float sum(const float* p) {
  float s = 0;
  for (int i = 0; i < N; i++) { float v; load(p, i, v); s += v; }
  if (twice) s *= 2.0f;
  return s;
}
template <int N, load_t load> __global__ void rows(const float* p, float* out) {
  out[threadIdx.x] = sum<N, load>(p) + sum<N + 1, load, true>(p);
}
void go(const float* p, float* out) {
  rows<4, plain><<<1, 32>>>(p, out);
  rows<2, square><<<1, 32>>>(p, out);
}
"""


def _translate(tmp_path, source, target, suffix="cu"):
    path = tmp_path / f"program.{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def _check(target, code):
    if validators.available(target):
        verdict = validators.validate(target, code, "compute")
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize(
    "suffix, runtime", [("cu", "cuda_runtime.h"), ("hip", "hip/hip_runtime.h")]
)
def test_each_launched_kernel_is_an_entry_point(tmp_path, suffix, runtime):
    source = KERNEL_TEMPLATE.replace("RUNTIME", runtime)
    code = _translate(tmp_path, source, "cgl", suffix)
    kernels = re.findall(r"^fn (\w+)\(", code, re.M)
    assert sorted(kernels) == ["scale_float", "scale_int", "scale_unsigned"]
    assert "@host_function" in code
    for target in ("hlsl", "cuda", "hip", "opencl"):
        output = _translate(tmp_path, source, target, suffix)
        assert "go(" not in output
        _check(target, output)


def test_a_call_takes_the_specialization_for_its_type(tmp_path):
    code = _translate(tmp_path, SPECIALIZED, "cgl")
    assert "limit_uint32_t()" in code or "limit_unsigned_int()" in code
    assert "limit_int32_t()" in code
    assert "limit<" not in code
    for target in ("hlsl", "glsl", "cuda", "hip", "rust", "wgsl", "spirv"):
        _check(target, _translate(tmp_path, SPECIALIZED, target))


def test_a_template_takes_a_function_and_a_default(tmp_path):
    code = _translate(tmp_path, FUNCTION_ARGUMENT, "cgl")
    assert "sum_5_plain_true(" in code and "sum_2_square_false(" in code
    assert "load(" not in code
    for target in ("hlsl", "cuda", "hip", "rust"):
        _check(target, _translate(tmp_path, FUNCTION_ARGUMENT, target))


def test_a_kernel_template_that_nothing_launches_stays_refused(tmp_path):
    source = KERNEL_TEMPLATE.replace("RUNTIME", "cuda_runtime.h")
    source = source[: source.index("template <int N")]
    with pytest.raises(Exception, match="'?T'?"):
        _translate(tmp_path, source, "hlsl")


def test_an_enumerator_chooses_the_specialization(tmp_path):
    source = """
enum class Op : int { Add, Mul };
template <Op O> __device__ inline float apply(float a, float b);
template <> __device__ inline float apply<Op::Add>(float a, float b) { return a + b; }
template <> __device__ inline float apply<Op::Mul>(float a, float b) { return a * b; }
template <Op O> __global__ void fold(float* d) { d[0] = apply<O>(d[0], d[1]); }
template __global__ void fold<Op::Mul>(float*);
"""
    code = _translate(tmp_path, source, "hlsl")
    assert "apply_Op_Mul(d[0], d[1])" in code
    _check("hlsl", code)


def test_substitution_builds_one_matcher_per_instance(monkeypatch):
    from crosstl.backend.common_ast import MemberAccessNode
    from crosstl.backend.CUDA import template_instances

    patterns = []
    compile_parameters = template_instances._parameter_pattern

    def compile_once(bound):
        patterns.append(tuple(bound))
        return compile_parameters(bound)

    monkeypatch.setattr(template_instances, "_parameter_pattern", compile_once)
    for ty, count in (("float", "4"), ("unsigned int", "8")):
        field = MemberAccessNode("T", "N")
        values = [field, "T", "T[N]", "N + N", "T2", "N_", '"T[N]"']
        template_instances._substitute(values, {"T": ty, "N": count})
        assert values[1:] == [
            ty,
            f"{ty}[{count}]",
            f"{count} + {count}",
            "T2",
            "N_",
            '"T[N]"',
        ]
        assert field.member == "N"
    assert patterns == [("T", "N"), ("T", "N")]


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_type_traits_are_detected_once_but_folded_per_specialization(
    tmp_path, monkeypatch, suffix
):
    from crosstl.backend.CUDA import template_instances

    seen = []
    original = template_instances.names_traits

    def names_traits(function, parameters):
        seen.append(function.name)
        return original(function, parameters)

    monkeypatch.setattr(template_instances, "names_traits", names_traits)
    source = """
        #include <type_traits>
        template <typename T> __device__ int step(T a) {
            if constexpr (std::is_same_v<T,int>) return int(a) + 3;
            else return int(a) + 7;
        }
        template <int N> __device__ int inc(int a) { return a + N; }
        __global__ void run(int* data) {
            int x = data[0];
            data[0] = inc<2>(step<int>(x));
            data[1] = inc<4>(step<float>(float(x)));
        }
    """
    code = _translate(tmp_path, source, "cgl", suffix)
    assert sorted(seen) == ["inc", "step"]
    assert "inc_2(step_int(x))" in code
    assert "inc_4(step_float(f32(x)))" in code
    assert "return (i32(a) + 3);" in code
    assert "return (i32(a) + 7);" in code
