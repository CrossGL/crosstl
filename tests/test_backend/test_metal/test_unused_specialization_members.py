"""Lowered members of class template specializations exist only when the program uses them ([temp.inst])."""

import re

import crosstl
from crosstl.backend.Metal.preprocessor import MetalPreprocessor

# `Scan<pair2>::total` is ill-formed (a prefix sum of a struct), but nothing
# calls it, so a C++ compiler never instantiates its definition.
SOURCE = """#include <metal_stdlib>
using namespace metal;

struct pair2 {
  float a;
  float b;
};

template <typename U>
struct Scan {
  U total(U x) thread {
    return simd_prefix_inclusive_sum(x);
  }
  U pass(U x) thread {
    return x;
  }
};

kernel void k(device pair2* out [[buffer(0)]],
              device float* values [[buffer(1)]],
              uint lane [[thread_index_in_simdgroup]]) {
  Scan<pair2> op;
  out[lane] = op.pass(out[lane]);
  Scan<float> float_op;
  values[lane] = float_op.total(values[lane]);
}
"""

# `twice` reaches `once` only from a member nobody calls; `apply` reaches
# `inner` from a used member, a static member is called through its qualified
# name, and an operator member is bound by code generation without a name.
CHAIN_SOURCE = """#include <metal_stdlib>
using namespace metal;

template <typename T>
struct Ops {
  T once(T x) thread { return x + x; }
  T twice(T x) thread { return once(once(x)); }
  T inner(T x) thread { return x * x; }
  T apply(T x) thread { return inner(x) + T(1); }
  static T scale(T x) { return x * T(3); }
  T operator()(T x) thread { return x - T(1); }
};

struct Plain {
  float unused(float x) thread { return x; }
};

kernel void k(device float* values [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  Ops<float> ops;
  values[i] = ops.apply(values[i]) + Ops<float>::scale(values[i]) + ops(values[i]);
}
"""


def _definitions(code):
    return set(re.findall(r"static inline \w+ (\w+)\(", code))


def test_unused_specialization_member_is_not_instantiated():
    code = MetalPreprocessor().preprocess(SOURCE)
    definitions = _definitions(code)
    assert "Scan_pair2__pass" in definitions
    assert "Scan_float__total" in definitions
    assert "Scan_pair2__total" not in definitions
    assert "Scan_float__pass" not in definitions


def test_unused_specialization_member_does_not_reach_targets(tmp_path):
    path = tmp_path / "unit.metal"
    path.write_text(SOURCE)
    options = {"threadgroup_size": (32, 1, 1)}
    hlsl = crosstl.translate(str(path), backend="directx", source_options=options)
    assert "Scan_pair2__total" not in hlsl
    assert hlsl.count("WavePrefixSum") + hlsl.count("WavePrefixInclusiveSum") >= 1
    assert "Scan_pair2__pass" in hlsl
    glsl = crosstl.translate(str(path), backend="opengl", source_options=options)
    assert "Scan_pair2_total" not in glsl and "Scan_pair2__total" not in glsl


def test_pruning_follows_calls_between_members():
    code = MetalPreprocessor().preprocess(CHAIN_SOURCE)
    definitions = _definitions(code)
    assert {"Ops_float__apply", "Ops_float__inner", "Ops_float__scale"} <= definitions
    assert "Ops_float__operator_call" in definitions
    assert not {"Ops_float__once", "Ops_float__twice"} & definitions
    # Members of a concrete struct are ordinary definitions, not instantiations.
    assert "Plain__unused" in definitions


# `Rot<float>::rotate` calls `twiddle<T>`; nothing calls `rotate`, so its call is never materialized, while `table`
# materializes `twiddle<float>` on its own. Translating for a non-Metal target goes through the project template
# materializer, whose late member lowering wrote `rotate` with an unmaterialized `twiddle<float>` call.
LATE_MEMBER_SOURCE = """#include <metal_stdlib>
using namespace metal;

template <typename T>
METAL_FUNC vec<T, 2> twiddle(int k, int p) {
  T theta = T(k) / T(p);
  return {T(cos(theta)), T(sin(theta))};
}

template <typename T>
struct Rot {
  vec<T, 2> v;
  METAL_FUNC vec<T, 2> get() const {
    return v;
  }
  METAL_FUNC vec<T, 2> rotate(int i, int n) const {
    return v * twiddle<T>(i, n);
  }
};

kernel void table(device float2* t [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  t[i] = twiddle<float>(int(i), 8);
}

kernel void copy(device float2* b [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  Rot<float> r{b[i]};
  b[i] = r.get();
}
"""


def test_late_lowered_unused_member_is_pruned_for_targets(tmp_path):
    path = tmp_path / "unit.metal"
    path.write_text(LATE_MEMBER_SOURCE)
    for backend in ("directx", "vulkan", "cuda"):
        code = crosstl.translate(str(path), backend=backend, format_output=False)
        assert "rotate" not in code and "u3c" not in code, backend
    hlsl = crosstl.translate(str(path), backend="directx", format_output=False)
    assert "twiddle_float(" in hlsl


# Templates that nothing instantiates call `apply` and `store` on a value of their parameter's type.
TEMPLATE_CALLS = """#include <metal_stdlib>
using namespace metal;

template <typename T>
struct Scale {
  T scale;
  T apply(T x) const { return scale * x; }
  T shift(T x) const { return scale + x; }
};

template <typename T, typename Op>
struct Block {
  T values[4];
  T store(T x) thread { values[0] = x; return x; }
  template <typename Other>
  void each(thread const Other& op) { values[0] = op.apply(values[0]); }
};

template <typename Op>
float later(thread Op& op, float x) { return op.apply(x) + op.store(x); }

kernel void k(device float* values [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  Scale<float> scale{2.0f};
  Block<float, Scale<float>> block;
  block.values[0] = values[i];
  values[i] = scale.shift(block.values[0]);
}
"""


def test_a_member_that_only_templates_call_on_a_value_is_dropped(tmp_path):
    path = tmp_path / "kernel.metal"
    path.write_text(TEMPLATE_CALLS)
    for target in ("cgl", "metal"):
        code = crosstl.translate(str(path), backend=target)
        assert "shift" in code
        assert not re.search(r"__(?:apply|store)\b", code), code


def test_an_attributed_entry_point_reaches_members():
    """MLX writes ``[[kernel, max_total_threads_per_threadgroup(n)]] void``; that is an entry point like ``kernel``."""
    attributed = SOURCE.replace(
        "kernel void k(", "[[kernel, max_total_threads_per_threadgroup(32)]] void k("
    )
    definitions = _definitions(MetalPreprocessor().preprocess(attributed))
    assert "Scan_float__total" in definitions
    assert "Scan_pair2__total" not in definitions
