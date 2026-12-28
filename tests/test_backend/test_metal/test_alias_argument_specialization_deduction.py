"""Template deduction through a struct specialization named from a type alias.

A pointer argument of type ``device Box<float16_t>*`` names the specialization
``Box<half>`` when ``float16_t`` aliases ``half`` ([dcl.typedef]); deduction of
``T`` in a parameter ``device Box<T>*`` must compare the two types after the
same alias canonicalization ([temp.deduct.call]). The materialized struct keeps
the spelling it was named from, so the comparison has to canonicalize again
after the specialization is expanded.
"""

import pytest

from crosstl.backend.Metal.preprocessor import MetalPreprocessor, MetalStructMethodError

ALIASES = {
    "typedef": "typedef half float16_t;",
    "using": "using float16_t = half;",
}


def source(alias="typedef", *, value="values[tid]", argument="float16_t"):
    return f"""#include <metal_stdlib>
using namespace metal;
{ALIASES[alias]}
template <typename T, typename = void> struct Box {{ uint bits; }};
template <typename T> struct Box<T, enable_if_t<is_same_v<T, float>>> {{ T value; }};
struct Store {{
    template <typename T>
    void put(device Box<T>* results, T value, uint index) thread {{
        results[index].bits = as_type<ushort>(value);
    }}
}};
template <typename T, typename Op>
void put_all(device Box<T>* results, const device T* values, uint tid) {{
    Op store;
    store.put(results, {value}, tid);
}}
kernel void store_halves(const device float16_t* values [[buffer(0)]],
                         device Box<{argument}>* results [[buffer(1)]],
                         uint tid [[thread_position_in_grid]]) {{
    put_all<{argument}, Store>(results, values, tid);
}}
"""


@pytest.mark.parametrize("alias", sorted(ALIASES))
@pytest.mark.parametrize("argument", ("float16_t", "half"))
def test_member_template_deduces_through_aliased_specialization(alias, argument):
    result = MetalPreprocessor().preprocess(source(alias, argument=argument))
    assert "Store__put__" in result
    assert "results[index].bits = as_type<ushort>(value);" in result
    assert "uint bits;" in result


@pytest.mark.parametrize("alias", sorted(ALIASES))
def test_member_template_rejects_conflicting_aliased_specialization(alias):
    with pytest.raises(MetalStructMethodError, match="did not bind consistently"):
        MetalPreprocessor().preprocess(source(alias, value="float(values[tid])"))


@pytest.mark.parametrize("alias", sorted(ALIASES))
def test_member_deduces_underlying_value_with_a_materialized_alias(alias):
    result = MetalPreprocessor().preprocess(source(alias, value="half(values[tid])"))
    assert "Store__put__float16_t(store, results, half(values[tid]), tid);" in result
    assert "device Box_float16_t* results" in result


@pytest.mark.parametrize("alias", sorted(ALIASES))
@pytest.mark.parametrize(
    "first, second", [("float16_t", "half"), ("half", "float16_t")]
)
def test_helper_and_kernel_keep_one_pointer_type(alias, first, second):
    result = MetalPreprocessor().preprocess(f"""
{ALIASES[alias]}
template <typename T, typename = void> struct Box {{ uint bits; }};
void apply(device Box<{first}>* input, uint index) {{ input[index].bits = 7u; }}
kernel void run(device Box<{second}>* values [[buffer(0)]],
                uint tid [[thread_position_in_grid]]) {{ apply(values, tid); }}
""")
    assert result.count("struct Box_") == 1
    assert result.count(f"device Box_{first}*") == 2


def test_materialization_reuses_a_typedef_across_passes():
    processor = MetalPreprocessor()
    expand = processor._materialize_explicit_template_struct_instantiations
    kernel = """
using Scalar = half;
template <typename T> struct Box { uint bits; };
void write(device Box<Scalar>* data) { data[0].bits = 42; }
"""
    first = expand(kernel)
    assert "struct Box_Scalar" in first
    second = expand(first + "\nvoid helper(device Box<half>* p) { write(p); }")
    assert "helper(device Box_Scalar* p)" in second
    assert second.count("struct Box_") == 1


def test_local_typedef_does_not_change_global_specialization():
    result = MetalPreprocessor().preprocess("""
using Scalar = half;
template <typename T> struct Box { T value; };
void write(device Box<Scalar>* out) {
    using Scalar = float;
    Box<Scalar> local;
    local.value = 1.0f;
    out[0].value = half(local.value);
}
""")
    assert "struct Box_float" in result
    assert "device Box_Scalar* out" in result
