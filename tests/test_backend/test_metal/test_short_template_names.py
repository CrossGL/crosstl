"""A struct template with a short upper-case name is a type, not an unresolved template placeholder."""

import pytest

import crosstl
from crosstl.project.pipeline import _unresolved_metal_template_placeholders_in_type

SHORT_NAMED_TEMPLATE = """
#include <metal_stdlib>
using namespace metal;

template <typename T>
struct NAME {
    T m;
    T d;
};

template <typename T, typename R>
struct Holder {
    R value;
    T scale;
    R get() const { return value; }
};

template <typename T>
void store_pair(device T* out, uint gid) {
    Holder<T, NAME<T>> h;
    h.value.m = T(1);
    h.value.d = T(2);
    h.scale = T(3);
    out[gid] = h.get().m + h.get().d + h.scale;
}

kernel void store_float(device float* out [[buffer(0)]],
                        uint gid [[thread_position_in_grid]]) {
    store_pair<float>(out, gid);
}
"""


@pytest.mark.parametrize("name", ["MD", "RMS", "Vec"])
@pytest.mark.parametrize("backend", ["directx", "opengl", "vulkan"])
def test_short_struct_template_names_translate(tmp_path, name, backend):
    path = tmp_path / "holder.metal"
    path.write_text(SHORT_NAMED_TEMPLATE.replace("NAME", name))

    output = crosstl.translate(str(path), backend=backend, format_output=False)

    if backend != "vulkan":
        assert f"Holder_float_{name}_float" in output


def test_declared_type_names_are_not_placeholders():
    assert (
        _unresolved_metal_template_placeholders_in_type(
            "Holder_float_MD_float",
            set(),
            {"Holder_float_MD_float"},
            {"Holder", "MD"},
        )
        == []
    )
    assert (
        _unresolved_metal_template_placeholders_in_type(
            "Holder<float, RGB>", set(), {"RGB"}
        )
        == []
    )


def test_unbound_placeholders_are_still_reported():
    assert _unresolved_metal_template_placeholders_in_type(
        "Holder_float_BN", set(), {"Holder_float_BN"}, {"Holder"}
    ) == ["BN"]
    assert _unresolved_metal_template_placeholders_in_type(
        "Holder<T, MD<T>>", {"T"}, set(), {"Holder", "MD"}
    ) == ["T"]


OWN_NAME = """
#include <metal_stdlib>
using namespace metal;
struct pair_K_a { float x[2]; };
template <short NT>
inline void load(device const float* p, thread pair_K_a* a) {
    for (short t = 0; t < NT; ++t) { a[t].x[0] = p[t]; }
}
template <short NT>
kernel void run(device const float* src [[buffer(0)]], device float* out [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
    pair_K_a an[NT];
    load<NT>(src, an);
    out[i] = an[NT - 1].x[0];
}
typedef decltype(run<2>) run_t;
template [[host_name("run2")]] kernel run_t run<2>;
template <typename K> void other(thread K& k) { k = K(0); }
"""


@pytest.mark.parametrize("backend", ["directx", "opengl", "vulkan"])
def test_a_part_of_a_types_own_name_is_no_template_parameter(tmp_path, backend):
    """``pair_K_a`` is one name, although another template of the program has a parameter ``K``."""
    path = tmp_path / "own.metal"
    path.write_text(OWN_NAME)

    output = crosstl.translate(str(path), backend=backend, format_output=False)

    assert backend == "vulkan" or "pair_K_a an[2]" in output
