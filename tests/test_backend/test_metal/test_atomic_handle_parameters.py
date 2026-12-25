"""Function templates that deduce the pointer an atomic function takes.

``template <typename Counter> void f(Counter counter)`` leaves the address space of the counter to its caller. A
generic CrossGL function has none, so the Metal output refused the atomic call in it. Each call now gets a function
over the pointer it passes.
"""

import textwrap

import pytest

import crosstl
from crosstl.backend.Metal.atomic_handle_parameters import (
    atomic_handle_template_names,
    is_library_atomic_type,
)
from crosstl.backend.Metal.preprocessor import MetalPreprocessor

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"

NESTED = textwrap.dedent("""\
    template <typename Counter, typename List>
    static void append(Counter counter, List list, uint value) {
        uint slot = atomic_fetch_add_explicit(counter, 1, memory_order_relaxed);
        list[slot] = value;
    }
    template <typename Counter, typename List>
    static void append_sum(uint2 size, Counter counter, List list, uint value) {
        append(counter, list, value + size.x);
    }
    kernel void k(ushort2 size [[threads_per_threadgroup]],
                  threadgroup atomic_uint* shared [[threadgroup(0)]],
                  device atomic_uint* counters [[buffer(0)]],
                  device uint* list [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
        threadgroup atomic_uint local;
        append_sum((uint2)size, &shared[2], list, i);
        append_sum((uint2)size, &counters[1], list, i);
        append(&local, list, i);
    }
    """)


def _translate(tmp_path, source, backend="metal"):
    path = tmp_path / "kernel.metal"
    path.write_text(HEADER + source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def test_each_call_gets_a_function_over_its_address_space(tmp_path):
    output = _translate(tmp_path, NESTED)

    for space in ("device", "threadgroup"):
        name = f"append_{space}_atomic_uint_device_uint"
        assert f"void {name}({space} uint* counter, device uint* list" in output
        assert (
            f"atomic_fetch_add_explicit(reinterpret_cast<{space} atomic_uint*>(&counter[0])"
            in output
        )
        assert f"    {name}(counter, list, value + size.x);" in output
    assert "append_sum_threadgroup_atomic_uint_device_uint(uint2(size), &shared[2]" in (
        output
    )
    assert "append_sum_device_atomic_uint_device_uint(uint2(size), &counters[1]" in (
        output
    )
    assert "append_threadgroup_atomic_uint_device_uint(&local, list, i);" in output


@pytest.mark.parametrize(
    "template, carrier",
    [
        ("template <typename C> uint f(C c) { return atomic_load_explicit(c, m); }", 1),
        (
            "template <typename C> uint f(C const c) { return metal::atomic_load_explicit(c, m); }",
            1,
        ),
        # The pointer in place of C would qualify the atomic, not the pointer.
        (
            "template <typename C> uint f(const C c) { return atomic_load_explicit(c, m); }",
            0,
        ),
        (
            "template <typename C> uint f(thread C& c) { return atomic_load_explicit(c, m); }",
            0,
        ),
        # The element type is open, not the address space.
        (
            "template <typename T> T f(device atomic<T>* c) { return atomic_load_explicit(c, m); }",
            0,
        ),
        # The atomic function takes another parameter.
        (
            "template <typename T> uint f(device atomic_uint* c, T t) { return atomic_load_explicit(c, m) + t; }",
            0,
        ),
        (
            "template <typename C> uint f(C c) { return my.atomic_load_explicit(c, m); }",
            0,
        ),
        (
            "template <typename C> uint f(C c) { /* atomic_load_explicit(c, m) */ return c; }",
            0,
        ),
    ],
)
def test_carrier_templates(template, carrier):
    preprocessor = MetalPreprocessor()
    templates = preprocessor._find_template_functions(template)

    names = atomic_handle_template_names(preprocessor, template, templates)

    assert names == ({"f"} if carrier else set())


@pytest.mark.parametrize(
    "spelling, expected",
    [
        ("atomic_uint", True),
        ("metal::atomic_float", True),
        ("::metal::atomic<int>", True),
        ("atomic<ulong>", True),
        ("atomic_counter", False),
        ("mlx_atomic<float>", False),
    ],
)
def test_library_atomic_types(spelling, expected):
    assert is_library_atomic_type(spelling) is expected


@pytest.mark.parametrize("type_name", ["uint2", "half4", "bool3"])
def test_c_style_vector_cast_types_an_argument(type_name):
    preprocessor = MetalPreprocessor()

    assert preprocessor._infer_argument_type(f"({type_name})v", {}, {}) == type_name
    assert preprocessor._infer_argument_type(f"({type_name})v.xy", {}, {}) == type_name
    # The cast binds tighter than the operator, so this is not the cast's type by itself.
    assert preprocessor._infer_argument_type(f"({type_name})v + w", {}, {}) is None
