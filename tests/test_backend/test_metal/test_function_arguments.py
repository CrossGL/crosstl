"""Functions passed to function pointer and function reference parameters."""

import re
import textwrap

import pytest

import crosstl
from crosstl.backend.import_refusals import MetalImportRefused
from crosstl.backend.Metal import function_arguments
from crosstl.backend.Metal.preprocessor import MetalPreprocessor

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"


def test_plain_parameter_needs_no_member_alias_search(monkeypatch):
    def unexpected(code):
        pytest.fail("a parameter without a template-id needs no alias search")

    monkeypatch.setattr(function_arguments, "_member_type_aliases", unexpected)
    parameter = "device const float* " + "parameter_name_" * 10
    assert (
        function_arguments._without_member_types(MetalPreprocessor(), "", parameter)
        == parameter
    )


@pytest.mark.parametrize(
    ("parameter", "expected"),
    [
        ("thread ::ns::Value<Box<T>>& index", "thread & index"),
        ("device typename ns::Select<T>::type* data", "device typename * data"),
        ("Pair<Left<T>::type, ::ns::Value<U>> x", "Pair<, > x"),
        ("const ns::Box<vec<T>> v", "const ns::Box<vec<T>> v"),
        ("Outer<int, (N < 2)> items", "Outer<int, (N < 2)> items"),
    ],
)
def test_only_member_types_and_their_aliases_are_excluded_from_deduction(
    parameter, expected
):
    source = "template <typename T> using Value = typename Meta<T>::type;"
    assert (
        function_arguments._without_member_types(MetalPreprocessor(), source, parameter)
        == expected
    )


def _translate(tmp_path, source, backend="metal"):
    path = tmp_path / "kernel.metal"
    path.write_text(HEADER + textwrap.dedent(source), encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


OPERATORS = """\
float add(float a, float b) { return a + b; }
float mul(float a, float b) { return a * b; }
"""
KERNEL = "kernel void k(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {{ o[i] = {}; }}\n"


@pytest.mark.parametrize("backend", ["metal", "directx", "opengl", "vulkan"])
def test_each_function_passed_gets_its_own_copy(tmp_path, backend):
    output = _translate(
        tmp_path,
        OPERATORS
        + "float apply(float a, float (*op)(float, float)) { return op(a, 2.0f); }\n"
        + KERNEL.format("apply(o[i], add) + apply(o[i], &mul) + apply(1.0f, add)"),
        backend,
    )

    if backend != "vulkan":
        assert len(re.findall(r"float apply_add\w*\([^;{]*\{", output)) == 1
        assert len(re.findall(r"float apply_mul\w*\([^;{]*\{", output)) == 1
        assert not re.search(r"\bop\b", output)


def test_calls_through_the_pointer_and_a_reference_and_passing_it_on(tmp_path):
    output = _translate(
        tmp_path,
        OPERATORS + """\
        float inner(float a, float (*op)(float, float)) { return (*op)(a, 2.0f); }
        float outer(float a, float (*op)(float, float), float (&other)(float, float)) {
          return op(a, 3.0f) + inner(other(a, 1), op) + inner(a, other);
        }
        """ + KERNEL.format("outer(o[i], add, mul)"),
    )

    assert "return add(a, 3.0) + inner_add(mul(a, 1)) + inner_mul(a);" in output
    assert "return add(a, 2.0);" in output
    assert "return mul(a, 2.0);" in output


def test_a_temporary_object_called_with_an_address_is_not_a_reference(tmp_path):
    output = _translate(
        tmp_path,
        """\
        struct Scale {
          float factor;
          Scale(thread float* value) : factor(*value) {}
          float operator()(float x) const { return x * factor; }
        };
        """
        + "kernel void k(device float* o [[buffer(0)]]) { float f = o[1]; Scale s(&f); o[0] = max(s(o[0]), 1.0f); }\n",
    )

    assert "factor" in output


def test_a_function_template_is_instantiated_when_it_is_passed(tmp_path):
    output = _translate(
        tmp_path,
        """\
        template <typename T> T add(T a, T b) { return a + b; }
        template <typename T> T apply(T a, T (*op)(T, T)) { return op(a, T(2)); }
        template <typename T> T outer(T a, T (*op)(T, T)) { return apply(a, op); }
        """ + KERNEL.format("outer<float>(o[i], add<float>)"),
    )

    assert "return add_float(a, float(2));" in output
    assert re.search(r"return apply_\w*add_float\w*\(a\);", output)


ATOMIC_KERNELS = """\
template <typename AT, typename T>
inline void update(device atomic<AT>* d, long o, T v, T (*op)(T, T)) {
  auto old = atomic_load_explicit(d + o, memory_order_relaxed);
  atomic_store_explicit(d + o, op(old, v), memory_order_relaxed);
}
template <typename T>
inline void update(device atomic<uint>* d, long o, T v, T (*op)(T, T)) {
  union { uint word; T parts[4 / sizeof(T)]; } x;
  x.word = atomic_load_explicit(d + o, memory_order_relaxed);
  x.parts[o & 1] = op(x.parts[o & 1], v);
  atomic_store_explicit(d + o, x.word, memory_order_relaxed);
}
template <typename T> struct Store {};
template <> struct Store<short> {
  static inline void run(device atomic<uint>* d, long o, short v, short (*op)(short, short)) { update(d, o, v, op); }
};
template <> struct Store<int> {
  static inline void run(device atomic<int>* d, long o, int v, int (*op)(int, int)) { update(d, o, v, op); }
};
struct Ops { template <typename T> static T largest(T a, T b) { return max(a, b); } };
template <typename T, T (*Op)(T, T), typename AT>
kernel void k(device atomic<AT>* d [[buffer(0)]], constant T* v [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  Store<T>::run(d, i, v[i], Op);
}
template [[host_name("shorts")]] kernel void k<short, Ops::largest<short>, uint>(
    device atomic<uint>* d [[buffer(0)]], constant short* v [[buffer(1)]], uint i [[thread_position_in_grid]]);
template [[host_name("ints")]] kernel void k<int, Ops::largest<int>, int>(
    device atomic<int>* d [[buffer(0)]], constant int* v [[buffer(1)]], uint i [[thread_position_in_grid]]);
"""


def test_a_static_member_template_reaches_the_more_specialized_overload(tmp_path):
    output = _translate(tmp_path, ATOMIC_KERNELS)

    # `atomic<uint>*` matches both overloads; the one that names it is more specialized ([temp.func.order]).
    assert "kernel void shorts(" in output
    assert "kernel void ints(" in output
    assert len(re.findall(r"\bword\b", output)) >= 3
    assert not re.search(r"\bop\(", output)


@pytest.mark.parametrize(
    ("source", "reason"),
    [
        (
            OPERATORS
            + "float apply(float a, float (*op)(float, float)) { return op(a, 2.0f); }\n"
            + KERNEL.format("apply(o[i], i > 2 ? add : mul)"),
            "does not name exactly one function",
        ),
        (
            OPERATORS
            + "float apply(float a, float (*op)(float, float)) { float op = a; return op; }\n"
            + KERNEL.format("apply(o[i], add)"),
            "hides its function pointer parameter",
        ),
    ],
    ids=["chosen-at-run-time", "hidden"],
)
def test_a_pointer_that_names_no_one_function_is_refused(tmp_path, source, reason):
    with pytest.raises(MetalImportRefused, match=reason):
        _translate(tmp_path, source)


@pytest.mark.parametrize(
    ("left", "right", "accepted"),
    [
        ("apply(", ", x)", True),
        ("apply(x, \n\t", ")", True),
        ("apply(x, &\u2003", ")", True),
        ("apply(x, &" + " " * 2300, ")", True),
        ("apply(x, y+" + " " * 2300, ")", False),
        ("", ")", False),
        ("   ", ")", False),
        ("apply(x, object.", ")", False),
        ("apply(x, condition ? ", ")", False),
        ("apply(x, ", "(y))", False),
        ("apply(x, ", "", False),
    ],
)
def test_only_a_whole_argument_names_the_function(left, right, accepted):
    name = "Ops::combine<float>"
    source = left + name + right
    assert (
        function_arguments.names_function_argument(
            source, len(left), len(left) + len(name)
        )
        is accepted
    )


def test_qualified_function_looks_only_at_its_own_argument():
    class Source(str):
        def __getitem__(self, key):
            if isinstance(key, slice):
                start, end, _ = key.indices(len(self))
                assert end - start <= 1024, "copied the surrounding program"
            return super().__getitem__(key)

    class Multiply:
        name = "mul"
        is_static = True
        free_name = "Ops__mul"

    class Ops:
        methods = [Multiply()]

    padding = "int other = 0;\n" * 300
    code = Source(padding + "apply(x, &" + " " * 2400 + "Ops::mul \n\t );\n" + padding)
    start = code.index("Ops")
    end = start + len("Ops::mul")
    assert function_arguments.static_member_function_argument(
        MetalPreprocessor(), code, (start, end), Ops(), "mul", []
    ) == (end, "Ops__mul")
