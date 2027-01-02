"""Lambda expressions of Metal functions translate to functions that take the captured variables (issue 4399)."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.backend.Metal.local_scope_declarations import (
    split_arguments,
    visible_declarations,
)
from tests.kernel_value_helpers import kernel_values

HALVES = """
template <typename T, enable_if_t<is_floating_point_v<T>, bool> = true> T half_of(T a) { return a * T(0.5); }
template <typename T, enable_if_t<is_integral_v<T>, bool> = true> T half_of(T a) { return a / T(2); }
"""

TILES = """
struct Tile {
  float v[4];
  void load(device const float* p) { for (int i = 0; i < 4; i++) v[i] = p[i]; }
  float sum() const { return v[0] + v[1] + v[2] + v[3]; }
};
kernel void run(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                uint gid [[thread_position_in_grid]]) {
  Tile a, b;
  auto fill = [&](thread auto& tile, device const float* p) { tile.load(p); };
  fill(a, src + gid * 8);
  fill(b, src + gid * 8 + 4);
  dst[gid] = a.sum() + b.sum();
}
"""

CAPTURES = """
struct P { float2 lo; float hi[3]; float len() const { return length(lo); } };
kernel void run(device float* d [[buffer(0)]], constant P& p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  float w[3] = {1, 2, 3}; P q = p; constexpr int N = 3; using K = float; int count = 0; auto z = d[i] * 2;
  auto pick = [=](int j) { return w[j] + p.hi[1]; };
  auto sum = [&]() { K s = 0; for (int j = 0; j < N; j++) { s += w[j]; count++; } return s; };
  auto len = [&](const thread P& r) { return r.len() + p.hi[0] + q.lo.x; };
  auto above = [&](float v) { return v > z && v != 3; };
  auto next = [c = 1]() mutable { return ++c; };
  const float once = [&] { if (count > 1) return 1.0f; return z; }();
  if (above(d[i])) d[i] = sum() + pick(1) + len(q) + once + next() + next() + count;
}
"""

TEMPLATES = HALVES + """
template <typename T> T work(T v, int n) {
  T total = v; auto step = [&](T x) { total += half_of(x); }; for (int i = 0; i < n; i++) step(v); return total;
}
template <typename T, int N> T shifted(T v) { auto add = [=](auto x) { return x + v + T(N); }; return add(v); }
template <typename F> float apply(F f, float a) { return f(a) + 1.0f; }
struct Acc { float s; float run(float v) const { auto twice = [](float x) { return x * 2; }; return twice(v) + s; } };
kernel void run(device float* d [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  Acc a; a.s = 1; float k = d[i];
  auto sq = [&](float x) { if (x > k) return x * k; return x; };
  auto h = [&](float x) { return half_of(x); };
  d[i] = work(k, 3) + float(work(int(i), 2)) + shifted<float, 4>(k) + a.run(2.0f) + h(3.0f)
       + apply(sq, 2.0f) + apply([=](float y) { return y * k; }, 3.0f);
}
"""

PROGRAMS = {"tiles": TILES, "captures": CAPTURES, "templates": TEMPLATES}


def _translate(tmp_path, source, target):
    path = tmp_path / "shader.metal"
    path.write_text("#include <metal_stdlib>\nusing namespace metal;\n" + source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def _kernel(tmp_path, body, target="metal"):
    output = _translate(
        tmp_path,
        "kernel void run(device float* d [[buffer(0)]], uint i [[thread_position_in_grid]]) {"
        + body
        + "}",
        target,
    )
    return re.sub(r"\s+", " ", output)


@pytest.mark.parametrize("program", list(PROGRAMS))
def test_programs_translate_to_metal(tmp_path, program):
    output = _translate(tmp_path, PROGRAMS[program], "metal")
    assert "auto" not in output
    called = set(re.findall(r"\b(\w*_lambda\w*)\(", output))
    defined = set(re.findall(r"\w+ (\w*_lambda\w*)\(", output))
    assert called and called == defined


@pytest.mark.parametrize("program", list(PROGRAMS))
@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_programs_compile(tmp_path, program, target):
    tool, suffix, command = {
        "directx": ("dxc", "hlsl", ["-T", "cs_6_2", "-E", "CSMain"]),
        "opengl": ("glslangValidator", "comp", []),
        "vulkan": ("spirv-as", "spvasm", ["-o", str(tmp_path / "out.bin")]),
    }[target]
    if shutil.which(tool) is None:
        pytest.skip(f"{tool} is not installed")
    shader = tmp_path / f"out.{suffix}"
    shader.write_text(_translate(tmp_path, PROGRAMS[program], target))
    completed = subprocess.run(
        [tool, *command, str(shader)], capture_output=True, text=True
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_a_captured_variable_is_passed_by_reference_only_when_it_changes(tmp_path):
    output = _kernel(
        tmp_path,
        "float s = 0; float k = d[i]; auto add = [&](float x) { s += x * k; }; add(2.0f); d[i] = s;",
    )
    assert "void add_lambda(float x, thread float& s, float k)" in output
    assert "add_lambda(2.0, s, k);" in output


def test_a_copy_keeps_the_value_from_where_the_lambda_stands(tmp_path):
    output = _kernel(
        tmp_path,
        "float k = d[i]; auto by_copy = [=]() { return k; }; auto by_reference = [&]() { return k; };"
        " k += 1; d[i] = by_copy() + by_reference();",
    )
    copy = re.search(r"float (\w+) = k; k \+= 1;", output).group(1)
    assert f"by_copy_lambda({copy}) + by_reference_lambda(k)" in output


def test_named_captures(tmp_path):
    output = _kernel(
        tmp_path,
        "float a = 1, b = 2; auto f = [a, &b](float x) { b += x; return a + b; }; a = 5; d[i] = f(3.0f) + a;",
    )
    assert "f_lambda(float x, thread float& b, float a)" in output
    assert "float f_a = a; a = 5;" in output
    assert "f_lambda(3.0, b, f_a)" in output


def test_deduced_parameters_get_one_function_for_each_type(tmp_path):
    output = _kernel(
        tmp_path,
        "auto twice = [](auto x) { return x + x; };"
        " d[i] = twice(1.5f) + twice(2) + twice(2.5f) + twice(float2(1)).x;",
    )
    assert "float twice_lambda(float x)" in output
    assert "int twice_lambda_2(int x)" in output
    assert "float2 twice_lambda_3(float2 x)" in output
    assert "twice_lambda_4" not in output


def test_calls_in_an_instantiated_template_bind_after_its_lambda(tmp_path):
    output = _translate(tmp_path, TEMPLATES, "metal")
    assert re.search(
        r"step_lambda\(float x, thread float& total\) {\s*total \+= half_of_float\(x\);",
        output,
    )
    assert re.search(
        r"step_lambda_2\(int x, thread int& total\) {\s*total \+= half_of_int\(x\);",
        output,
    )


def test_a_lambda_calls_another_lambda(tmp_path):
    output = _kernel(
        tmp_path,
        "float s = 0; auto add = [&](float x) { s += x; }; auto both = [&](float x) { add(x); add(2 * x); };"
        " both(d[i]); d[i] = s;",
    )
    assert (
        "void both_lambda(float x, thread float& s) { add_lambda(x, s); add_lambda(2 * x, s); }"
        in output
    )


def test_a_name_the_body_declares_is_not_captured(tmp_path):
    output = _kernel(
        tmp_path,
        "float k = 1; auto f = [&](float x) { float r = x; { float k = 2; r += k; } return r; }; d[i] = f(k);",
    )
    assert "float f_lambda(float x)" in output


def test_the_type_of_a_captured_variable_can_be_named(tmp_path):
    source = """
template <typename T, int N> struct Row { using element = T; T v[N]; thread T& at(int j) { return v[j]; } };
template <typename A, typename B> A as_type_of(B value) {
  static_assert(is_same_v<A, float> || is_same_v<A, int>, "An element of a row.");
  return A(value);
}
kernel void run(device float* d [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  Row<float, 2> total; Row<int, 2> counts; auto scale = d[i];
  auto step = [&](int j, auto twice) {
    if constexpr (decltype(twice)::value) counts.at(j) = 2; else counts.at(j) = 1;
    total.at(j) = as_type_of<typename decltype(total)::element>(counts.at(j)) * decltype(scale)(3);
    { Row<int, 2> total; total.at(j) = as_type_of<typename decltype(total)::element>(scale); counts = total; }
  };
  step(0, true_type{}); step(1, false_type{});
  d[i] = total.at(0) + total.at(1) + counts.at(0) + counts.at(1);
}
"""
    output = re.sub(r"\s+", " ", _translate(tmp_path, source, "metal"))
    assert "decltype" not in output
    assert re.search(r"inline float as_type_of\w*float\w*\(int value\)", output)
    assert re.search(r"inline int as_type_of\w*int\w*\(float value\)", output)
    assert "* float(3)" in output


def test_a_reference_parameter_may_refer_to_a_captured_variable(tmp_path):
    output = _kernel(
        tmp_path,
        "float k = 1; auto f = [&](thread float& x) { x = 4; return k; }; d[i] = f(k);",
    )
    assert re.search(
        r"f_lambda\(thread float& x, (?:const )?thread (?:const )?float& k\)", output
    )


@pytest.mark.parametrize(
    "body",
    [
        # The closure itself is copied.
        "auto f = [&](float x) { return x; }; auto g = f; d[i] = g(1.0f);",
        # Another variable hides the captured one at the call.
        "float k = 1; auto f = [&](float x) { return x * k; }; { float k = 2; d[i] = f(k); }",
        # An array copied into the lambda changes afterwards.
        "float w[2] = {1, 2}; auto f = [=](int j) { return w[j]; }; w[0] = 3; d[i] = f(0);",
    ],
)
def test_a_lambda_that_is_not_covered_is_refused(tmp_path, body):
    with pytest.raises(ValueError) as refusal:
        _kernel(tmp_path, body)
    assert "callback" in str(refusal.value) or "lambda" in str(refusal.value).lower()


def test_a_library_keeps_the_template_a_lambda_was_passed_to(tmp_path):
    source = (
        "template <typename F> float apply(F f, float a) { return f(a) + 1.0f; }\n"
        "float use(float k) { return apply([=](float y) { return y * k; }, 3.0f); }\n"
    )
    output = _translate(tmp_path, source, "cgl")
    assert "apply_apply_lambda(3.0f, k)" in output
    assert re.search(r"\bapply\(", output)


def test_visible_declarations_follow_the_blocks():
    text = (
        "void f(device float* d [[buffer(0)]], uint i) { float a = 1, b[2]; for (int j = 0; j < 2; j++) { half a; "
        "HERE; } if (int k = 1) a = 2; THERE; }"
    )
    body = text.index("{") + 1
    here = visible_declarations(text, body, text.index("HERE"))
    assert {"d", "i", "a", "b", "j"} == set(here)
    assert here["a"].type_text == "half"
    assert here["d"].pointer == "*"
    assert here["b"].extents == "[2]"
    there = visible_declarations(text, body, text.index("THERE"))
    assert {"d", "i", "a", "b"} == set(there)
    assert there["a"].type_text == "float"


def test_an_absolute_type_keeps_its_scope_and_return_does_not_declare_a_name():
    text = "::Box a; if (ready) { ::data::Box a; return a; } return a;"
    here = visible_declarations(text, 0, text.index("return") + len("return "))
    there = visible_declarations(text, 0, text.rindex("return") + len("return "))
    assert here["a"].type_text == "::data::Box"
    assert there["a"].type_text == "::Box"


def test_later_declarators_hide_outer_names_only_from_their_own_position():
    text = (
        "ushort x; { constexpr uint first = pick(x, 2), x = 1, last = x; "
        "use(last); } after(x);"
    )
    earlier = visible_declarations(text, 0, text.index("pick"))
    later = visible_declarations(text, 0, text.index("last ="))
    assert earlier["x"].type_text == "ushort"
    assert "last" not in earlier
    assert later["x"].type_text == "constexpr uint"
    assert later["x"].position == earlier["first"].position
    assert later["x"].end == earlier["first"].end
    assert visible_declarations(text, 0, text.index("after"))["x"].type_text == "ushort"


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_later_declarators_keep_outer_types_in_decltype_and_lambda_captures(
    tmp_path, target
):
    source = """
#include <metal_stdlib>
using namespace metal;
inline uint narrow(uint x) {
    ushort old = ushort(x);
    uint result = 0u;
    {
        uint first = uint(decltype(old)(x)), old = 1u;
        result = first + old;
    }
    return result + uint(old);
}
inline uint wide(uint x) {
    uint old = x;
    uint result = 0u;
    {
        ushort first = ushort(([=]() { return old; }()) >> 1u), old = ushort(1);
        result = uint(first) + uint(old);
    }
    return result + old;
}
kernel void probe(device uint* out [[buffer(0)]], const device uint* in [[buffer(1)]]) {
    out[0] = narrow(in[0]);
    out[1] = wide(in[0]);
}
"""
    result, inputs = kernel_values(
        tmp_path, source, target, [("I", [42] * 3), ("I", [70003])], 1
    )
    assert result == [8935, 105005, 42]
    assert inputs == [70003]


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_a_lambda_captures_a_variable_with_an_absolute_type(tmp_path, target):
    source = """
#include <metal_stdlib>
using namespace metal;
namespace data { struct Box { uint value; }; }
inline uint read_box(uint value) {
    ::data::Box box = {value};
    auto next = [&]() { return box.value + 1u; };
    return box.value + next();
}
kernel void probe(device uint* out [[buffer(0)]], const device uint* in [[buffer(1)]]) {
    out[0] = read_box(in[0]);
}
"""
    result, inputs = kernel_values(
        tmp_path, source, target, [("I", [42] * 2), ("I", [70003])], 1
    )
    assert result == [140007, 42]
    assert inputs == [70003]


def test_arguments_split_outside_brackets_and_template_lists():
    assert split_arguments("a, f(b, c), vec<float, 2>(d), x < y") == [
        "a",
        "f(b, c)",
        "vec<float, 2>(d)",
        "x < y",
    ]


def test_repeated_lambda_calls_share_declarations_but_resolve_at_each_position(
    monkeypatch,
):
    from crosstl.backend.Metal.local_lambdas import lift_local_lambdas
    from crosstl.backend.Metal.preprocessor import MetalPreprocessor

    source = """float test(float x) {
  auto same = [](auto v) { return v; };
  float a = same(x);
  { int x = 3; int b = same(x); }
  return same(x);
}"""
    preprocessor = MetalPreprocessor()
    collect = preprocessor._reachability_type_context
    probes = []

    def record(probe, *args, **kwargs):
        probes.append(probe)
        return collect(probe, *args, **kwargs)

    monkeypatch.setattr(preprocessor, "_reachability_type_context", record)
    output = lift_local_lambdas(preprocessor, source)
    assert "inline float same_lambda(float v)" in output
    assert "inline int same_lambda_2(int v)" in output
    assert "float a = same_lambda(x);" in output
    assert "int b = same_lambda_2(x);" in output
    assert "return same_lambda(x);" in output
    # Each generated definition gets its own probe for return type deduction.
    assert len(probes) == len(set(probes)) == 3


def test_unresolved_lambdas_share_analysis_at_distinct_source_positions(monkeypatch):
    from crosstl.backend.Metal.local_lambdas import lift_local_lambdas
    from crosstl.backend.Metal.preprocessor import MetalPreprocessor

    source = """float first(float x) {
  auto go = [](auto a, auto b) { return a + b; };
  return go(x, unknown());
}
int second(int x) {
  auto go = [](auto a, auto b) { return a + b; };
  return go(x, missing());
}
"""
    preprocessor = MetalPreprocessor()
    collect = preprocessor._reachability_type_context
    infer = preprocessor._infer_argument_type
    probes = []
    types = []

    def record(probe, *args, **kwargs):
        probes.append(probe)
        return collect(probe, *args, **kwargs)

    def observe(expression, *args, **kwargs):
        result = infer(expression, *args, **kwargs)
        if expression == "x":
            types.append(str(result))
        return result

    monkeypatch.setattr(preprocessor, "_reachability_type_context", record)
    monkeypatch.setattr(preprocessor, "_infer_argument_type", observe)
    assert lift_local_lambdas(preprocessor, source) == source
    assert types == ["float", "int"]
    assert len(probes) == 1
    assert probes[0].startswith(source)


def test_lambda_in_an_instantiated_kernel_sees_the_units_type_aliases():
    from crosstl.backend.Metal.local_lambdas import lift_local_lambdas
    from crosstl.backend.Metal.preprocessor import MetalPreprocessor

    # A materialized specialization can precede the header that defines its aliases.
    source = """void test(const device Weight* k) {
  auto local = k + 1;
  auto go = [](auto x) -> int { return int(x[0]); };
  int n = go(local);
}
typedef float Weight;
"""
    result = lift_local_lambdas(MetalPreprocessor(), source)
    assert "inline int go_lambda(const device float* x)" in result
    assert "int n = go_lambda(local);" in result


@pytest.mark.parametrize(
    "keyword", ["if", "for", "while", "switch", "if  \t constexpr", "if\nconstexpr"]
)
def test_control_declarations_end_at_their_statement(keyword):
    header = "int n = 2; n; --n" if keyword == "for" else "int n = 2"
    text = f"{keyword} \t({header}) {{ use(n); }} after();"
    assert visible_declarations(text, 0, text.index("use"))["n"].type_text == "int"
    assert "n" not in visible_declarations(text, 0, text.index("after"))


def test_only_control_headers_and_lambda_parameters_need_parenthesis_scans(monkeypatch):
    from crosstl.backend.Metal import local_scope_declarations as scopes

    seen = []
    original = scopes.matching_close

    def track(text, opening):
        if text[opening] == "(":
            seen.append(opening)
        return original(text, opening)

    monkeypatch.setattr(scopes, "matching_close", track)
    text = (
        "fn(other(x)); gift(x); _if(x); before_if(x); xwhile(x); "
        "dispatch(forward(x)); " * 64
        + "if constexpr (int flag = 1) { auto twice = [=] (int value) { return value + flag; }; }"
    )
    visible = scopes.visible_declarations(text, 0, text.index("return"))
    assert {"value", "flag"} <= visible.keys()
    assert seen == [text.index("(int flag"), text.index("(int value")]


def test_independent_callers_share_one_type_scan_and_keep_distinct_helpers(monkeypatch):
    from crosstl.backend.Metal.local_lambdas import lift_local_lambdas
    from crosstl.backend.Metal.preprocessor import MetalPreprocessor

    source = """int go_lambda_2(int x) { return x; }
float first(float x) {
  auto go = [](auto a) -> float { return a + 1; };
  return go(x);
}
int second(int x) {
  auto go = [](auto a) -> int { return a - 2; };
  return go(x);
}
void third(const device Weight* k) {
  auto local = k + 1;
  auto go = [](auto x) -> int { return int(x[0]); };
  int n = go(local);
}
typedef float Weight;
"""
    preprocessor = MetalPreprocessor()
    collect = preprocessor._reachability_type_context
    probes = []

    def record(probe, *args, **kwargs):
        probes.append(probe)
        return collect(probe, *args, **kwargs)

    monkeypatch.setattr(preprocessor, "_reachability_type_context", record)
    result = lift_local_lambdas(preprocessor, source)
    assert "inline float go_lambda(float a)" in result
    assert "inline int go_lambda_3(int a)" in result
    assert "inline int go_lambda_4(const device float* x)" in result
    assert "return go_lambda(x);" in result
    assert "return go_lambda_3(x);" in result
    assert "int n = go_lambda_4(local);" in result
    assert "int go_lambda_2(int x) { return x; }" in result
    assert len(probes) == 1


def test_unresolved_callers_keep_their_text_without_reserving_helper_names():
    from crosstl.backend.Metal.local_lambdas import lift_local_lambdas
    from crosstl.backend.Metal.preprocessor import MetalPreprocessor

    unresolved = """int unresolved() {
  auto go = [](auto v) -> int { return v; };
  return go(missing());
}"""
    source = (
        """int first(int x) {
  auto go = [](auto v) -> int { return v + 1; };
  return go(x);
}
"""
        + unresolved
        + """
int last(int x) {
  auto go = [](auto v) -> int { return v + 2; };
  return go(x);
}
"""
    )
    result = lift_local_lambdas(MetalPreprocessor(), source)
    assert unresolved in result
    assert "return go_lambda(x);" in result
    assert "return go_lambda_2(x);" in result
    assert result.count("inline int go_lambda") == 2


@pytest.mark.parametrize(
    "expression",
    [
        "[=] { return x + 2; }()",
        "[&](int n) { return n + x; }(2)",
        "[](int n) { return n + 2; }(x)",
    ],
)
def test_return_can_touch_the_lambda_capture(tmp_path, expression):
    def translated(gap):
        return _translate(
            tmp_path,
            "int chosen(int x) { return" + gap + expression + "; }"
            "kernel void run(device int* dst [[buffer(0)]]) { dst[0] = chosen(4); }",
            "metal",
        )

    expected = translated(" ")
    assert "return invoked_lambda(" in expected
    assert translated("") == expected


def test_spaced_array_initializers_are_not_lambda_captures():
    from crosstl.backend.Metal.local_lambdas import _lambda_expressions

    source = "int a [2] {1, 2}; int myreturn [1] {3}; int b[2] [1] {{1}, {2}}; return  [=]{ return a[0]; }();"
    expressions = list(_lambda_expressions(source, source))
    assert [item.start for item in expressions] == [source.index("[=]")]
