"""Explicit specializations of function templates replace the body of their primary template ([temp.expl.spec]/12)."""

import re

import pytest

import crosstl

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
KERNEL = (
    "kernel void run(device float2* A [[buffer(0)]], device float* B [[buffer(1)]], "
    "uint i [[thread_position_in_grid]])"
)
SPECIALIZED = "float2(a.x, 0.25f)"
TARGETS = ["metal", "directx", "opengl"]


def translate(tmp_path, source, backend):
    path = tmp_path / "kernel.metal"
    path.write_text(HEADER + source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def body_called_by(output, target):
    """The body of the function that the assignment to ``target`` calls."""
    call = re.search(rf"{re.escape(target)} = (\w+)\(", output)
    assert call is not None, output
    definition = re.search(rf"\b{call.group(1)}\([^()]*\) \{{(.*?)\n\}}", output, re.S)
    assert definition is not None, output
    return definition.group(1)


def conj(scope="", arguments="<float2>"):
    functions = f"""
template <typename T> inline T conj(T a) {{ return a; }}
template <> inline float2 conj{arguments}(float2 a) {{ return {SPECIALIZED}; }}
"""
    return f"namespace {scope} {{{functions}}}\n" if scope else functions


@pytest.mark.parametrize("backend", TARGETS)
@pytest.mark.parametrize("arguments", ["<float2>", "<>", ""])
@pytest.mark.parametrize("scope", ["", "lib"])
def test_calls_reach_a_specialization(tmp_path, scope, arguments, backend):
    name = f"{scope}::conj" if scope else "conj"
    output = translate(
        tmp_path,
        conj(scope, arguments) + f"""{KERNEL} {{
  A[0] = {name}(A[i]);
  A[1] = {name}<float2>(A[i]);
  B[0] = {name}(B[i]);
}}""",
        backend,
    )
    assert "0.25" in body_called_by(output, "A[0]")
    assert "0.25" in body_called_by(output, "A[1]")
    assert "0.25" not in body_called_by(output, "B[0]")


@pytest.mark.parametrize("backend", TARGETS)
def test_an_instantiated_caller_reaches_a_specialization(tmp_path, backend):
    output = translate(
        tmp_path,
        conj("lib") + """
template <typename T>
kernel void run(device T* A [[buffer(0)]], uint i [[thread_position_in_grid]]) { A[0] = lib::conj(A[i]); }
template [[host_name("run_float2")]] kernel void run<float2>(device float2*, uint);
""",
        backend,
    )
    array = re.search(r"(\w*A\[0\]) = conj", output)
    assert "0.25" in body_called_by(output, array.group(1))


@pytest.mark.parametrize("backend", TARGETS)
@pytest.mark.parametrize("scope", ["", "lib"])
def test_overloaded_primaries_keep_their_specializations_apart(
    tmp_path, scope, backend
):
    functions = """
template <typename T> inline T conj(T a) { return a; }
template <typename T> inline T conj(T a, T b) { return a + b; }
template <> inline float2 conj(float2 a) { return float2(a.x, 0.25f); }
template <> inline float2 conj(float2 a, float2 b) { return float2(a.x, 0.75f); }
"""
    name = "conj"
    if scope:
        functions, name = f"namespace {scope} {{{functions}}}\n", f"{scope}::conj"
    output = translate(
        tmp_path,
        functions + f"""{KERNEL} {{
  A[0] = {name}(A[i]);
  A[1] = {name}(A[i], A[2]);
  B[0] = {name}(B[i]);
  B[1] = {name}(B[i], B[2]);
}}""",
        backend,
    )
    definitions = dict(re.findall(r"\b(conj\w*\([^()]*\)) \{(.*?)\n\}", output, re.S))
    one = [body for head, body in definitions.items() if "2 a)" in head]
    two = [body for head, body in definitions.items() if "2 b)" in head]
    assert len(one) == 1 and "0.25" in one[0], output
    assert len(two) == 1 and "0.75" in two[0], output


@pytest.mark.parametrize("backend", TARGETS)
def test_specializations_that_only_their_results_tell_apart(tmp_path, backend):
    output = translate(
        tmp_path,
        f"""
namespace lib {{
template <typename T> T from_bool(bool b) {{ return T(b); }}
template <> inline float from_bool(bool b) {{ return b ? 0.5f : 0.0f; }}
template <> inline float2 from_bool(bool b) {{ return float2(b ? 0.25f : 0.0f, 0.0f); }}
}}
{KERNEL} {{
  A[0] = lib::from_bool<float2>(i > 3);
  B[0] = lib::from_bool<float>(i > 4);
}}""",
        backend,
    )
    assert "0.25" in body_called_by(output, "A[0]")
    assert "0.5" in body_called_by(output, "B[0]")


@pytest.mark.parametrize("backend", ["directx", "opengl"])
def test_deduced_and_explicit_calls_of_one_namespaced_template(tmp_path, backend):
    # The explicit call's copy used to remove the template that the deduced call still needed.
    output = translate(
        tmp_path,
        f"""
namespace lib {{ template <typename T> inline T twice(T a) {{ return a + a; }} }}
{KERNEL} {{
  A[0] = lib::twice(A[i]);
  A[1] = lib::twice<float2>(A[i]);
}}""",
        backend,
    )
    assert "a + a" in body_called_by(output, "A[0]")
    assert "a + a" in body_called_by(output, "A[1]")
