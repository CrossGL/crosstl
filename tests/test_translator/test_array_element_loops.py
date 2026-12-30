"""``for e in a`` over the elements of an array, on the targets whose generators only count to an integer."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.semantics.array_element_loops import ArrayElementLoopError
from tests.metal_compiler import compile_where_available
from tests.test_translator.test_range_bindings import CASES
from tests.test_translator.test_slang_value_resizes import run_compute, run_tool
from tools.coverage import execution, validators

INDEXED = ("vulkan", "wgsl", "slang", "cuda", "hip", "rust", "mojo")
# These two write a buffer or read a global, so they do not fit in the helper that a host compiler can run.
HELPER_CASES = sorted(set(CASES) - {"reference_return", "global_subarray"})


def _metal(case):
    declarations, loop, result, expected = CASES[case]
    return (
        f"""#include <metal_stdlib>
using namespace metal;
uint increment(uint value) {{ return value + 1u; }}
void increment_copy(thread uint& value) {{ value += 1u; }}
float looped() {{
    {declarations}
    {loop}
    return {result};
}}
kernel void probe(device float* results [[buffer(0)]]) {{ results[1] = looped(); }}
""",
        expected,
    )


def _translate(tmp_path, source, backend, extension="cgl"):
    path = tmp_path / f"loops.{extension}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("backend", ("vulkan", "wgsl", "slang"))
@pytest.mark.parametrize("case", HELPER_CASES)
def test_loops_give_the_values_of_the_source_on_vulkan(tmp_path, case, backend):
    source, expected = _metal(case)
    code = _translate(tmp_path, source, backend, "metal")
    language = {"vulkan": "spirv"}.get(backend, backend)
    if not (validators.available(language) and validators.command("spirv-as")):
        pytest.skip(f"no {language} compiler is installed")
    assembly = execution.as_spirv(language, code)
    assert assembly, code
    text, binary = tmp_path / "out.spvasm", tmp_path / "out.spv"
    text.write_text(assembly, encoding="utf-8")
    run_tool(["spirv-as", "--target-env", "spv1.3", str(text), "-o", str(binary)])
    (results,) = run_compute(tmp_path, binary, [("f", [9.0, 9.0, 9.0])])
    assert results == [9, expected, 9]


@pytest.mark.parametrize("backend", ("cuda", "hip"))
@pytest.mark.parametrize("case", HELPER_CASES)
def test_loops_give_the_values_of_the_source_in_host_cpp(tmp_path, case, backend):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("no C++ compiler is installed")
    source, expected = _metal(case)
    code = _translate(tmp_path, source, backend, "metal")
    lines = [line for line in code.splitlines() if not line.startswith("#")]
    program = tmp_path / "probe.cpp"
    program.write_text(
        "#include <cstdio>\ntypedef unsigned int uint;\n"
        "#define __device__\n#define __global__\n#define __host__\n#define __forceinline__\n"
        + "\n".join(lines)
        + '\nint main() { std::printf("%g", looped()); }\n',
        encoding="utf-8",
    )
    run_tool([compiler, "-std=c++17", "-w", str(program), "-o", str(tmp_path / "p")])
    ran = subprocess.run(
        [str(tmp_path / "p")], capture_output=True, text=True, check=True
    )
    assert float(ran.stdout) == expected


@pytest.mark.parametrize("case", HELPER_CASES)
def test_loops_give_the_values_of_the_source_in_rust(tmp_path, case):
    rustc = shutil.which("rustc")
    if rustc is None:
        pytest.skip("rustc is not installed")
    source, expected = _metal(case)
    code = _translate(tmp_path, source, "rust", "metal")
    kept = []
    for line in code[: code.index("#[spirv(compute")].splitlines():
        if not line.startswith(("#!", "use ", "//")):
            kept.append(line)
    program = tmp_path / "probe.rs"
    program.write_text(
        "\n".join(kept) + '\nfn main() { println!("{}", looped()); }\n',
        encoding="utf-8",
    )
    binary = str(tmp_path / "probe")
    run_tool([rustc, "--edition", "2021", "-A", "warnings", str(program), "-o", binary])
    ran = subprocess.run([binary], capture_output=True, text=True, check=True)
    assert float(ran.stdout) == expected


def _kernel(body, declarations=""):
    return f"""shader Loops {{
    {declarations}
    compute {{
        layout(local_size_x = 1) in;
        RWStructuredBuffer<float> o @binding(0);
        void main() {{ {body} }}
    }}
}}"""


@pytest.mark.parametrize("backend", (*INDEXED, "opencl"))
def test_crossgl_loop_indexes_the_array(tmp_path, backend):
    code = _translate(
        tmp_path,
        _kernel("float a[3]; float s = 0.0; for e in a { s += e; } o[0] = s;"),
        backend,
    )
    if backend == "vulkan":
        assert "OpSLessThan" in code
        assert "OpAccessChain" in code
        return
    assert "a[e_index" in code or "a[Int(e_index)]" in code
    assert "e_index < 3" in code


COUNTING = (
    "int n = 3; float s = 0.0; for i in n { n = 9; s += float(i); } "
    "for j in 1..4 { s += float(j); } for k in n..=n + 1 { s += float(k); } o[0] = s;"
)


@pytest.mark.parametrize("backend", INDEXED)
def test_counting_loops_are_not_indexed(tmp_path, backend):
    assert "_index" not in _translate(tmp_path, _kernel(COUNTING), backend)


def test_wgsl_counting_loops_give_the_values(tmp_path):
    code = _translate(tmp_path, _kernel(COUNTING), "wgsl")
    if not (validators.available("wgsl") and validators.command("spirv-as")):
        pytest.skip("no WGSL compiler is installed")
    text, binary = tmp_path / "out.spvasm", tmp_path / "out.spv"
    text.write_text(execution.as_spirv("wgsl", code), encoding="utf-8")
    run_tool(["spirv-as", "--target-env", "spv1.3", str(text), "-o", str(binary)])
    (results,) = run_compute(tmp_path, binary, [("f", [0.0])])
    assert results == [0 + 1 + 2 + 1 + 2 + 3 + 9 + 10]


def test_opencl_counting_loops_evaluate_their_end_once(tmp_path):
    code = _translate(tmp_path, _kernel(COUNTING), "opencl")
    assert "int i_end = n;" in code
    assert "for (int i = 0; i < i_end; i++)" in code
    assert "for (int j = 1; j < 4; j++)" in code


@pytest.mark.parametrize("backend", ("cuda", "slang", "vulkan", "wgsl"))
def test_array_sized_by_a_constant_and_a_name_hidden_in_the_body(tmp_path, backend):
    code = _translate(
        tmp_path,
        _kernel(
            "float a[N]; float s = 0.0; "
            "for e in a { s += e; { float a = 2.0; float e = a; s += e; } } o[0] = s;",
            "const int N = 4;",
        ),
        backend,
    )
    assert "length()" not in code
    if backend == "cuda":
        assert "float a_1 = 2.0" in code
        assert "float e_1 = a_1" in code


@pytest.mark.parametrize("backend", INDEXED)
@pytest.mark.parametrize("value", ("o", "f", "v"))
def test_other_values_are_refused(tmp_path, backend, value):
    source = _kernel(
        f"float f = 2.0; vec3 v = vec3(1.0); float s = 0.0; for e in {value} {{ s += 1.0; }} o[0] = s;"
    )
    with pytest.raises(ArrayElementLoopError, match="for e in"):
        _translate(tmp_path, source, backend)


METAL_PARAMETERS = """#include <metal_stdlib>
using namespace metal;
float total(thread const float (&v)[3]) { float s = 0; for (float x : v) s += x; return s; }
void grow(thread float (&v)[3]) { for (thread float& x : v) x += 1; }
float sum(array<float, 3> v) { float s = 0; for (float x : v) s += x; return s; }
kernel void f(device float* o [[buffer(0)]]) {
    float a[3] = {1, 2, 3};
    grow(a);
    array<float, 3> b = {{4, 5, 6}};
    o[0] = total(a);
    o[1] = sum(b);
    for (float x : a) o[2] += x;
}
"""


def test_metal_loops_over_array_parameters_use_an_index(tmp_path):
    """An array parameter is a pointer in Metal, and a range-based ``for`` takes none."""
    code = _translate(tmp_path, METAL_PARAMETERS, "metal", "metal")
    assert re.findall(r"for \(([^;)]*) : (\w+)\)", code) == [("float x", "a")]
    assert re.search(r"v\[(\w+)\] \+= 1;", code)
    compile_where_available(tmp_path, code)
