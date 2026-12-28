"""OpenCL C device variables have program lifetime without hidden host arguments."""

import pytest

from crosstl.translator.codegen.opencl_refusals import OpenCLLoweringRefused

from .opencl_check import translate


@pytest.mark.parametrize(
    "declaration, spelling",
    [
        ("var<device> storage: array<f32, 64>;", "__global float storage[64];"),
        ("device int storage[4] = {3, -1};", "__global int storage[4] = {3, (-1)};"),
        ("device int storage = int(3.0);", "__global int storage = ((int)(3.0f));"),
        ("device vec2 storage = vec2(1.0, 2.0);", "__global float2 storage = "),
        ("device mat2 storage = mat2(1.0);", "__global cgl_float2x2 storage = "),
        ("device Record storage;", "__global Record storage;"),
        ("device volatile int storage;", "volatile __global int storage;"),
        ("static device int storage;", "static __global int storage;"),
        ("const int N = 4; device int storage = N;", "__global int storage = N;"),
    ],
)
def test_plain_values_have_program_storage(tmp_path, declaration, spelling):
    code = translate(
        tmp_path,
        """
    shader P {
        struct Record { int count; };
    """
        + declaration
        + """
        compute {
            buffer int* outp;
            void main() { outp[0] = 1; }
        }
    }
    """,
        "program.cgl",
    )
    assert spelling in code.partition("__kernel")[0]
    assert "void compute_main(__global int* outp)" in code


def test_stage_variables_are_distinct_across_entries(tmp_path):
    stage = """compute ENTRY {
        device int count = 1;
        buffer int* outp;
        void main() { outp[0] = count++; outp[1] = total++; }
    }"""
    code = translate(
        tmp_path,
        "shader P { device int total = 7;"
        + "".join(stage.replace("ENTRY", name) for name in ("first", "second"))
        + "}",
        "entries.cgl",
    )
    assert code.count("__global int total = 7;") == 1
    for name in ("first", "second"):
        assert f"__global int cgl_device_{len(name)}_{name}_count = 1;" in code
        assert f"void {name}(__global int* outp)" in code
        assert code.count(f"cgl_device_{len(name)}_{name}_count") == 2


def test_imported_global_and_helper_need_no_extra_argument(tmp_path):
    code = translate(
        tmp_path,
        """
    global int values[4] = {2, 3};
    int take(uint i) { return values[i]++; }
    kernel void first(global int* outp) { outp[0] = take(0); }
    kernel void second(global int* outp) { outp[0] = take(1); }
    """,
        "program.cl",
    )
    assert code.count("__global int values[4] = {2, 3};") == 1
    assert "int take(uint i)" in code
    assert code.count("(__global int* outp)") == 2


@pytest.mark.parametrize(
    "expression",
    ["int(gl_GlobalInvocationID.x)", "other", "read_value()", "int(sqrt(3.0))"],
)
def test_program_storage_has_no_runtime_initializer(tmp_path, expression):
    with pytest.raises(OpenCLLoweringRefused, match="constant initializer"):
        translate(
            tmp_path,
            """
        shader P {
            int read_value() { return 3; }
            device int other = 4;
            device int storage = """
            + expression
            + """;
            compute {
                buffer int* outp;
                void main() { outp[0] = storage; }
            }
        }""",
            "initializer.cgl",
        )
