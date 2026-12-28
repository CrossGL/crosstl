"""OpenCL printf is a status-bearing operation only when requested explicitly."""

import pytest

import crosstl
from crosstl.backend.OpenCL.OpenCLCrossGLCodeGen import (
    OpenCLPrintfValueUnsupportedError,
)
from crosstl.translator.codegen.opencl_refusals import OpenCLLoweringRefused
from crosstl.translator.semantics.debug_printf import DebugPrintfValueUnsupportedError

from .opencl_check import translate


def _kernel(statements):
    return (
        "shader P { compute { buffer int* outp; void main() { " + statements + " } } }"
    )


@pytest.mark.parametrize(
    "call, expected",
    [
        (
            r'printf("text %% %d %f\n", -1, 0.5)',
            r'printf("text %% %d %f\n", (-1), 0.5f)',
        ),
        (r'printf("a\t\"b\"\\c\n")', r'printf("a\t\"b\"\\c\n")'),
        (r'printf("%s %x", "hello", 17u)', r'printf("%s %x", "hello", 17u)'),
        (r'printf("val=%.1v2f", vec2(1.0, 2.0))', 'printf("val=%.1v2hlf", '),
        (r'opencl_printf("%+v2hld", ivec2(1, -2))', 'printf("%+v2hld", '),
        (r'opencl_printf("%.2v3hlf", vec3(1.0))', 'printf("%.2v3hlf", '),
        (r'opencl_printf("%08x %c", 3u, 90)', 'printf("%08x %c", 3u, 90)'),
    ],
)
def test_printf_translates_scalar_and_vector_arguments(tmp_path, call, expected):
    code = translate(tmp_path, _kernel(call + ";"), "print.cgl")
    assert expected in code
    assert "opencl_printf(" not in code


@pytest.mark.parametrize(
    "call",
    [
        "opencl_printf()",
        "opencl_printf(9)",
        'opencl_printf("%f", 3)',
        'opencl_printf("%d", 3.5)',
        'opencl_printf("%d")',
        'opencl_printf("extra", 1)',
        'opencl_printf("%n", 0)',
        'opencl_printf("%+s", "text")',
        'opencl_printf("%.2c", 65)',
        'opencl_printf("%#d", 1)',
        'opencl_printf("%*d", 1, 2)',
        'opencl_printf("%v2f", vec2(0.0))',
        'opencl_printf("%v3hlf", vec2(0.0))',
        'opencl_printf("%v2hld", vec2(0.0))',
        'opencl_printf("%hld", 1)',
        'opencl_printf("%s", 4)',
        r'opencl_printf("nul\0")',
        r'opencl_printf("\q")',
    ],
)
def test_invalid_printf_is_refused_before_emission(tmp_path, call):
    with pytest.raises(OpenCLLoweringRefused, match="printf"):
        translate(tmp_path, _kernel(call + ";"), "bad.cgl")


def test_ordinary_debug_printf_still_has_no_value(tmp_path):
    with pytest.raises(DebugPrintfValueUnsupportedError):
        translate(tmp_path, _kernel('outp[0] = printf("hello");'), "status.cgl")


def test_opencl_printf_is_only_a_builtin_on_its_own_target(tmp_path):
    native = tmp_path / "log.cl"
    native.write_text('kernel void k(global int* o) { o[0] = printf("ok"); }')
    for backend in ("vulkan", "opengl", "directx", "cuda"):
        with pytest.raises(OpenCLPrintfValueUnsupportedError):
            crosstl.translate(str(native), backend=backend)
    exported = crosstl.translate(str(native), backend="cgl")
    assert 'opencl_printf("ok")' in exported
    for source, name in ((native.read_text(), "log.cl"), (exported, "log.cgl")):
        code = translate(tmp_path, source, name)
        assert 'o[0] = printf("ok");' in code


def test_user_function_named_printf_takes_precedence(tmp_path):
    source = """
    int printf(int v) { return v + 1; }
    kernel void k(global int* o) { o[0] = printf(2); }
    """
    code = translate(tmp_path, source, "local.cl")
    assert "o[0] = printf_(2);" in code
