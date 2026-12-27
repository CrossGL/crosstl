"""C's ``assert`` in CUDA and HIP kernels: ``NDEBUG`` removes it, CUDA and HIP output keep it, other targets refuse."""

import pytest

import crosstl
from crosstl.translator.semantics.declared_functions import AssertionUnsupportedError
from tools.coverage import validators

KERNEL = """extern "C" __global__ void k(int* a) {
    assert(a[0] > 1);
    if (a[1]) assert(a[1] > 3); else a[1] = 2;
    a[0] = 2;
}
"""
HEADER = "#include <cassert>\n"
OFF = "#define NDEBUG\n"
TARGETS = ["metal", "directx", "opengl", "vulkan", "wgsl", "slang", "opencl"]


def _translate(tmp_path, source, target, suffix="cu", **options):
    path = tmp_path / f"kernel.{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False, **options)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize("target", TARGETS)
def test_an_assertion_is_refused_by_name(tmp_path, target, suffix):
    with pytest.raises(AssertionUnsupportedError, match="NDEBUG"):
        _translate(tmp_path, HEADER + KERNEL, target, suffix)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize("target", [*TARGETS, "cuda", "hip", "rust", "mojo"])
def test_ndebug_leaves_the_assertions_out(tmp_path, target, suffix):
    assert "assert" not in _translate(
        tmp_path, OFF + HEADER + KERNEL, target, suffix
    ).replace("static_assert", "")
    _translate(tmp_path, HEADER + KERNEL, target, suffix, defines={"NDEBUG": "1"})


def test_each_inclusion_looks_at_ndebug_again(tmp_path):
    source = OFF + HEADER + "#undef NDEBUG\n" + HEADER + KERNEL
    with pytest.raises(AssertionUnsupportedError):
        _translate(tmp_path, source, "metal")


def test_a_macro_of_the_program_named_assert_is_kept(tmp_path):
    source = "#define assert(e) a[2] = (e)\n" + KERNEL
    code = _translate(tmp_path, source, "opengl", defines={"NDEBUG": "1"})
    assert "[2] =" in code


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_cuda_and_hip_output_keep_the_assertion(tmp_path, target):
    code = _translate(tmp_path, HEADER + KERNEL, target)
    assert code.count("assert(") == 2
    if target == "cuda":
        assert "#include <cassert>" in code
        assert "<cassert>" not in _translate(tmp_path, OFF + HEADER + KERNEL, target)
    if validators.available(target):
        verdict = validators.validate(target, code, "compute")
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize(
    "target, spelling",
    [
        ("rust", "assert!((a[0] != 0))"),
        ("mojo", 'debug_assert[assert_mode="safe"]((a[0] != 0))'),
    ],
)
def test_rust_and_mojo_output_write_their_own_assertion(tmp_path, target, spelling):
    code = _translate(tmp_path, HEADER + KERNEL.replace("a[0] > 1", "a[0]"), target)
    assert spelling in code
    if validators.available(target):
        verdict = validators.validate(target, code, "compute")
        assert verdict.accepted, verdict.log
