"""A device trap in one kernel must not rule out the rest of a library."""

import pytest

import crosstl
from crosstl.translator.semantics.device_traps import DeviceTrapUnsupportedError

LIBRARY = """
__device__ void stop(const char *file, int line) {
    printf("%s:%d: unsupported launch\\n", file, line);
    __trap();
}
__global__ void unsupported(int *out) {
    stop(__FILE__, __LINE__);
    return;
}
__global__ void good(int *out) { out[0] = 7; }
"""


def translate(tmp_path, source, suffix, target, **options):
    path = tmp_path / ("input" + suffix)
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False, **options)


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize(
    "target", ["vulkan", "directx", "opengl", "slang", "metal", "wgsl"]
)
def test_report_the_trapping_entry(tmp_path, suffix, target):
    source = "__global__ void bad(int *out){ __trap(); }"
    with pytest.raises(DeviceTrapUnsupportedError) as caught:
        translate(tmp_path, source, suffix, target)
    assert caught.value.kernel == "bad"
    assert caught.value.code == f"project.translate.{target}-device-trap-unsupported"
    assert caught.value.missing_capabilities == (f"{target}.device-trap",)


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", ["directx", "vulkan", "opengl"])
def test_only_selected_entries_matter(tmp_path, suffix, target):
    with pytest.raises(DeviceTrapUnsupportedError, match="unsupported.*__trap"):
        translate(tmp_path, LIBRARY, suffix, target, entry_point="unsupported")
    result = translate(tmp_path, LIBRARY, suffix, target, entry_point="good")
    assert "7" in result and "__trap" not in result


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", ["cuda", "hip", "cgl"])
def test_native_and_intermediate_traps_survive(tmp_path, suffix, target):
    assert "__trap()" in translate(tmp_path, LIBRARY, suffix, target)


def test_inactive_trap_does_not_block_translation(tmp_path):
    source = "__global__ void good(int *out){ if(0) { __trap(); } out[0]=7; }"
    result = translate(tmp_path, source, ".cu", "vulkan")
    assert "__trap" not in result and "OpStore" in result


def test_unused_helper_is_omitted_when_selecting_a_kernel(tmp_path):
    source = "__device__ void stop(){ __trap(); } __global__ void good(int *out){ out[0]=7; }"
    result = translate(tmp_path, source, ".cu", "vulkan", entry_point="good")
    assert "__trap" not in result and "OpStore" in result


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_user_function_named_like_the_intrinsic(tmp_path, suffix):
    source = """
__device__ int __trap() { return 11; }
__global__ void good(int *out){ __trap(); out[0]=__trap(); }
"""
    result = translate(tmp_path, source, suffix, "directx")
    assert "11" in result and "out" in result


def test_a_trap_after_a_conditional_return_is_not_unconditional(tmp_path):
    from crosstl.translator.codegen.spirv_values import SPIRVBuiltinLoweringError

    source = """
__device__ void check(int x){ if (x) { return; } __trap(); }
__global__ void k(int *out){ check(out[0]); out[0]=7; }
"""
    with pytest.raises(SPIRVBuiltinLoweringError, match="__trap"):
        translate(tmp_path, source, ".cu", "vulkan")
