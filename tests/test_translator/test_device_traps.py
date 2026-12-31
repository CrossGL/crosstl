"""A device trap in one kernel must not rule out the rest of a library."""

import pytest

import crosstl
from crosstl.translator.semantics.device_traps import DeviceTrapUnsupportedError

STOP = """
__device__ void stop(const char *file, int line) {
    printf("%s:%d: unsupported launch\\n", file, line);
    __trap();
}
"""

LIBRARY = STOP + """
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
    assert caught.value.other_entry is None
    assert "specialization" in str(caught.value)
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


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_a_trapping_library_needs_no_intermediate_parse(tmp_path, suffix, monkeypatch):
    from crosstl.translator.source_registry import (
        SOURCE_REGISTRY,
        register_default_sources,
    )

    register_default_sources()
    spec = SOURCE_REGISTRY.get("cgl")
    parse = type(spec).parse

    def original_only(self, *args, **kwargs):
        if self is spec:
            pytest.fail(
                "a whole library with a proven trap need not be rendered and reparsed"
            )
        return parse(self, *args, **kwargs)

    monkeypatch.setattr(type(spec), "parse", original_only)
    with pytest.raises(DeviceTrapUnsupportedError, match="unsupported.*__trap"):
        translate(tmp_path, LIBRARY, suffix, "vulkan")


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_selected_and_native_imports_survive_a_whole_library_refusal(tmp_path, suffix):
    with pytest.raises(DeviceTrapUnsupportedError, match="unsupported.*__trap"):
        translate(tmp_path, LIBRARY, suffix, "directx")
    assert "__trap()" in translate(tmp_path, LIBRARY, suffix, "cuda")
    selected = translate(tmp_path, LIBRARY, suffix, "vulkan", entry_point="good")
    assert "__trap" not in selected and "OpStore" in selected
    # A cached import still needs the semantic check on the full library.
    with pytest.raises(DeviceTrapUnsupportedError, match="unsupported.*__trap"):
        translate(tmp_path, LIBRARY, suffix, "opengl")


TEMPLATES = STOP + """
template<int Width> __global__ void scale(int *out) {
    if (Width % 16 != 0) {
        stop(__FILE__, __LINE__);
        return;
    }
    out[0] = Width;
}
template __global__ void scale<16>(int *);
template __global__ void scale<24>(int *);
"""


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_only_the_unsupported_specialization_traps(tmp_path, suffix):
    with pytest.raises(DeviceTrapUnsupportedError) as error:
        translate(tmp_path, TEMPLATES, suffix, "vulkan")
    assert error.value.kernel == "scale_24"
    assert error.value.other_entry == "scale_16"
    assert "entry_point='scale_16'" in str(error.value)
    code = translate(tmp_path, TEMPLATES, suffix, "vulkan", entry_point="scale_16")
    assert "OpStore" in code and "__trap" not in code
    with pytest.raises(DeviceTrapUnsupportedError) as selected:
        translate(tmp_path, TEMPLATES, suffix, "vulkan", entry_point="scale_24")
    assert selected.value.code == error.value.code
    assert selected.value.kernel == error.value.kernel
    assert selected.value.other_entry is None


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_trap_diagnostic_skips_other_trapping_kernels(tmp_path, suffix):
    library = """
__global__ void bad(int *out) { __trap(); }
__global__ void also_bad(int *out) { __trap(); }
__global__ void store(int *out) { out[0] = 17; }
"""
    with pytest.raises(DeviceTrapUnsupportedError) as error:
        translate(tmp_path, library, suffix, "metal")
    assert error.value.kernel == "bad"
    assert error.value.other_entry == "store"
    assert "entry_point='store'" in str(error.value)
    code = translate(
        tmp_path, library, suffix, "metal", entry_point=error.value.other_entry
    )
    assert "17" in code and "__trap" not in code and "also_bad" not in code

    with pytest.raises(DeviceTrapUnsupportedError) as only_traps:
        translate(tmp_path, library.split("__global__ void store")[0], suffix, "metal")
    assert only_traps.value.kernel == "bad"
    assert only_traps.value.other_entry is None
    assert "entry_point=" not in str(only_traps.value)
