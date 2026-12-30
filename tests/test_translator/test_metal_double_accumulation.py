"""Accumulate binary64 buffer elements without re-evaluating the destination."""

import shutil

import pytest

from crosstl import _crosstl as ct
from crosstl.translator.codegen import get_codegen
from crosstl.translator.codegen.metal_refusals import MetalLoweringRefused

from .test_byte_address_buffers import _run_metal
from .test_memory_views import _run, _vulkan_runtime
from .test_metal_double_addition import _example
from .test_metal_double_conversions import _translate

SOURCE = """
extern "C" __global__ void accumulate(const double *a, const double *b, double *dst) {
    const unsigned i = threadIdx.x + 1;
    const unsigned k = i + 64;
    dst[i] = a[i];
    dst[k] = a[i];
    dst[i] += b[i];
    dst[k] -= b[i];
}
"""


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_accumulation_saves_indices_at_the_store(tmp_path, suffix):
    code = _translate(tmp_path, suffix, SOURCE)
    assert "const device uint64_t* b" in code and "device uint64_t* dst" in code
    assert code.count("uint64_t cgl_binary64_add(") == 1
    assert "double" not in code and "float(" not in code
    for name, source, subtract in (
        ("cgl_binary64_index", "i", "false"),
        ("cgl_binary64_index_1", "k", "true"),
    ):
        saved = f"uint {name} = {source};"
        updated = f"dst[{name}] = cgl_binary64_add(dst[{name}], b[i], {subtract});"
        assert (
            code.index(f"dst[{source}] = a[i];")
            < code.index(saved)
            < code.index(updated)
        )


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_accumulate_inside_loop_avoids_existing_names(tmp_path, suffix):
    source = SOURCE.replace(
        "dst[i] += b[i];",
        """
        for (unsigned j = 0; j < 2; ++j) {
            const unsigned cgl_binary64_index = j + i;
            dst[i] += b[cgl_binary64_index];
        }""",
    )
    code = _translate(tmp_path, suffix, source)
    assert code.index("for (") < code.index("uint cgl_binary64_index_1 = i;")
    assert (
        "cgl_binary64_add(dst[cgl_binary64_index_1], b[cgl_binary64_index], false)"
        in code
    )


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize(
    "statement",
    [
        "unsigned j = i; dst[j++] += b[i];",
        "unsigned j = i; dst[i] -= b[++j];",
        "dst[i] *= b[i];",
        "dst[i] += 1;",
        "dst[i] += b[i] * a[i];",
        "dst[i] = (dst[k] -= b[i]);",
        "{ __shared__ unsigned i; i = threadIdx.x; dst[i] += b[k]; }",
    ],
)
def test_only_standalone_updates_at_private_indices(tmp_path, suffix, statement):
    source = SOURCE.replace("dst[i] += b[i];", statement)
    with pytest.raises(MetalLoweringRefused, match="double-precision value"):
        _translate(tmp_path, suffix, source)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_only_retry_supported_entries_after_selection(tmp_path, suffix):
    other = SOURCE.replace("void accumulate(", "void other(").replace(
        "dst[k] -= b[i];", "dst[k] *= b[i];"
    )
    source = SOURCE + other
    with pytest.raises(MetalLoweringRefused, match="double-precision value"):
        _translate(tmp_path, suffix, source)
    code = _translate(tmp_path, suffix, source, "accumulate")
    assert code.count("uint64_t cgl_binary64_add(") == 1
    assert code.count(" = cgl_binary64_add(") == 2
    with pytest.raises(MetalLoweringRefused, match="double-precision value"):
        _translate(tmp_path, suffix, source, "other")


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_accumulation_on_metal(tmp_path, suffix):
    code = _translate(tmp_path, suffix, SOURCE)
    buffers, expected = _example()
    assert _run_metal(code, buffers, threads=64) == expected


@pytest.mark.parametrize("suffix, language", [("cu", "cuda"), ("hip", "hip")])
def test_metal_integer_program_on_vulkan(tmp_path, suffix, language):
    path = tmp_path / ("arithmetic." + suffix)
    path.write_text(SOURCE)
    target = ct._target_program(
        str(path),
        "metal",
        language,
        include_paths=None,
        defines=None,
        source_options={"threadgroup_size": [64, 1, 1]},
        entry_point=None,
    )
    assembly = get_codegen("vulkan").generate(target.program)
    assert "OpTypeFloat 64" not in assembly
    if not shutil.which("spirv-as"):
        pytest.skip("spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    buffers, expected = _example()
    assert _run(tmp_path, env, assembly, buffers.values()) == list(expected.values())
