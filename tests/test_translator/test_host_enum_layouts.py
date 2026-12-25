"""The offsets of the structures and arguments that a CUDA or HIP host fills, where they hold an enumeration."""

import struct

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

KINDS = """
enum Kind { Matte, Mirror = 5 };
struct Material { Kind kind; float3 color; };
__global__ void shade(const Material* materials, float* out) {
  int i = threadIdx.x;
  out[i] = materials[i + 1].kind == Mirror ? materials[i + 1].color.z : -1.0f;
}
"""
SIZED = KINDS.replace("enum Kind", "enum class Kind : unsigned int").replace(
    "== Mirror", "== Kind::Mirror"
)
ARGUMENTS = """
enum Kind { Matte, Mirror = 5 };
struct Material { Kind kind; float gloss; };
__global__ void shade(float* out, Material material, Kind wanted) {
  out[threadIdx.x] = material.kind == wanted ? material.gloss : -1.0f;
}
"""
MATERIALS = [0, 1.0, 2.0, 3.0, 5, 4.0, 5.0, 6.0]


def _words(values):
    return [
        (
            struct.unpack("<I", struct.pack("<f", value))[0]
            if isinstance(value, float)
            else value
        )
        for value in values
    ]


@pytest.mark.parametrize("target", [t for t in VALUE_TARGETS if t != "rust"])
@pytest.mark.parametrize("suffix", (".cu", ".hip"))
@pytest.mark.parametrize("source", (KINDS, SIZED), ids=("plain", "sized"))
def test_a_structure_with_an_enumeration_keeps_its_offsets(
    tmp_path, source, target, suffix
):
    buffers = [("I", _words(MATERIALS)), ("f", [0.0])]
    results = kernel_values(
        tmp_path, source, target, buffers, 1, suffix=suffix, dx_layout=True
    )
    assert results[1] == [6.0]


def test_rust_never_reads_other_offsets(tmp_path):
    """rust-gpu has an enum type of its own, and no place for this structure in a buffer."""
    path = tmp_path / "shade.cu"
    path.write_text(KINDS)
    with pytest.raises(TranslationDiagnostic, match="Material"):
        crosstl.translate(str(path), backend="rust")


@pytest.mark.parametrize("target", ("cuda", "hip"))
def test_the_native_targets_keep_the_enumeration(tmp_path, target):
    path = tmp_path / "shade.cu"
    path.write_text(KINDS)
    flat = " ".join(crosstl.translate(str(path), backend=target).split())
    kind = "Kind" if target == "cuda" else "int"
    assert f"{{ {kind} kind; float3 color; }}" in flat


def test_every_member_behind_an_enumeration_is_read(tmp_path):
    """HLSL output left the enumerations of a constant block out."""
    path = tmp_path / "shade.cu"
    path.write_text(ARGUMENTS)
    code = crosstl.translate(str(path), backend="directx")
    if "_registers[" in code:
        assert "material.kind = asint(" in code
        assert "wanted = asint(" in code
    else:
        assert "int kind;" in code and "int wanted;" in code


@pytest.mark.parametrize("target", ("metal", "opengl", "vulkan", "wgsl", "slang"))
def test_an_enumeration_is_an_argument(tmp_path, target):
    path = tmp_path / "shade.cu"
    path.write_text(ARGUMENTS)
    assert crosstl.translate(str(path), backend=target)
