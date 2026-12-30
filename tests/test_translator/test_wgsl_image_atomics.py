"""Atomic operations on the texels of images in WGSL output, which naga has as statements."""

import pytest

import crosstl
from crosstl.translator.codegen.wgsl_image_atomics import (
    WGSLImageAtomicUnsupportedError,
)
from tools.coverage import validators

SOURCE = """#version 450
layout(local_size_x = 4) in;
layout(r32ui, binding = 0) uniform uimage2D img;
layout(r32i, binding = 1) uniform iimage3D vol;
layout(r32ui, binding = 2) uniform uimage2DArray layers;
layout(binding = 3) buffer O { uint o[]; };
void hit(uimage2D t, ivec2 p, uint v) { imageAtomicMax(t, p, v); }
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    imageAtomicAdd(img, p, 3u);
    hit(img, p, 7u);
    imageAtomicMin(vol, ivec3(p, 1), -2);
    imageAtomicXor(layers, ivec3(p, 1), 5u);
    imageAtomicAnd(layers, ivec3(p, 0), 9u);
    if (p.x > 1) imageAtomicOr(img, p, 1u);
    o[p.x] = imageLoad(img, p).x;
}
"""


def _translate(tmp_path, source):
    path = tmp_path / "atomics.comp"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), "wgsl")


def test_operations_whose_result_is_dropped_are_statements(tmp_path):
    code = _translate(tmp_path, SOURCE)
    assert "var img: texture_storage_2d<r32uint, atomic>;" in code
    assert "textureAtomicAdd(img, p, u32(3u));" in code
    assert "textureAtomicMin(vol, vec3<i32>(p, 1), i32(-2));" in code
    assert "textureAtomicAnd(layers, " in code
    assert "textureAtomicXor(layers, " in code
    assert "textureAtomicMax(img, p, " in code
    assert "textureAtomicOr(img, p, " in code
    assert "textureStore(" not in code
    if not validators.missing("wgsl"):
        result = validators.validate("wgsl", code, "compute")
        assert result.accepted, result.log + code


def test_an_operation_whose_result_is_used_is_refused(tmp_path):
    source = SOURCE.replace("imageLoad(img, p).x", "imageAtomicAdd(img, p, 1u)")
    with pytest.raises(
        WGSLImageAtomicUnsupportedError, match="returns the old value"
    ) as error:
        _translate(tmp_path, source)
    assert error.value.code == "project.translate.wgsl-image-atomic-unsupported"


@pytest.mark.parametrize(
    "operation, reason",
    [
        ("imageAtomicExchange(layers, ivec3(p, 0), 9u)", "non-atomic"),
        ("imageAtomicCompSwap(layers, ivec3(p, 0), 7u, 9u)", "compare-exchange"),
    ],
)
def test_discarding_the_result_still_requires_an_atomic_write(
    tmp_path, operation, reason
):
    source = SOURCE.replace("imageAtomicAnd(layers, ivec3(p, 0), 9u)", operation)
    with pytest.raises(WGSLImageAtomicUnsupportedError, match=reason) as error:
        _translate(tmp_path, source)
    assert error.value.function_name == operation.split("(")[0]
    assert error.value.image == "layers"
    assert error.value.missing_capabilities == ("wgsl.storage-texture-atomics",)


def test_an_ordinary_store_to_an_atomic_image_still_writes_the_texel(tmp_path):
    source = SOURCE.replace(
        "imageAtomicAnd(layers, ivec3(p, 0), 9u);",
        "imageStore(layers, ivec3(p, 0), uvec4(9u, 0u, 0u, 1u));",
    )
    code = _translate(tmp_path, source)
    assert "textureStore(layers, " in code
    assert "textureAtomicXor(layers, " in code
    if not validators.missing("wgsl"):
        result = validators.validate("wgsl", code, "compute")
        assert result.accepted, result.log + code
