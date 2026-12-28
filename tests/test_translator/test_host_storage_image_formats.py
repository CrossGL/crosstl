"""The application's storage view controls the pixel format when the shader leaves it open."""

import json

import pytest

import crosstl
from crosstl.backend.storage_image_texels import StorageImageFormatError
from crosstl.project import (
    load_project_config,
    translate_project,
    validate_project_report,
)

METAL = """#include <metal_stdlib>
using namespace metal;
kernel void store(texture2d<float, access::write> img [[texture(1)]]) {
    img.write(float4(0.25, 0.5, 0.75, 1.0), uint2(0));
}
"""
UINT = METAL.replace("texture2d<float", "texture2d<uint").replace(
    "float4(0.25, 0.5, 0.75, 1.0)", "uint4(137, 23, 42, 9)"
)
HLSL = """RWTexture2D<uint> img : register(u3);
[numthreads(1, 1, 1)]
void CSMain() { img[uint2(0, 0)] = 137u; }
"""


def _translate(tmp_path, source, target, formats=None):
    path = tmp_path / ("store.metal" if "metal_stdlib" in source else "store.hlsl")
    path.write_text(source, encoding="utf-8")
    options = {} if formats is None else {"storage_image_formats": formats}
    return crosstl.translate(
        str(path), backend=target, source_options=options, format_output=False
    )


def test_same_metal_source_can_bind_distinct_pixel_formats(tmp_path):
    assert "layout(rgba32f," in _translate(tmp_path, METAL, "glsl")
    assert "layout(rgba8," in _translate(tmp_path, METAL, "glsl", {"img": "rgba8"})
    assert "layout(rgba16f," in _translate(tmp_path, METAL, "glsl", {"img": "rgba16f"})
    assert "layout(rgba32f," in _translate(tmp_path, METAL, "glsl")
    code = _translate(tmp_path, METAL, "hlsl", {"img": "rgba8"})
    assert '[[vk::image_format("rgba8")]]' in code
    assert "RWTexture2D<unorm float4> img" in code


def test_single_channel_and_four_channel_integer_writes(tmp_path):
    one = _translate(tmp_path, UINT, "hlsl", {"img": "r32ui"})
    four = _translate(tmp_path, UINT, "hlsl", {"img": "rgba32ui"})
    assert "RWTexture2D<uint> img" in one and ".x;" in one
    assert "RWTexture2D<uint4> img" in four and ".x;" not in four
    assert "texture_storage_2d<r32uint," in _translate(
        tmp_path, UINT, "wgsl", {"img": "r32ui"}
    )
    assert "@ format(unknown)" in _translate(tmp_path, HLSL, "cgl")
    assert "layout(r32ui, binding = 3)" in _translate(
        tmp_path, HLSL, "glsl", {"img": "r32ui"}
    )


@pytest.mark.parametrize(
    ("source", "formats", "reason"),
    [
        (METAL, {"img": "rgb8"}, "Unknown storage image format"),
        (METAL, {"img": "unknown"}, "Unknown storage image format"),
        (HLSL, "rgba8", "map resource names"),
        (METAL, {"misspelt": "rgba8"}, "misspelt"),
        (HLSL, {"img": "rgba32ui"}, "incompatible"),
        (METAL, {"img": "r32i"}, "incompatible"),
        (UINT, {"img": "rgba8"}, "incompatible"),
        (HLSL, {"img": "r32f"}, "incompatible"),
        ('[[vk::image_format("r32ui")]] ' + HLSL, {"img": "r16ui"}, "declares r32ui"),
        (
            HLSL.replace("RWTexture2D<uint>", "RWTexture2D<unorm float4>").replace(
                "137u", "float4(0, 0, 0, 0)"
            ),
            {"img": "rgba8_snorm"},
            "incompatible",
        ),
    ],
)
def test_invalid_bindings_fail_at_import(tmp_path, source, formats, reason):
    with pytest.raises(StorageImageFormatError, match=reason):
        _translate(tmp_path, source, "cgl", formats)


@pytest.mark.parametrize(
    ("language", "extension", "shader", "fmt"),
    [("metal", "metal", METAL, "rgba8"), ("directx", "hlsl", HLSL, "r32ui")],
)
def test_project_format_is_preserved_and_validated(
    tmp_path, language, extension, shader, fmt
):
    (tmp_path / f"store.{extension}").write_text(shader, encoding="utf-8")
    (tmp_path / "crosstl.toml").write_text(
        f"""[project]
targets = ["opengl"]
[project.source_options.{language}]
storage_image_formats = {{ img = "{fmt}" }}
[project.source_options.{language}.target_options.opengl.source_patterns."store.{extension}"]
storage_image_formats = {{ img = "{fmt}" }}
""",
        encoding="utf-8",
    )
    report = translate_project(
        load_project_config(tmp_path),
        validate=False,
        run_toolchains=False,
        format_output=False,
    )
    path = tmp_path / "report.json"
    report.write_json(path)
    assert report.to_json()["summary"]["translatedCount"] == 1, report.to_json()[
        "diagnostics"
    ]
    assert validate_project_report(path)["success"]
    assert any(
        f"layout({fmt}," in file.read_text() for file in tmp_path.rglob("*.glsl")
    )
    data = report.to_json()
    config = data["project"]["sourceOptions"][language]
    assert config["storage_image_formats"] == {"img": fmt}
    pattern = config["target_options"]["opengl"]["source_patterns"][
        f"store.{extension}"
    ]
    assert pattern["storage_image_formats"] == {"img": fmt}
    pattern["storage_image_formats"]["img"] = "invalid_format"
    path.write_text(json.dumps(data))
    assert not validate_project_report(path)["success"]
