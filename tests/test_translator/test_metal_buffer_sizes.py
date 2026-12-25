"""``length()`` of a storage block's runtime array in Metal output, from a buffer the host fills (#5736)."""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

import crosstl
from crosstl.project.host_reflection import reflect_target_host_interface
from crosstl.translator.buffer_sizes import (
    apply_buffer_sizes,
    buffer_size_header,
    parse_buffer_size_header,
)
from crosstl.translator.refusals import MetadataContractError

BLOCKS = """#version 450
layout(local_size_x = 1) in;
struct Light { vec4 position; float radius; };
layout(std430, binding = 0) readonly buffer Lights { uint used; Light items[]; } lights;
layout(std430, binding = 1) buffer Result { uint used; float data[]; } result;
int count() { return lights.items.length(); }
void main() {
    for (int i = 0; i < lights.items.length(); i++) result.data[i] = lights.items[i].radius;
    result.data[0] = float(result.data.length() + count());
}
"""

ARRAY = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) readonly buffer Points { uint used; vec2 items[]; } points[3];
layout(std430, binding = 5) buffer Result { uint used; float data[]; } result;
void main() {
    result.data[0] = float(points[1].items.length() + points[gl_WorkGroupID.x].items.length());
}
"""

HLSL = """StructuredBuffer<float> values : register(t0);
RWStructuredBuffer<float> result : register(u1);
[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
    uint count, stride;
    values.GetDimensions(count, stride);
    result[id.x] = float(count);
}
"""


def _translate(tmp_path, source, suffix, target="metal", **options):
    path = tmp_path / f"source.{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), target, **options)


def _check(tmp_path, code):
    if shutil.which("xcrun") is None:
        return
    path = tmp_path / "check.metal"
    path.write_text(code, encoding="utf-8")
    result = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", "-c", str(path), "-o", "/dev/null"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_a_length_is_computed_from_the_block_s_size(tmp_path):
    code = _translate(tmp_path, BLOCKS, "comp", format_output=False)
    # 'used' takes 16 bytes before the 16-byte aligned elements, which are 32 bytes each.
    assert code.count("int((lightsSize[0] - 16u) / 32u)") == 2
    assert "int((resultSize[0] - 4u) / 4u)" in code
    assert "int count(constant uint* lightsSize" in code
    # The size buffers take indices that the program's own buffers leave free.
    assert "constant uint* lightsSize [[buffer(2)]]" in code
    assert "constant uint* resultSize [[buffer(3)]]" in code
    assert ".length()" not in code
    _check(tmp_path, code)


def test_each_block_of_an_array_has_its_own_size(tmp_path):
    code = _translate(tmp_path, ARRAY, "comp", format_output=False)
    assert "int((pointsSize[1] - 8u) / 8u)" in code
    assert "int((pointsSize[threadgroup_position_in_grid.x] - 8u) / 8u)" in code
    assert "constant uint* pointsSize [[buffer(3)]]" in code
    _check(tmp_path, code)


def test_a_glsl_length_is_signed(tmp_path):
    """``length()`` is an int (GLSL 4.60 section 4.1.9), so ``length() - 5`` of a short buffer is negative."""
    source = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 1) buffer Result { float data[]; } result;
void main() { result.data[0] = float(result.data.length() - 5); }
"""
    assert "int(resultLength[0])" in _translate(tmp_path, source, "comp")
    assert "int(cgl_buffer_count(result))" in _translate(
        tmp_path, source, "comp", "directx"
    )
    assert "OpConvertSToF" in _translate(
        tmp_path, source, "comp", "vulkan", format_output=False
    )


def test_a_size_buffer_avoids_the_program_s_names(tmp_path):
    source = BLOCKS.replace("int count()", "const int lightsSize = 3;\nint count()")
    source = source.replace("+ count()", "+ count() + lightsSize")
    code = _translate(tmp_path, source, "comp", format_output=False)
    assert "int((lightsSize1[0] - 16u) / 32u)" in code
    _check(tmp_path, code)


def test_a_block_whose_length_is_not_read_has_no_size_buffer(tmp_path):
    source = ARRAY.replace(
        "points[1].items.length() + points[gl_WorkGroupID.x].items.length()",
        "points[1].used",
    )
    code = _translate(tmp_path, source, "comp", format_output=False)
    assert "Size" not in code
    assert "crosstl-buffer-sizes" not in code


@pytest.mark.parametrize(
    ("source", "suffix", "name", "binding", "expected"),
    [
        (BLOCKS, "comp", "lightsSize", 2, {"buffer": "lights", "unit": "bytes"}),
        (ARRAY, "comp", "pointsSize", 3, {"buffer": "points", "unit": "bytes"}),
        (HLSL, "hlsl", "valuesLength", 2, {"buffer": "values", "unit": "elements"}),
    ],
)
@pytest.mark.parametrize("formatted", [True, False])
def test_reflection_describes_the_size_buffers(
    tmp_path, source, suffix, name, binding, expected, formatted
):
    code = _translate(tmp_path, source, suffix, format_output=formatted)
    artifact = tmp_path / "artifact.metal"
    artifact.write_text(code, encoding="utf-8")
    record = reflect_target_host_interface(artifact, target="metal")
    assert record["status"] != "failed", record["diagnostics"]
    described = {
        resource["name"]: (resource["binding"], resource["metadata"]["bufferSize"])
        for resource in record["resources"]
        if "bufferSize" in resource["metadata"]
    }
    assert described[name] == (binding, expected)


def test_a_record_of_an_unknown_buffer_fails_reflection(tmp_path):
    code = _translate(tmp_path, BLOCKS, "comp", format_output=False)
    artifact = tmp_path / "artifact.metal"
    artifact.write_text(code.replace('"lightsSize"', '"other"', 1), encoding="utf-8")
    record = reflect_target_host_interface(artifact, target="metal")
    assert record["status"] == "failed"
    assert "parse-failed" in str(record["diagnostics"])


@pytest.mark.parametrize(
    "payload",
    [
        {"schemaVersion": 2, "resources": {"a": {"buffer": "b", "unit": "bytes"}}},
        {"schemaVersion": 1, "resources": {}},
        {"schemaVersion": 1, "resources": {"a": {"buffer": "b", "unit": "words"}}},
        {"schemaVersion": 1, "resources": {"a b": {"buffer": "b", "unit": "bytes"}}},
        {"schemaVersion": 1, "resources": {"a": {"buffer": "b"}}},
    ],
)
def test_invalid_records_are_refused(payload):
    with pytest.raises(MetadataContractError):
        parse_buffer_size_header("// crosstl-buffer-sizes: " + json.dumps(payload))


def test_records_round_trip_and_need_a_read_only_buffer():
    records = {"aSize": {"buffer": "a", "unit": "bytes"}}
    assert parse_buffer_size_header(buffer_size_header(records)) == records
    writable = [{"name": "aSize", "kind": "buffer", "access": "read_write"}]
    with pytest.raises(MetadataContractError):
        apply_buffer_sizes(writable, records)
