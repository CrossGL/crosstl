"""Read Metal resource addresses in records reached through an untyped buffer."""

import struct
import subprocess

import pytest

import crosstl
from tests.test_translator.test_device_addresses import _module, _runtime
from tools.coverage import validators

SOURCE = """#include <metal_stdlib>
using namespace metal;
struct Pair { device uint *first; device uint *second; };
struct Single { device uint *data; };
uint read_one(device void *table, uint offset) {
    device Single &single = *(device Single *)((device char *)table + offset);
    return single.data[1];
}
kernel void read_records(device void *table [[buffer(0)]], device uint *result [[buffer(1)]]) {
    uint stride = result[4];
    uint index = result[5];
    device Pair &pair = *(device Pair *)((device char *)table + stride * index);
    index = 1u - index;
    result[0] = pair.first[1];
    result[1] = pair.second[2];
    result[2] = read_one(table, stride * index);
    pair.second[0] += pair.first[2];
}
"""


@pytest.mark.parametrize(
    "view", ["(device char *)table + offset", "(device uchar *)table + offset", "table"]
)
def test_read_address_at_a_device_record(tmp_path, view):
    path = tmp_path / "records.metal"
    path.write_text(SOURCE.replace("(device char *)table + offset", view))
    text = crosstl.translate(str(path), backend="vulkan", format_output=False)
    assert "OpCapability PhysicalStorageBufferAddresses" in text
    assert "OpConvertUToPtr" in text
    assert "OpStore" in text and "Aligned 4" in text


@pytest.mark.parametrize(
    "target,compiler", [("vulkan", "spirv"), ("opengl", "glsl"), ("slang", "slang")]
)
def test_dynamic_offsets_into_untagged_records(tmp_path, target, compiler):
    env = _runtime()
    if env is None or not validators.available(compiler):
        pytest.skip(f"needs a Vulkan runtime and the {compiler} compiler")
    binary, entry = _module(tmp_path, SOURCE, target, "metal")
    # vkrun places the first four addresses in table order. The same 16 bytes
    # hold a pair of pointers or a single pointer with padding.
    buffers = [tmp_path / f"data{i}" for i in range(4)]
    data = [[100 * i + j + 1 for j in range(4)] for i in range(4)]
    result = tmp_path / "result"
    for index in (0, 1):
        for path, values in zip(buffers, data):
            path.write_bytes(struct.pack("<4I", *values))
        result.write_bytes(struct.pack("<6I", 0, 0, 0, 77, 16, index))
        cmd = [str(binary), entry, "1", "1", "1"]
        cmd += [f"{i}:inout:{path}" for i, path in enumerate(buffers, 2)]
        cmd += ["0:addresses:-", f"1:inout:{result}"]
        run = subprocess.run(
            [env["CROSSTL_CONFORMANCE_VKRUN"], *cmd],
            capture_output=True,
            text=True,
            timeout=120,
            env=env,
        )
        assert run.returncode == 0 and run.stdout.startswith("ok"), (
            run.stdout + run.stderr
        )
        a = 2 * index
        assert struct.unpack("<6I", result.read_bytes()) == (
            data[a][1],
            data[a + 1][2],
            data[2 - a][1],
            77,
            16,
            index,
        )
        expected = [row.copy() for row in data]
        expected[a + 1][0] += data[a][2]
        assert [
            list(struct.unpack("<4I", path.read_bytes())) for path in buffers
        ] == expected
