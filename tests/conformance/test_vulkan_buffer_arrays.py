"""Storage and uniform buffer descriptor arrays in the Vulkan dispatch host."""

import json
import os
import struct

import pytest

from . import native, process, runtimes, toolchains


@pytest.fixture(scope="module")
def runner():
    tool = toolchains.vkrun()
    if not tool.available:
        pytest.skip(tool.reason)
    return tool.command


@pytest.mark.parametrize(
    "bindings, message",
    [
        ("7[-1]", "bad descriptor binding"),
        ("7[]", "bad descriptor binding"),
        ("1.7[4294967295]", "bad descriptor binding"),
        ("7[0", "bad descriptor binding"),
        ("7[0]x", "bad descriptor binding"),
        ("7[0][1]", "bad descriptor binding"),
        ("[0]", "bad descriptor binding"),
        ("1.[0]", "bad descriptor binding"),
        ("7[1]", "start at [0]"),
        ("7[0] 7[2]", "consecutive elements"),
        ("7[0] 7[1] 7[1]", "consecutive elements"),
        ("7[0] 1.7[1]", "consecutive elements"),
        ("7[0] 8[1]", "consecutive elements"),
        ("7[0] 8 7[1]", "consecutive elements"),
        ("7[0]:out", "bad array buffer size"),
        ("7[0]:in:path:-1", "bad array buffer size"),
        ("7[0]:in:path:0", "bad array buffer size"),
        ("7[0]:in:path:4:extra", "bad array buffer size"),
        ("7 7[1]", "start at [0]"),
        ("7 0.7[0]", "duplicate descriptor binding"),
        ("7[0] 7[1] 0.7", "duplicate descriptor binding"),
        ("1.7[0] 1.7[0]", "duplicate descriptor binding"),
        ("7[0]:uniform 7[1]", "mixes uniform and storage"),
        ("7[0] 7[1]:uniform", "mixes uniform and storage"),
        ("7[0]:uniform 7[2]:uniform", "consecutive elements"),
        ("7[0]:uniform 0.7:uniform", "duplicate descriptor binding"),
        ("7[0]:uniform 1:addresses", "address tables"),
        ("7[0]:uniform:path:0", "bad array buffer size"),
        ("7[0]:addresses", "address tables"),
        ("1:uniform-addresses 7[0]", "address tables"),
        ("7[0] 7[1] 1:addresses", "address tables"),
        ("1.7[0] 1.7[1] manifest", "duplicate descriptor binding"),
    ],
)
def test_reject_invalid_tables_before_dispatch(runner, bindings, message, tmp_path):
    manifest = tmp_path / "resources.txt"
    manifest.write_text("1 7 0 1 0 0 0 1 1 1 1 1 1 0 -\n")
    args = []
    for item in bindings.split():
        if item == "manifest":
            args.append(f"res:{manifest}")
        elif item.count(":") >= 2:
            args.append(item)
        else:
            binding, _, mode = item.partition(":")
            args.append(f"{binding}:{mode or 'in'}:unused")
    result = process.run([*runner, "unused.spv", "main", 1, 1, 1, *args])
    assert result.returncode == 1
    assert message in result.log


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_read_and_write_nonuniform_storage_buffers_across_sets(tmp_path):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    # Keep the same binding number on both sets. Four invocations in one workgroup
    # select different descriptors, and the untouched words protect the other elements.
    path = tmp_path / "arrays.comp"
    path.write_text("""#version 460
#extension GL_EXT_nonuniform_qualifier : require
layout(local_size_x = 4) in;
layout(set = 0, binding = 7, std430) readonly buffer Source { uint a[4]; } src[2];
layout(set = 1, binding = 7, std430) writeonly buffer Dest { uint b[4]; } dst[];
layout(set = 0, binding = 1, std430) buffer Result { uint c[4]; } outp;
void main() {
    uint i = gl_GlobalInvocationID.x, k = i & 1u;
    uint x = src[nonuniformEXT(k)].a[i];
    dst[nonuniformEXT(1u - k)].b[i] = x + 10u;
    outp.c[i] = x;
}
""")
    binary = path.with_suffix(".spv")
    for name, args in (
        ("glslangValidator", ["-V", path, "-o", binary]),
        ("spirv-val", [binary]),
    ):
        compiler = toolchains.tool(name)
        assert compiler.available, compiler.reason
        result = process.run([*compiler.command, "--target-env", "vulkan1.2", *args])
        assert result.status == "accepted", result.log

    def words(*values):
        return struct.pack("<5I", *values, 0xF0123456)

    files = [tmp_path / name for name in native.buffer_files(4)]
    sources = [words(1, 2, 3, 4), words(5, 6, 7, 8)]
    for file, data in zip(files, sources + [words(0, 0, 0, 0)] * 3):
        file.write_bytes(data)

    job = tmp_path / "execute.json"
    job.write_text(
        json.dumps(
            dict(
                operation="execute",
                adapter=runtime.adapter,
                runtime=runtime.id,
                expect=runtime.expect,
                directory=str(tmp_path),
                binary=str(binary),
                entry="main",
                group=(4, 1, 1),
                threads=4,
                bindings=["7[0]", "7[1]", "1.7[0]", "1.7[1]", 1],
            )
        )
    )
    [result] = runtimes.execute(device, [job], tmp_path)
    assert result["status"] == "executed", result
    assert result["runtime"] == runtime.id and runtime.expect in result["device"]
    assert [file.read_bytes() for file in files] == sources + [
        words(0, 16, 0, 18),
        words(11, 0, 13, 0),
        words(1, 6, 3, 8),
    ]
