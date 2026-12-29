"""A float pointer into a narrow workgroup tile shares the same allocation."""

import pytest

from crosstl._crosstl import translate
from crosstl.project import ProjectConfig, translate_project
from crosstl.translator import parse
from crosstl.translator.codegen.resource_aggregates import (
    ResourceAggregateError,
    lower_resource_aggregates,
)
from tests.kernel_value_helpers import run_code

SOURCE = """#include <metal_stdlib>
using namespace metal;
struct Tile {
    threadgroup half* ptr;
};
kernel void exchange(const device uint* values [[buffer(0)]],
                     device uint* results [[buffer(1)]],
                     uint lane [[thread_index_in_threadgroup]]) {
    threadgroup half memory[132];
    Tile tile{memory};
    tile.ptr[2u * lane + 66u] = as_type<half>(ushort(values[lane]));
    tile.ptr[2u * lane + 67u] = as_type<half>(ushort(values[lane] >> 16u));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* arena = reinterpret_cast<threadgroup float*>(tile.ptr + 2);
    const threadgroup float* peer = arena + 32;
    results[lane] = as_type<uint>(peer[31u - lane]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint i = 0u;
    arena[lane] = as_type<float>(values[31u - lane] ^ i++);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    results[lane + 32u] = uint(as_type<ushort>(tile.ptr[2u * lane + 2u]));
    results[lane + 64u] = uint(as_type<ushort>(tile.ptr[2u * lane + 3u]));
    results[lane + 96u] = i;
}
"""


def _translate(tmp_path, source, target):
    path = tmp_path / "exchange.metal"
    path.write_text(source)
    config = ProjectConfig(
        root=tmp_path,
        include_patterns=(path.name,),
        output_dir="out",
        targets=(target,),
        workgroup_size=(32, 1, 1),
    )
    return translate_project(config, format_output=False).to_json()


@pytest.mark.parametrize("kind", ["half", "bfloat"])
@pytest.mark.parametrize(
    "target,size", [("opengl", 132), ("opengl", 12288), ("directx", 132)]
)
def test_disjoint_word_writers_and_narrow_readers(tmp_path, target, size, kind):
    source = SOURCE.replace("half", kind).replace("132", str(size))
    report = _translate(tmp_path, source, target)
    assert not report["diagnostics"]
    (artifact,) = report["artifacts"]
    code = (tmp_path / artifact["path"]).read_text()
    assert "crosstl_resource_view_" in code
    # Narrow lanes include signed zero, subnormals, infinities, signaling
    # NaNs and arbitrary payloads, including the low bits of a float score.
    words = [
        0x00010001,
        0x7C017C01,
        0x7F817F81,
        0x8000FC01,
        0x03FF0000,
        0xDEADBEEF,
        0xFFFFFFFF,
        0x7C007F80,
    ] * 4
    guards = [0xABCDEFBA] * 4
    language = "glsl" if target == "opengl" else "hlsl"
    before, after = run_code(
        tmp_path, language, code, [("I", words + guards), ("I", [0] * 128 + guards)], 1
    )
    assert before == words + guards
    reverse = words[::-1]
    low = [w & 0xFFFF for w in reverse]
    high = [w >> 16 for w in reverse]
    assert after == reverse + low + high + [1] * 32 + guards


@pytest.mark.parametrize(
    "source,enabled,reason",
    [
        (SOURCE, False, "pointer-contract-mismatch"),
        (SOURCE.replace("float*", "uint*"), True, "pointer-contract-mismatch"),
        (
            SOURCE.replace("arena[lane]", "peer[lane]"),
            True,
            "write-through-readonly-pointer",
        ),
    ],
    ids=("no-exact-bitcasts", "other-view", "readonly"),
)
def test_aggregate_lowering_rejects_unproven_word_views(
    tmp_path, source, enabled, reason
):
    # Isolate the aggregate pass. Simple programs can also be implemented
    # with the independent byte-addressed pointer fallback.
    path = tmp_path / "exchange.metal"
    path.write_text(source)
    ast = parse(translate(str(path), backend="cgl", format_output=False))
    with pytest.raises(ResourceAggregateError, match=reason):
        lower_resource_aggregates(ast, workgroup_float_views=enabled)
