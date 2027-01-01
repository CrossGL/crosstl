"""Boolean fields in structured buffers use integer storage in Slang's SPIR-V."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values


def _source(body, field="bool4"):
    return f"""
struct V {{ uint lead; {field} flags; uint tail; }};
RWStructuredBuffer<V> s : register(u0);
RWStructuredBuffer<uint> o : register(u1);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {{
    uint i = id.x;
    {body}
}}
"""


def _slang(tmp_path, source):
    path = tmp_path / "flags.hlsl"
    path.write_text(source)
    return crosstl.translate(str(path), backend="slang", format_output=False)


def test_one_writer_for_both_spellings_avoids_a_local_name(tmp_path):
    code = _slang(
        tmp_path,
        _source(
            """
        uint __crossgl_store_bool3_yzx = i + 8;
        s[i].flags.yzx = bool3(true, true, false);
        s[i++].flags.gbr = bool3(true, false, false);
        o[0] = __crossgl_store_bool3_yzx;
        """,
            "bool3",
        ),
    )
    assert code.count("__ref bool3") == 1
    assert code.count("__crossgl_store_bool3_yzx_1(") == 3
    assert "dest = value.zxy;" in code
    assert code.count("i++") == 1


def test_local_swizzles_and_single_component_stores_stay_direct(tmp_path):
    code = _slang(
        tmp_path,
        _source("""
        bool4 flags = s[i].flags;
        flags.xy = flags.yx;
        s[i].flags.w = flags.y;
        s[i].flags = flags;
        """),
    )
    assert "__ref" not in code
    assert "flags.xy = flags.yx" in code
    assert "s[i].flags.w = flags.y" in code


def test_swap_preserves_unwritten_words_and_the_assignment_value(tmp_path):
    source = _source("""
        bool2 saved = (s[i++].flags.zx = s[0].flags.xz);
        o[0] = i;
        o[1] = uint(saved.x);
        o[2] = uint(saved.y);
        """)
    # Noncanonical true words reveal an accidental read and rewrite of the untouched lanes.
    guard = [200, 2, 3, 4, 5, 550]
    data = [17, 1, 23, 0, 37, 99] + guard
    values = kernel_values(
        tmp_path, source, "slang", [("I", data), ("I", [555] * 4)], 1, suffix=".hlsl"
    )
    assert values[0] == [17, 0, 23, 1, 37, 99] + guard
    assert values[1] == [1, 1, 0, 555]


@pytest.mark.parametrize(
    "operator, expected",
    [
        ("=", [0, 1, 1]),
        ("^=", [1, 0, 1]),
        ("&=", [0, 1, 0]),
        ("|=", [1, 1, 1]),
    ],
)
def test_permuted_store_uses_each_index_once(tmp_path, operator, expected):
    source = _source(
        f"""
        uint j = 1;
        s[i++].flags.yzx {operator} s[j++].flags;
        o[0] = i;
        o[1] = j;
        """,
        "bool3",
    )
    guard = [51, 1, 1, 0, 52]
    data = [17, 1, 1, 0, 99] + guard
    values = kernel_values(
        tmp_path, source, "slang", [("I", data), ("I", [555, 555])], 1, suffix=".hlsl"
    )
    assert values[0] == [17, *expected, 99] + guard
    assert values[1] == [1, 2]
