"""Aligned byte views of fixed arrays that decay to a pointer, alone or in pointer arithmetic."""

import pytest

import crosstl
from crosstl.translator.codegen.pointer_reinterpret import PointerReinterpretationError
from tests.metal_compute_dispatch import dispatch_word_buffer

REQUIRE_ENV = "CROSSTL_REQUIRE_ARRAY_DECAY_BYTE_VIEW_EXECUTION"

# Words 0 to 3 are copied through tile[2] to tile[5] into words 4 to 7; words 8 to 11 read the elements around them.
SOURCE = """#include <metal_stdlib>
using namespace metal;

struct Holder {{ struct alignas(4) Bytes {{ uchar data[16]; }}; }};

void store(threadgroup {element}* target, const device uint* source) {{
    *((threadgroup Holder::Bytes*)({parameter})) = *((const device Holder::Bytes*)(source));
}}

kernel void transfer(device uint* words [[buffer(0)]]) {{
    {space} {element} tile[8];
    for (uint i = 0u; i < 8u; ++i) {{ tile[i] = {element}(i + 1u); }}
    {write}
    *((device Holder::Bytes*)(&words[4])) = *((const {space} Holder::Bytes*)({view}));
    words[8] = uint(tile[0]);
    words[9] = uint(tile[1]);
    words[10] = uint(tile[6]);
    words[11] = uint(tile[7]);
}}
"""
DIRECT_WRITE = (
    "*(({space} Holder::Bytes*)({view})) = *((const device Holder::Bytes*)(&words[0]));"
)


def _source(view, element="uint", space="threadgroup", parameter="target", write=None):
    write = (write or DIRECT_WRITE).format(space=space, view=view)
    return SOURCE.format(
        view=view, element=element, space=space, parameter=parameter, write=write
    )


def _translate(tmp_path, source):
    path = tmp_path / "transfer.metal"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="metal", format_output=False)


@pytest.mark.parametrize("space", ["threadgroup", "thread"])
@pytest.mark.parametrize("element", ["uint", "int", "float"])
@pytest.mark.parametrize("view", ["tile + 2", "2 + tile", "tile + 4 - 2", "tile"])
def test_decayed_array_is_viewed_like_the_address_of_its_element(
    tmp_path, view, element, space
):
    decayed = _translate(tmp_path, _source(view, element, space))
    indexed = _translate(tmp_path, _source("&tile[2]", element, space))

    assert f"*>({view})" in decayed
    assert decayed.replace(f"*>({view})", "*>(&tile[2])") == indexed


@pytest.mark.parametrize(
    "declaration, view, reason",
    [
        ("threadgroup uchar tile[32]", "tile + 2", "source-alignment-unproven"),
        ("threadgroup ushort tile[16]", "tile + 1", "source-alignment-unproven"),
        ("threadgroup uint tile[4][4]", "tile + 1", "source-alignment-unproven"),
        ("thread uint tile[8]", "tile + 2", "address-space-mismatch"),
        ("threadgroup const uint tile[8]", "tile + 2", "const-removal"),
    ],
    ids=["byte-elements", "half-elements", "row-elements", "address-space", "const"],
)
def test_unproven_views_of_decayed_arrays_stay_refused(
    tmp_path, declaration, view, reason
):
    source = f"""#include <metal_stdlib>
    using namespace metal;
    struct Holder {{ struct alignas(4) Bytes {{ uchar data[8]; }}; }};
    kernel void transfer(device uint* words [[buffer(0)]]) {{
        {declaration};
        *((threadgroup Holder::Bytes*)({view})) = *((const device Holder::Bytes*)(words));
    }}
    """
    with pytest.raises(PointerReinterpretationError) as error:
        _translate(tmp_path, source)

    assert error.value.reason == reason


@pytest.mark.parametrize("element", ["uint", "int", "float"])
@pytest.mark.parametrize(
    "parameter, write",
    [
        ("target", None),
        ("target", "store(tile + 2, words);"),
        ("target + 1", "store(tile + 1, words);"),
    ],
    ids=["direct", "helper", "helper-offset"],
)
def test_decayed_array_copies_keep_their_bytes(tmp_path, element, parameter, write):
    # The high bit, a signalling NaN, a subnormal and a negative zero: a copy through a value could change them.
    payload = [-0x7FFFFFFF, 0x7F800001, 0x00000001, -0x80000000]
    words = payload + [0] * 8
    expected = payload + payload + [1, 2, 7, 8]
    source = _source("tile + 2", element, parameter=parameter, write=write)
    translated = _translate(tmp_path, source)

    for name, kernel in (("native", source), ("translated", translated)):
        (tmp_path / name).mkdir()
        assert (
            dispatch_word_buffer(kernel, tmp_path / name, words, REQUIRE_ENV)
            == expected
        )
