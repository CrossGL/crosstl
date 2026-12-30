"""Storage through a volatile union field cannot be lowered to ordinary word accesses."""

import pytest

import crosstl

RECORD = """
struct Block {
    union { volatile unsigned raw; unsigned short halves[2]; unsigned char bytes[4]; };
    int tail;
};
"""
KERNEL = """
extern "C" __global__ void layer(Block *p, unsigned *out) {
    unsigned a = p->raw;
    unsigned b = p->raw;
    out[0] = a ^ b;
    p->raw = 13u;
    p->raw = 42u;
}
"""


def _translate(tmp_path, source, target, extension="cu"):
    path = tmp_path / f"layer.{extension}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("extension", ["cu", "hip"])
@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_native_union_qualifies_only_the_volatile_member(tmp_path, extension, target):
    hub = _translate(tmp_path, RECORD + KERNEL, "cgl", extension)
    assert "@volatile" in hub
    for result in (
        _translate(tmp_path, RECORD + KERNEL, target, extension),
        _translate(tmp_path, hub, target, "cgl"),
    ):
        assert "volatile unsigned int raw;" in result
        assert result.count("volatile") == 1
        assert "unsigned short halves[2];" in result


def test_array_member_keeps_its_qualifier(tmp_path):
    source = RECORD.replace("volatile unsigned raw", "unsigned raw").replace(
        "unsigned short halves", "volatile unsigned short halves"
    )
    result = _translate(tmp_path, source + KERNEL, "cuda")
    assert "volatile unsigned short halves[2];" in result
    assert "volatile unsigned int raw;" not in result


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "slang", "wgsl"])
def test_word_storage_cannot_erase_observable_volatile_accesses(tmp_path, target):
    with pytest.raises(ValueError, match=r"volatile.*raw"):
        _translate(tmp_path, RECORD + KERNEL, target)


@pytest.mark.parametrize("extension", ["cu", "hip"])
def test_metal_native_union_preserves_the_access_qualifier(tmp_path, extension):
    result = _translate(tmp_path, RECORD + KERNEL, "metal", extension)
    assert "volatile uint raw;" in result
    assert result.count("volatile") == 1


@pytest.mark.parametrize("target", ["vulkan", "opengl"])
def test_private_union_in_a_kernel_with_other_storage_still_lowers(tmp_path, target):
    body = """
    __global__ void layer(unsigned *out) {
        Block b;
        b.raw = 7u;
        out[0] = b.halves[0];
    }
    """
    assert _translate(tmp_path, RECORD + body, target)


def test_alias_does_not_hide_the_volatile_storage(tmp_path):
    source = RECORD + "typedef Block Alias;" + KERNEL.replace("Block *p", "Alias *p")
    with pytest.raises(ValueError, match=r"volatile.*raw"):
        _translate(tmp_path, source, "vulkan")


def test_shared_array_cannot_lose_volatile_writes(tmp_path):
    source = RECORD + """
    __global__ void layer(unsigned *out) {
        __shared__ Block blocks[2];
        blocks[0].raw = 3u;
        blocks[0].raw = 5u;
        out[0] = blocks[0].raw;
    }
    """
    with pytest.raises(ValueError, match=r"volatile.*raw"):
        _translate(tmp_path, source, "vulkan")


def test_plain_storage_and_a_separate_private_volatile_union(tmp_path):
    source = RECORD + """
    struct Plain { unsigned raw; };
    __global__ void layer(Plain *p, unsigned *out) {
        Block b;
        b.raw = p->raw;
        out[0] = b.halves[0];
    }
    """
    assert _translate(tmp_path, source, "vulkan")


def test_ordinary_union_storage_is_unchanged(tmp_path):
    source = RECORD.replace("volatile ", "") + KERNEL
    for target in ("cuda", "hip", "metal", "vulkan"):
        assert "volatile" not in _translate(tmp_path, source, target).lower()
