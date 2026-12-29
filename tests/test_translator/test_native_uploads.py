"""Upload ranges shared by the OpenGL and DirectX native drivers."""

from dataclasses import replace

import pytest

from crosstl.project import native_runtime_drivers as drivers
from crosstl.project.runtime_verification import RuntimeAdapterSetupError


def _view(name, start, data, **options):
    view = drivers._PreparedOpenGLBuffer(
        name=name,
        binding_index=0,
        resource_kind="storage",
        dtype="uint32",
        shape=(3,),
        source=None,
        readback=False,
        output_name=None,
        payload=data,
        allocation_size=12,
        byte_offset=start,
    )
    return replace(view, **options)


@pytest.fixture(params=["opengl", "directx"])
def assemble(request):
    def prepare(*views):
        return drivers._prepared_allocation_payload(
            "shared", views, target=request.param
        )

    return prepare


def test_only_uploaded_bytes_initialize_the_allocation(assemble):
    untouched = _view("output", 0, b"uninitialized", upload=False)
    assert assemble(untouched) is None
    assert assemble(untouched, _view("empty", 8, b"")) == bytes(12)
    assert assemble(_view("prefix", 0, b"ab", byte_length=8)) == b"ab" + bytes(10)
    assert assemble(untouched, _view("part", 4, b"ab")) == bytes(4) + b"ab" + bytes(6)
    data = bytes(range(12))
    assert assemble(_view("full", 0, data), untouched) == data


def test_merge_partial_nested_and_disjoint_uploads(assemble):
    actual = assemble(
        _view("end", 9, b"xyz"),
        _view("start", 0, b"ab", byte_length=6),
        _view("middle", 1, b"bcde"),
        _view("nested", 2, b"cd"),
        _view("empty", 4, b""),
        _view("touch", 5, b"f"),
    )
    assert actual == b"abcdef\x00\x00\x00xyz"


def test_conflict_reports_only_last_writers_of_disagreeing_bytes(assemble):
    with pytest.raises(RuntimeAdapterSetupError) as raised:
        assemble(
            _view("outer", 1, b"123456789"),
            _view("inner", 3, b"3456"),
            _view("middle", 4, b"45"),
            _view("unwritten", 4, b"xx", upload=False),
            _view("bad", 0, b"01x3xx6y"),
        )
    details = raised.value.details
    assert details["reasonKind"] == "allocation-upload-conflict"
    assert details["targetConstraint"] == "overlapping-upload-bytes"
    assert details["allocationId"] == "shared"
    assert details["binding"]["name"] == "bad"
    assert details["conflictingBindings"] == ["middle", "outer"]


def test_zero_bytes_have_an_owner_and_conflict_before_later_errors(assemble):
    with pytest.raises(RuntimeAdapterSetupError) as raised:
        assemble(
            _view("a", 0, bytes(8)),
            _view("b", 0, bytes(8)),
            _view("c", 7, b"!"),
            _view("invalid", 12, b"!"),
        )
    assert raised.value.details["conflictingBindings"] == ["b"]


@pytest.mark.parametrize(
    "bad",
    [
        _view("short", 0, b"ab", byte_length=1),
        _view("long", 11, b"ab"),
        _view("negative", -1, b"ab"),
    ],
)
@pytest.mark.parametrize("shared", [False, True])
def test_check_bounds_before_writing(assemble, bad, shared):
    views = [_view("a", 0, b"a")] if shared else []
    with pytest.raises(RuntimeAdapterSetupError) as raised:
        assemble(*views, bad)
    details = raised.value.details
    assert details["reasonKind"] == "allocation-upload-out-of-bounds"
    assert details["binding"]["name"] == bad.name
    assert details["uploadByteLength"] == 2


def test_allocation_size_checked_even_for_non_uploads(assemble):
    with pytest.raises(RuntimeAdapterSetupError) as raised:
        assemble(
            _view("first", 0, b"abcd"),
            _view("unused", 0, b"", allocation_size=4, upload=False),
        )
    assert raised.value.details["reasonKind"] == "allocation-size-conflict"
