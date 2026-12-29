"""Storage buffer and workgroup views inside resource handles.

A float view of a single uint member aliases one whole word, including for
stores and atomics. On typed-buffer targets the original record remains the
binding. Each access reconstructs the view after selecting the destination.

C++-style sources reinterpret a word buffer as bytes (``(const device
uint8_t*)words``) and keep the byte pointer in an aggregate. Resource-aggregate
lowering represents such a pointer as a handle of the view's element whose
identity still names the word buffer and whose offset counts view elements. A
load through the handle then extracts one view element from the word that holds
it. GPU storage is little-endian on every supported target, so element ``i`` of
a view with ``ratio`` elements per word is bits ``(i % ratio) * width`` upward
of word ``i / ratio``.

A narrower unsigned view of integer storage allows only reads. A narrower
store would need a read-modify-write of the shared word, which races with the
neighbours' stores.

Sources also cast such a view back (``(const device uint32_t*)(bytes + n)``).
That widening view divides the offset back into storage elements, which is
exact for every pointer the source may use: a widened pointer whose offset does
not divide is misaligned for its type, and using it is undefined. Its handles
keep naming the word buffer, so loads through them read words directly. A byte
handle may also name a byte binding; a word handle widened from it then names
that binding too, and a load combines the four adjacent bytes of the word,
lowest first. These integer views are read-only.

Workgroup float words backed by pairs of 16-bit elements also divide a
properly aligned offset by two. An aligned word covers exactly two lanes,
so a write replaces both in place without racing adjacent word writers.
The original allocation stays visible through every narrow alias.
"""

from copy import deepcopy
from dataclasses import dataclass

from ..ast import (
    ArrayAccessNode,
    AssignmentNode,
    BinaryOpNode,
    FunctionCallNode,
    IdentifierNode,
    LiteralNode,
    PointerReinterpretNode,
    PointerType,
    PrimitiveType,
)
from .pointer_reinterpret import scalar_storage_layout
from .scalar_wrapper_views import scalar_wrapper_member


@dataclass(frozen=True)
class StorageView:
    """How many ``target`` elements one ``source`` storage element holds."""

    source: str
    target: str
    ratio: int
    width: int


def record_word_view(record, target):
    """A device float view of a record containing one unqualified uint word."""
    if target != "float":
        return None
    member = scalar_wrapper_member(record)
    if (
        member is None
        or member[1].name != "uint"
        or member[1].size_bits not in {None, 32}
        or getattr(record.members[0], "qualifiers", None)
    ):
        return None
    return StorageView(record.name, target, 1, 32)


def word_access(pointer, resource, position):
    """Let the backend's word-view operations work directly on the buffer."""
    view = PointerType(
        PrimitiveType(pointer.element),
        is_mutable=pointer.writable,
        address_space=pointer.space,
        access_mode=(
            "read_write"
            if pointer.writable and pointer.readable
            else ("write" if pointer.writable else "read")
        ),
    )
    return ArrayAccessNode(PointerReinterpretNode(resource, view), position)


def storage_view(source_element, target_element):
    """The narrowing view of ``source_element`` storage, or None.

    The source must be integer storage, the target an unsigned integer whose
    width divides the source's. Signed and floating views are left to the
    caller, which refuses them; it widens only views of storage that holds
    whole elements of the wider type.
    """
    source = scalar_storage_layout(source_element)
    target = scalar_storage_layout(target_element)
    if source is None or target is None:
        return None
    if source.kind != "integer" or target.kind != "integer" or target.signed:
        return None
    if target.bit_width >= source.bit_width or source.bit_width % target.bit_width:
        return None
    return StorageView(
        source_element,
        target_element,
        source.bit_width // target.bit_width,
        target.bit_width,
    )


def restorable_view(storage_element, element):
    """Whether ``element`` handles can read ``storage_element`` storage.

    The storage holds whole elements (a narrowing view of it), or the element
    is adjacent unsigned storage elements that ``combined_load`` joins.
    """
    return (
        storage_element == element
        or storage_view(storage_element, element) is not None
        or storage_view(element, storage_element) is not None
    )


def _integer(value):
    return LiteralNode(value, PrimitiveType("int"))


def _call(name, arguments):
    return FunctionCallNode(IdentifierNode(name), arguments)


def _position(value):
    # Positions are int64_t; typed operands keep every target's overloads exact.
    return _call("int64_t", [_integer(value)])


def view_load(view, storage, index):
    """Read view element ``index`` from ``storage``, an array of source words.

    Positions in a view are never negative, and widths are powers of two, so
    the lane within the word is a mask of ``index``. ``index`` is evaluated
    twice, so callers pass a side-effect-free expression, as the helper's
    ``reference.offset + index`` is.
    """
    word = ArrayAccessNode(storage, BinaryOpNode(index, "/", _position(view.ratio)))
    lane = _call(
        "uint", [BinaryOpNode(deepcopy(index), "&", _position(view.ratio - 1))]
    )
    shift = BinaryOpNode(lane, "*", _call("uint", [_integer(view.width)]))
    mask = _call(view.source, [_integer((1 << view.width) - 1)])
    return _call(
        view.target,
        [BinaryOpNode(BinaryOpNode(word, ">>", shift), "&", mask)],
    )


def combined_load(view, storage, index):
    """Read element ``index`` of ``view.source`` from narrower ``storage``.

    ``view`` is the narrowing view of the wide element as the storage's
    element: wide element ``index`` holds storage elements ``index * ratio``
    upward, the first in its lowest bits. The storage element is unsigned, so
    each converts without sign extension. ``index`` is evaluated once per
    storage element, so callers pass a side-effect-free expression.
    """
    value = None
    for lane in range(view.ratio):
        position = BinaryOpNode(deepcopy(index), "*", _position(view.ratio))
        if lane:
            position = BinaryOpNode(position, "+", _position(lane))
        element = _call(view.source, [ArrayAccessNode(storage, position)])
        if lane:
            shift = _call("uint", [_integer(lane * view.width)])
            element = BinaryOpNode(element, "<<", shift)
        value = element if value is None else BinaryOpNode(value, "|", element)
    return value


@dataclass(frozen=True)
class WorkgroupWordView:
    """Two adjacent lanes form one float. Neither lane is an atomic word."""

    ratio: int = 2


def workgroup_word_view(storage, element, space):
    """A float32 view of two adjacent 16-bit workgroup elements."""
    if (
        space == "threadgroup"
        and storage in {"float16", "bfloat16"}
        and element == "float"
    ):
        return WorkgroupWordView()
    return None


def _word_lanes(storage, index):
    # Both index and value are helper arguments, already evaluated once. The
    # view offset is measured in words, including after pointer arithmetic.
    low = BinaryOpNode(index, "*", _position(2))
    high = BinaryOpNode(deepcopy(low), "+", _position(1))
    return ArrayAccessNode(storage, low), ArrayAccessNode(deepcopy(storage), high)


def workgroup_word_load(storage, index):
    """Join the exact little-endian payloads, including binary16 NaN bits."""
    low, high = (
        _call("uint", [_call("as_type<uint16>", [lane])])
        for lane in _word_lanes(storage, index)
    )
    upper = BinaryOpNode(high, "<<", _call("uint", [_integer(16)]))
    return _call("as_type<float>", [BinaryOpNode(low, "|", upper)])


def workgroup_word_store(element, storage, index, value):
    """Store both lanes of an aligned word without touching neighboring words."""
    low, high = _word_lanes(storage, index)
    bits = _call("as_type<uint>", [value])
    upper = BinaryOpNode(deepcopy(bits), ">>", _call("uint", [_integer(16)]))

    def lane(word):
        return _call(f"as_type<{element}>", [_call("uint16", [word])])

    return [AssignmentNode(low, lane(bits)), AssignmentNode(high, lane(upper))]
