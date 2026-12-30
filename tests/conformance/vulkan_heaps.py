"""Prove the bounds of the two-element storage tables used by the Slang heap probes."""

import re
import struct

from .interface import InterfaceChanged, _single, _spirv_group
from .vulkan_resources import _decorations, _definitions

_EXPLICIT = "getDescriptorFromExplicitHeapIndex"
_BINDING = {
    _EXPLICIT: 2,
    "nonuniform": 2,
    "defaultGetDescriptorFromHandle": 7,
    "getDescriptorFromDynamicResourceHeap": 7,
}


def _require(condition, detail):
    if not condition:
        raise InterfaceChanged(f"Expected {detail} for the Slang descriptor probe")


def _args(defined, name, opcode, count):
    op, args = defined.get(name, ("", []))
    _require(op == opcode and len(args) == count, opcode)
    return args


def _block(text, defined, variable, *, heap=False, uniform=False):
    kind = "Uniform" if uniform else "StorageBuffer"
    pointer, storage = _args(defined, variable, "OpVariable", 2)
    space, block = _args(defined, pointer, "OpTypePointer", 2)
    _require(storage == space == kind, kind)
    if heap:
        (block,) = _args(defined, block, "OpTypeRuntimeArray", 1)
        _require(
            re.search(
                rf"^\s*OpDecorate {re.escape(variable)} NonWritable$", text, re.M
            ),
            "a read-only table",
        )
    (member,) = _args(defined, block, "OpTypeStruct", 1)
    _require(
        re.search(rf"^\s*OpDecorate {re.escape(block)} Block$", text, re.M)
        and re.findall(
            rf"^\s*OpMemberDecorate {re.escape(block)} 0 Offset (\d+)$", text, re.M
        )
        == ["0"],
        "a single block member at offset zero",
    )
    if uniform:
        scalar, count = _args(defined, member, "OpTypeVector", 2)
        _require(count == "2", "a uint2 descriptor handle")
    else:
        (scalar,) = _args(defined, member, "OpTypeRuntimeArray", 1)
        _require(
            re.findall(
                rf"^\s*OpDecorate {re.escape(member)} ArrayStride (\d+)$", text, re.M
            )
            == ["4"],
            "a four-byte stride",
        )
    return defined.get(scalar)


def _bounded(text, defined, selectors, table, result, explicit, nonuniform):
    """Every table index must come from the supplied zero/one words or a bounded constant."""
    invocation = _single(r"OpDecorate (%\S+) BuiltIn GlobalInvocationId\b", text).group(
        1
    )
    zero, one = set(), set()
    ids, lanes, adjacent = set(), set(), set()
    pointers, handles, indices = set(), set(), set()
    selected, readable, writes = set(), set(), set()
    loaded = False
    _require(
        not re.search(r"\bOp(?:Atomic\w+|CopyMemory\w*)\b", text),
        "ordinary buffer reads",
    )
    for name, (op, args) in defined.items():
        if op == "OpConstant" and len(args) == 2 and args[1] in {"0", "1"}:
            (zero if args[1] == "0" else one).add(name)
        if op == "OpLoad" and len(args) == 2:
            if args[1] == invocation:
                ids.add(name)
            elif args[1] in pointers:
                (indices if explicit else handles).add(name)
            elif args[1] in readable:
                loaded = True
        if op == "OpCompositeExtract" and len(args) == 3:
            if args[1] in ids and args[2] == "0":
                lanes.add(name)
            if args[1] in handles and args[2] in {"0", "1"}:
                indices.add(name)
        if op == "OpIAdd" and len(args) == 3 and args[1] in lanes and args[2] in one:
            adjacent.add(name)
        if op not in {"OpAccessChain", "OpInBoundsAccessChain"}:
            # A copied or computed pointer would let a subsequent access evade the checks below.
            if op != "OpVariable" and args:
                kind, target = defined.get(args[0], ("", []))
                _require(
                    kind != "OpTypePointer"
                    or (target and target[0] not in {"Uniform", "StorageBuffer"}),
                    "direct access chains",
                )
            continue
        _require(len(args) >= 3, "a buffer index")
        _, base, *at = args
        if base == selectors:
            if explicit:
                _require(
                    len(at) == 2 and at[0] in zero and at[1] in lanes | adjacent,
                    "selector i or i + 1",
                )
            else:
                _require(len(at) == 1 and at[0] in zero, "the handle at offset zero")
            pointers.add(name)
        elif base == table:
            _require(
                len(at) == 1 and at[0] in indices | zero | one,
                "a bounded descriptor index",
            )
            selected.add(name)
        elif base in selected:
            _require(
                len(at) == 2 and set(at) <= zero,
                "the first word of the selected buffer",
            )
            readable.add(name)
        else:
            _require(
                base == result and len(at) == 2 and at[0] in zero and at[1] in lanes,
                "output i",
            )
            writes.add(name)
    _require(loaded, "a storage table read")
    # In particular, a shader must not overwrite its selectors before the heap read.
    for target in re.findall(r"^\s*OpStore\s+(%\S+)", text, re.M):
        op, args = defined.get(target, ("", []))
        _require(
            target in writes or (op == "OpVariable" and args[1:2] == ["Function"]),
            "writes only to local variables or output i",
        )
    if nonuniform:
        marked = set(re.findall(r"^\s*OpDecorate (%\S+) NonUniform$", text, re.M))
        _require(
            readable <= marked
            and "OpCapability StorageBufferArrayNonUniformIndexing" in text,
            "a non-uniform storage table",
        )


def heap_interface(path, case):
    """Keep source, round-trip and generated output layouts distinct. No reflected slot remapping."""
    operation, output = case.slang_heap
    _require(operation in _BINDING and type(output) is bool, "a known heap operation")
    explicit = operation == _EXPLICIT
    _require(
        len(case.input_buffers) == 3
        and case.out_count == case.threads == 64
        and not case.writable_inputs
        and not case.omitted_input
        and not case.address_word
        and case.slots is None
        and case.spec_id_zero is None
        and not case.specialize_group_x
        and all(buf.nbytes >= 4 for buf in case.input_buffers),
        "two storage descriptors, one input and 64 output words",
    )
    if explicit:
        words = case.input_buffers[0].tobytes()
        _require(
            case.constants is None
            and len(words) == 260
            and max(struct.unpack("<65I", words)) <= 1,
            "65 zero/one selectors",
        )
    else:
        _require(
            case.constants in (struct.pack("<2I", 0, 1), struct.pack("<2I", 1, 0)),
            "a zero/one handle",
        )
    # Debug source strings can span several lines and contain SPIR-V-looking text.
    text = re.sub(
        r'"(?:[^"\\]|\\.)*"|;[^\n]*',
        lambda match: (
            match[0] if match[0][1:-1].isidentifier() and match[0][0] == '"' else '""'
        ),
        path.read_text(),
    )
    entry = _single(r'OpEntryPoint GLCompute (%\S+) "(\w+)"', text)
    group = _spirv_group(text, entry.group(1))
    _require(group == (1, 1, 1), "a single-lane workgroup")
    defined = _definitions(text)
    bindings = _decorations(text)
    slots = {(d.get("DescriptorSet"), d.get("Binding")): v for v, d in bindings.items()}
    binding = _BINDING[operation]
    ordinary = 0 if explicit or output else 1
    expected = {(0, 0), (0, 1), (1, binding)}
    if not explicit:
        expected.add((0, 2))
    _require(
        slots.keys() == expected and len(slots) == len(bindings),
        "the original descriptor layout",
    )
    table, result = slots[1, binding], slots[0, ordinary + 1]
    first = slots[0, ordinary]
    scalar = ("OpTypeFloat", ["32"])
    uint = ("OpTypeInt", ["32", "0"])
    _require(
        _block(text, defined, first) == (uint if explicit else scalar)
        and _block(text, defined, table, heap=True)
        == _block(text, defined, result)
        == scalar,
        "binary32 storage and a typed selector",
    )
    constants = None
    if not explicit:
        slot = 2 if output else 0
        first = slots[0, slot]
        _require(_block(text, defined, first, uniform=True) == uint, "a uint2 handle")
        constants = {"slot": slot, "kind": "uniform"}
    _bounded(text, defined, first, table, result, explicit, operation == "nonuniform")
    return dict(
        entry=entry.group(2),
        group=group,
        constants=constants,
        bindings=(ordinary, f"1.{binding}[0]", f"1.{binding}[1]", ordinary + 1),
    )
