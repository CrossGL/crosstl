"""Prove the barrier and guarded marker store in a rust-gpu compute entry."""

from __future__ import annotations

from .model import VOID, Feature, Signature

_DEVICE, _WORKGROUP, _SUBGROUP = 1, 2, 3
_BUFFER, _SHARED, _IMAGE = 0x40, 0x100, 0x800
_ALL = _BUFFER | _SHARED | _IMAGE
_ACQUIRE, _RELEASE, _ACQUIRE_RELEASE, _SEQUENTIAL = 2, 4, 8, 16
_ORDERING = _ACQUIRE | _RELEASE | _ACQUIRE_RELEASE | _SEQUENTIAL
_CONTROL = "OpControlBarrier"
_MEMORY = "OpMemoryBarrier"
# spirv-std's wrappers in arch/barrier.rs and arch/subgroup.rs. A two-operand
# memory barrier never supplies the execution scope of a control barrier.
_REQUIRED = {
    "all_memory_barrier": ("memoryBarrier", _DEVICE, _ALL),
    "workgroup_memory_barrier": ("memoryBarrierShared", _WORKGROUP, _SHARED),
    "device_memory_barrier": ("memoryBarrierBuffer", _DEVICE, _BUFFER | _IMAGE),
    "memory_barrier": ("subgroupMemoryBarrierBuffer", _SUBGROUP, _BUFFER),
    "subgroup_memory_barrier": ("subgroupMemoryBarrier", _SUBGROUP, _ALL),
    "subgroup_memory_barrier_buffer": (
        "subgroupMemoryBarrierBuffer",
        _SUBGROUP,
        _BUFFER,
    ),
    "subgroup_memory_barrier_shared": (
        "subgroupMemoryBarrierShared",
        _SUBGROUP,
        _SHARED,
    ),
    "subgroup_memory_barrier_image": ("subgroupMemoryBarrierImage", _SUBGROUP, _IMAGE),
    "control_barrier": ("subgroupExecutionBarrier", _SUBGROUP, 0),
    "subgroup_barrier": ("subgroupBarrier", _SUBGROUP, _ALL),
}
CONTROL = frozenset({"control_barrier", "subgroup_barrier"})
_SPELLING = {
    "memory_barrier": (
        "memory_barrier::<{ Scope::Subgroup as u32 }, { Semantics::ACQUIRE_RELEASE.bits() | Semantics::UNIFORM_MEMORY.bits() }>"
    ),
    "control_barrier": (
        "control_barrier::<{ Scope::Subgroup as u32 }, { Scope::Subgroup as u32 }, { Semantics::NONE.bits() }>"
    ),
}


def checked(name):
    return name in _REQUIRED


def direct(row):
    return row.feature.language == "rust" and not row.into and checked(row.feature.name)


def applies(feature):
    name = feature.name
    if not checked(name):
        return False
    return feature == Feature(
        "rust",
        "function",
        name,
        Signature(VOID, ()),
        group="arch",
        spelling=_SPELLING.get(name, ""),
        crossgl=_REQUIRED[name][0],
    )


class _Unverified(Exception):
    pass


def _require(condition):
    if not condition:
        raise _Unverified


def _variable(defined, variable, storage):
    op, (pointer, space) = defined[variable]
    _require(op == "OpVariable" and space == storage)
    op, (space, target) = defined[pointer]
    _require(op == "OpTypePointer" and space == storage)
    return target


def _fence(code, entry, defined, constant):
    """Follow outp[GlobalInvocationId.x] through rust-gpu's slice length test.

    The entry loads the ID and obtains the slice in either order. It calls the
    barrier before testing the index. Only the out-of-range path may return
    early. Reject other control flow, side effects or writes.
    """
    _require(["OpMemoryModel", "Logical", "Vulkan"] in code)
    (start,) = (i for i, t in enumerate(code) if t[2:3] == ["OpFunction"])
    _require(code[start][0] == entry and code[-1] == ["OpFunctionEnd"])
    body = code[start + 1 : -1]
    _require(len(body) in (17, 18) and body[0][1:] == ["=", "OpLabel"])
    first = {t[2]: t for t in body[1:4] if t[1] == "="}
    _, vector, invocation = first["OpLoad"][2:]
    _require(_variable(defined, invocation, "Input") == vector)
    _require(["OpDecorate", invocation, "BuiltIn", "GlobalInvocationId"] in code)
    load = first["OpLoad"][0]
    lane, _, _, uint, _, _ = body[4]
    _require(defined[uint] == ("OpTypeInt", ["32", "0"]))
    _require(defined[vector] == ("OpTypeVector", [uint, "3"]))
    _require(body[4][1:] == ["=", "OpCompositeExtract", uint, load, "0"])

    # The unused input at binding zero was eliminated. Only a single u32
    # slice in set zero, binding one may be live in either submitted module.
    base, _, _, pointer, buffer, zero = first["OpInBoundsAccessChain"]
    _require(constant(zero) == 0)
    _require(
        [t for t in code if t[2:3] == ["Binding"]]
        == [["OpDecorate", buffer, "Binding", "1"]]
    )
    _require(["OpDecorate", buffer, "DescriptorSet", "0"] in code)
    block = _variable(defined, buffer, "StorageBuffer")
    _require(["OpDecorate", block, "Block"] in code)
    op, (storage, array) = defined[pointer]
    _require(op == "OpTypePointer" and storage == "StorageBuffer")
    _require(defined[block] == ("OpTypeStruct", [array]))
    _require(defined[array] == ("OpTypeRuntimeArray", [uint]))
    _require(["OpMemberDecorate", block, "0", "Offset", "0"] in code)
    _require(["OpDecorate", array, "ArrayStride", "4"] in code)
    length = first["OpArrayLength"]
    _require(length[3:] == [uint, buffer, "0"])

    test, merge, branch, yes, skip, no, stop, done, offset, dest, store, end = body[
        -12:
    ]
    _require(test[1:3] == ["=", "OpULessThan"] and test[4:] == [lane, length[0]])
    _require(yes[1:] == no[1:] == done[1:] == ["=", "OpLabel"])
    _require(merge == ["OpSelectionMerge", done[0], "None"])
    _require(branch == ["OpBranchConditional", test[0], yes[0], no[0]])
    _require(skip == ["OpBranch", done[0]] and stop == end == ["OpReturn"])
    _require(offset[1:] == ["=", "OpIAdd", uint, zero, lane])
    _require(
        dest[1:3] == ["=", "OpInBoundsAccessChain"] and dest[4:] == [base, offset[0]]
    )
    _require(defined[dest[3]] == ("OpTypePointer", ["StorageBuffer", uint]))
    # Check the stored value itself on the host, including all untouched words.
    _require(
        len(store) == 3
        and store[:2] == ["OpStore", dest[0]]
        and constant(store[2]) is not None
    )
    return body[5:-12]


def spirv(code, entry, defined, name, constant):
    """True for the exact barrier, False for a proven loss, None for other code."""
    try:
        fence = _fence(code, entry, defined, constant)
        if not fence:
            return False
        op, *args = fence[0]
        _require(
            (op == _CONTROL and len(args) == 3) or (op == _MEMORY and len(args) == 2)
        )
        observed = [constant(arg) for arg in args]
        _require(all(x is not None for x in observed))
        scope, order = observed[-2:]
        _require(scope in (_DEVICE, _WORKGROUP, _SUBGROUP))
        if name in CONTROL:
            if op != _CONTROL:
                return False
            _require(observed[0] == _SUBGROUP)
        else:
            _require(op == _MEMORY)
        _, expected, classes = _REQUIRED[name]
        if classes and (scope > expected or order & classes != classes):
            return False
        if classes and order & _ORDERING in (0, _ACQUIRE, _RELEASE):
            return False
        # A different, possibly stronger fence would need a separate proof.
        required = classes | _ACQUIRE_RELEASE if classes else 0
        _require(scope == expected and order == required)
        return True
    except (_Unverified, KeyError, ValueError, IndexError):
        return None
