"""Reflect a bounded TaskEXT launch and a fully written payload before drawing."""

import re

from . import vulkan_mesh as mesh
from . import vulkan_vertices as vertices
from .vulkan_vertices import IndirectOutput

GROUP = "task-workgroup-id"
ARRAY = "task-payload-array"
LANES = "task-local-invocation-index"
PROBES = {"task": "stage", GROUP: "graphics", ARRAY: "graphics", LANES: "graphics"}
_INPUTS = {GROUP: "WorkgroupId", LANES: "LocalInvocationIndex"}
_STORAGE = "TaskPayloadWorkgroupEXT"
_UINT = ("OpTypeInt", ["32", "0"])


def _interface(slots, name, definitions, decorations, members):
    from tests.conformance.interface import InterfaceChanged

    payload = builtin = None
    for key, (op, args) in definitions.items():
        if op != "OpVariable" or args[1] == "Function":
            continue
        pointer, storage = args[:2]
        _, target = definitions[pointer][1]
        kind, fields = definitions[target]
        if storage == _STORAGE and payload is None:
            if kind != "OpTypeStruct" or len(fields) != 1:
                raise InterfaceChanged("Expected one task payload member")
            element = fields[0]
            if name in (ARRAY, LANES):
                op, args = definitions[element]
                if op != "OpTypeArray" or mesh._int(args[1], definitions) != 2:
                    raise InterfaceChanged("Expected a two-element task payload array")
                element = args[0]
            if definitions[element] != _UINT:
                raise InterfaceChanged("Expected unsigned 32-bit task payload data")
            payload = key
        elif (
            storage == "Input"
            and name in _INPUTS
            and builtin is None
            and decorations.pop(key, None) == ["BuiltIn", _INPUTS[name]]
        ):
            if name == GROUP and kind == "OpTypeVector" and fields[1] == "3":
                target = fields[0]
            elif name != LANES:
                raise InterfaceChanged("Expected a workgroup ID vector")
            if definitions[target] != _UINT:
                raise InterfaceChanged("Expected an unsigned task input")
            builtin = key
        else:
            raise InterfaceChanged("Unexpected task shader resource")
    required = {payload, builtin} if name in _INPUTS else {payload}
    if None in required or set(slots.split()) != required or members or decorations:
        raise InterfaceChanged("Expected only the task payload and its declared inputs")
    return payload, builtin


def _instructions(text, entry):
    # DXC at -O0 forwards a WorkgroupId copy through one unconditional call.
    functions = mesh._functions(text)
    body = functions[entry]
    aliases = {}
    call = re.search(r"^.*= OpFunctionCall %\w+ (%\w+)(.*)$", body, re.M)
    if call:
        target = functions[call[1]]
        params = re.findall(r"^\s*(%\w+) = OpFunctionParameter ", target, re.M)
        aliases = dict(zip(params, call[2].split()))
        if body[call.end() :].strip() != "OpReturn":
            raise IndirectOutput("Unexpected continuation after a task helper")
        body = body[: call.start()] + target
    # Slang retains an unreachable return block after the launch terminator.
    body = re.sub(r"\n\s*%\w+ = OpLabel\s+OpReturn\s*$", "", body)
    return _operations(body, aliases)


def _operations(body, aliases):
    for line in body.strip().splitlines():
        words = line.split()
        if words:
            key = words[0] if words[0].startswith("%") else None
            op, *args = words[2:] if key else words
            yield key, op, [aliases.get(arg, arg) for arg in args]


def _launch(text, entry, definitions, payload, builtin, name):
    """Only accept scalar writes, input copies and DXC's one-lane payload copy."""
    indexed = name == LANES
    pointers = {payload: (payload,)}
    if builtin:
        pointers[builtin] = (builtin,)
    # Accept either a combined access chain or an intermediate pointer
    # to the array. The latter cannot itself be the target of a write.
    if indexed:
        # The fixed two-invocation workgroup covers the two elements exactly
        # once only when each lane writes its own LocalInvocationIndex.
        pending = {(payload, 0, builtin)}
    elif name == ARRAY:
        pending = {(payload, 0, i) for i in range(2)}
    else:
        pending = {(payload, 0)}
    paths = pending | {(payload, 0)}
    if name == GROUP:
        paths.update((builtin, i) for i in range(3))
    values = {}
    launched = False
    for key, op, args in _instructions(text, entry):
        if launched:
            raise IndirectOutput("Unexpected instructions after a task launch")
        if op in ("OpFunctionParameter", "OpLabel", "OpVariable"):
            continue
        if op in ("OpAccessChain", "OpInBoundsAccessChain"):
            base = pointers.get(args[1], ())
            indices = tuple(
                (
                    builtin
                    if indexed and values.get(index) == (builtin,)
                    else mesh._int(index, definitions)
                )
                for index in args[2:]
            )
            if not base or not indices or base + indices not in paths:
                raise IndirectOutput("Indirect task payload or input index")
            pointers[key] = base + indices
        elif op == "OpLoad":
            source = pointers.get(args[1], ())
            if not source or (source[0] == payload and (pending or indexed)):
                raise IndirectOutput("Unverified task load")
            values[key] = source
        elif (
            op == "OpCompositeExtract"
            and name == GROUP
            and values.get(args[1]) == (builtin,)
        ):
            values[key] = (builtin, int(args[2]))
        elif op == "OpBitcast":
            mesh._int(key, definitions)
        elif op == "OpStore":
            dest, value = args[:2]
            path = pointers.get(dest)
            if path in pending:
                if value not in values:
                    mesh._int(value, definitions)
                pending.remove(path)
            elif path == (payload,) and values.get(value) == (payload,):
                # A single invocation can reload and forward its own record.
                continue
            elif (
                path is None
                and builtin
                and values.get(value) == (builtin,)
                and definitions[dest][0] == "OpVariable"
                and definitions[dest][1][1] == "Function"
            ):
                pointers[dest] = (builtin,)
            else:
                raise IndirectOutput("Unexpected task payload writer")
        elif op == "OpControlBarrier" and not pending and not indexed:
            continue
        elif op == "OpEmitMeshTasksEXT" and not pending:
            _single_group(args, payload, definitions)
            launched = True
        else:
            raise IndirectOutput("Expected a straight-line task write and launch")
    if not launched:
        raise IndirectOutput("Expected a single mesh workgroup per task")


def _single_group(args, payload, definitions):
    from tests.conformance.interface import InterfaceChanged

    if args[3:] != [payload]:
        raise InterfaceChanged("Task launch does not pass the declared payload")
    if [mesh._int(i, definitions) for i in args[:3]] != [1, 1, 1]:
        raise IndirectOutput("Expected a single mesh workgroup per task")


def _lane_branches(text, entry, definitions, payload, builtin):
    """Each lane stores its own slot, then both reach the same launch."""

    def require(condition):
        if not condition:
            raise IndirectOutput("Unproven task lane ownership or launch")

    functions = mesh._functions(text)
    require(set(functions) == {entry})
    code = _operations(functions[entry], {})

    def read(op, *operands):
        key, opcode, args = next(code, (None, None, ()))
        require(opcode == op and len(operands) == len(args))
        require(all(want is None or want == got for want, got in zip(operands, args)))
        return key, args

    read("OpLabel")
    lane, _ = read("OpLoad", None, builtin)
    test, args = read("OpIEqual", None, lane, None)
    require(mesh._int(args[2], definitions) == 0)
    _, (join, _) = read("OpSelectionMerge", None, "None")
    _, (_, first, second) = read("OpBranchConditional", test, None, None)
    for slot, label in enumerate((first, second)):
        require(read("OpLabel")[0] == label)
        pointer, args = read("OpInBoundsAccessChain", None, payload, None, None)
        require([mesh._int(i, definitions) for i in args[2:]] == [0, slot])
        _, (_, value) = read("OpStore", pointer, None)
        # Any literal data is safe. Only the rendered pixels can prove its value.
        mesh._int(value, definitions)
        read("OpBranch", join)

    require(read("OpLabel")[0] == join)
    # rust-gpu wraps the intrinsic in a literal true branch. Even a guard
    # that seems true for both lanes can leave the launch divergent on Mesa.
    _, (end, _) = read("OpSelectionMerge", None, "None")
    _, (guard, launch, dead) = read("OpBranchConditional", None, None, None)
    require(definitions[guard][0] == "OpConstantTrue")
    require(read("OpLabel")[0] == launch)
    _, op, args = next(code, (None, None, None))
    require(op == "OpEmitMeshTasksEXT")
    _single_group(args, payload, definitions)
    require(read("OpLabel")[0] == dead)
    read("OpBranch", end)
    require(read("OpLabel")[0] == end)
    read("OpUnreachable")
    require(next(code, None) is None)


def entry(text, name, *, language=""):
    from tests.conformance.interface import InterfaceChanged

    entries = re.findall(r'^\s*OpEntryPoint (\w+) (%\S+) "([^"]+)"(.*)$', text, re.M)
    if len(entries) != 1 or entries[0][0] != "TaskEXT":
        raise InterfaceChanged("Expected one task shader")
    _, entry_id, symbol, slots = entries[0]
    modes = re.findall(r"^\s*OpExecutionMode(?:Id)? %\w+ (.+)$", text, re.M)
    width = 2 if name == LANES else 1
    if modes != [f"LocalSize {width} 1 1"]:
        raise IndirectOutput(f"Expected task workgroup size {width} x 1 x 1")
    decorations, members, definitions = vertices._annotations(text)
    # WorkgroupSize overrides LocalSize when both are present.
    for key, tag in list(decorations.items()):
        if tag == ["BuiltIn", "WorkgroupSize"]:
            values = mesh._values(key, definitions)
            if [mesh._int(i, definitions) for i in values] != [width, 1, 1]:
                raise IndirectOutput(f"Expected task workgroup size {width} x 1 x 1")
            del decorations[key]
    payload, builtin = _interface(slots, name, definitions, decorations, members)
    if name == LANES and language == "rust":
        _lane_branches(text, entry_id, definitions, payload, builtin)
    else:
        _launch(text, entry_id, definitions, payload, builtin, name)
    return symbol
