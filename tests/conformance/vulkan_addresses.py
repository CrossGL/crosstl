"""The single aligned word addressed through Slang's uniform pointer.

The first entry of vkrun's address table points at the first argument. Only
bind the table for an access through that entry, with no pointer arithmetic.
"""

import re

from .interface import InterfaceChanged, interface
from .vulkan_resources import _decorations, _definitions


def _one(items, description):
    found = list(items)
    if len(found) != 1:
        raise InterfaceChanged(f"Expected one {description}")
    return found[0]


def _stride(text, operand):
    return re.findall(
        rf"^\s*OpDecorate {re.escape(operand)} ArrayStride (\d+)$", text, re.M
    ) == ["4"]


def _check_access(text, defined, uniform, member, load):
    """Trace the sole physical access back to member zero of the address block."""
    pointer, word = _one(
        (
            (name, args[1])
            for name, (op, args) in defined.items()
            if op == "OpTypePointer"
            and len(args) == 2
            and args[0] == "PhysicalStorageBuffer"
        ),
        "physical pointer type",
    )
    if defined.get(word) != ("OpTypeInt", ["32", "1"]) or not _stride(text, pointer):
        raise InterfaceChanged("Expected a pointer to a signed 32-bit word")
    address, op, args = _one(
        (
            (name, op, args)
            for name, (op, args) in defined.items()
            if not op.startswith("OpType") and args[:1] == [pointer]
        ),
        "physical pointer value",
    )
    # The generated source casts a uint64_t. The native shader and its
    # round trip already carry a typed pointer in the uniform block.
    if member != pointer:
        if (
            defined.get(member) != ("OpTypeInt", ["64", "0"])
            or op != "OpConvertUToPtr"
            or len(args) != 2
        ):
            raise InterfaceChanged("Expected a direct uint64_t-to-pointer conversion")
        op, args = defined.get(args[1], ("", []))
    if op != "OpLoad" or len(args) != 2 or args[0] != member:
        raise InterfaceChanged("Expected a direct load of the uniform address")
    op, args = defined.get(args[1], ("", []))
    if (
        op != "OpAccessChain"
        or len(args) != 3
        or args[1] != uniform
        or defined.get(args[0]) != ("OpTypePointer", ["Uniform", member])
        or defined.get(args[2], ("", []))[0] != "OpConstant"
        or defined[args[2]][1][1:] != ["0"]
    ):
        raise InterfaceChanged("Expected uniform address zero")
    instructions = (line.split() for line in text.splitlines())
    use = _one(
        (words for words in instructions if address in words[1:]),
        "use of the physical pointer",
    )
    if load:
        valid = use[1:] == ["=", "OpLoad", word, address, "Aligned", "4"]
    else:
        valid = (
            len(use) == 5
            and use[:2] == ["OpStore", address]
            and use[3:] == ["Aligned", "4"]
        )
    if not valid:
        raise InterfaceChanged("Expected a single four-byte aligned word access")


def word_interface(path, operation):
    """Bind the address table at 0, the ordinary input and output at 1 and 2."""
    abi = interface(path, "spirv", 1, True, slots=(1, 2))
    if (
        operation not in ("load", "store")
        or abi["group"] != (1, 1, 1)
        or abi["constants"] != {"slot": 0, "kind": "uniform"}
        or abi.get("resources")
    ):
        raise InterfaceChanged(
            "Expected one invocation, one address uniform at zero and two storage buffers"
        )
    # The compiler embeds source text, including newlines, in debug strings.
    text = re.sub(r'"(?:[^"\\]|\\.)*"|;[^\n]*', '""', path.read_text())
    defined, decorations = _definitions(text), _decorations(text)
    load = operation == "load"
    types = (
        (("OpTypeFloat", ["32"]), ("OpTypeInt", ["32", "1"]))
        if load
        else (("OpTypeInt", ["32", "1"]), ("OpTypeInt", ["32", "0"]))
    )
    for slot in range(3):
        variable = _one(
            (
                name
                for name, info in decorations.items()
                if info == {"DescriptorSet": 0, "Binding": slot}
            ),
            f"variable in set zero at binding {slot}",
        )
        storage = "StorageBuffer" if slot else "Uniform"
        op, args = defined.get(variable, ("", []))
        if op != "OpVariable" or args[1:] != [storage]:
            raise InterfaceChanged(f"Expected {storage} at binding {slot}")
        op, args = defined.get(args[0], ("", []))
        if op != "OpTypePointer" or len(args) != 2 or args[0] != storage:
            raise InterfaceChanged(f"Expected a pointer to {storage} at binding {slot}")
        block = args[1]
        op, members = defined.get(block, ("", []))
        if (
            op != "OpTypeStruct"
            or len(members) != 1
            or not re.search(rf"^\s*OpDecorate {re.escape(block)} Block$", text, re.M)
            or re.findall(
                rf"^\s*OpMemberDecorate {re.escape(block)} 0 Offset (\d+)$", text, re.M
            )
            != ["0"]
        ):
            raise InterfaceChanged(
                f"Expected a block of one member at offset zero at binding {slot}"
            )
        if not slot:
            _check_access(text, defined, variable, members[0], load)
            continue
        op, args = defined.get(members[0], ("", []))
        if (
            op != "OpTypeRuntimeArray"
            or len(args) != 1
            or defined.get(args[0]) != types[slot - 1]
            or not _stride(text, members[0])
        ):
            raise InterfaceChanged(f"Unexpected word type or stride at binding {slot}")
    # A separate descriptor set keeps the pointed-to buffer inaccessible
    # through the shader's declared storage bindings.
    abi["bindings"] = ("1.2", 1, 2)
    abi["constants"]["kind"] = "uniform-addresses"
    return abi
