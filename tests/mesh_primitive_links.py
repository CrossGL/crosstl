"""Link shader models that decide fragment input frequency at pipeline creation."""

import re


def _leaves(text, storage):
    """The 32-bit scalar and vector locations used for mesh primitive payloads.

    The inputs are validated, single-stage spirv-dis --raw-id listings. Refuse
    packed components and unknown types instead of guessing their extent.
    """
    variables = dict(re.findall(rf"(%\d+) = OpVariable (%\d+) {storage}\b", text))
    primitive = set(re.findall(r"OpDecorate (%\d+) PerPrimitiveEXT\b", text))
    types = {
        key: (op, operands.split())
        for key, op, operands in re.findall(r"(%\d+) = (Op\w+) (.+)", text)
    }

    def slots(key):
        op, args = types[key]
        if op == "OpTypeStruct":
            return [slot for member in args for slot in slots(member)]
        if op == "OpTypeMatrix":
            return slots(args[0]) * int(args[1])
        if op == "OpTypeArray":
            constant, (_, length) = types[args[1]]
            assert constant == "OpConstant" and 0 < int(length) <= 32
            return slots(args[0]) * int(length)
        width = 1
        if op == "OpTypeVector":
            width = int(args[1])
            op, args = types[args[0]]
        assert op in ("OpTypeFloat", "OpTypeInt") and args[0] == "32"
        return [(op, *args, width)]

    for key, location in re.findall(r"OpDecorate (%\d+) Location (\d+)", text):
        if key not in variables:
            continue
        start = int(location)
        if storage == "Output" and key not in primitive:
            continue
        assert not re.search(rf"OpDecorate {key} (Component|Index)\b", text)
        op, (space, value) = types[variables[key]]
        assert op == "OpTypePointer" and space == storage
        if storage == "Output":
            # The outer dimension indexes primitives and consumes no locations.
            op, (value, _) = types[value]
            assert op == "OpTypeArray"
        yield key, start, slots(value), key in primitive


def primitive_link(mesh, fragment):
    """Preserve the compiled interfaces and resolve per-primitive inputs by location.

    DXC's semantic matching runs first. Slang and the Metal round trip already
    provide the final locations. An array on either side may occupy several
    adjacent locations on the other. Never change a stage's existing qualifier.
    """
    written = {}
    for _, start, types, _ in _leaves(mesh, "Output"):
        for location, shape in enumerate(types, start):
            assert location not in written, "overlapping primitive outputs"
            written[location] = shape
    if not written and " PerPrimitiveEXT" not in fragment:
        return fragment
    attach = []
    for key, start, types, decorated in _leaves(fragment, "Input"):
        if not decorated and written.keys().isdisjoint(
            range(start, start + len(types))
        ):
            continue
        for location, shape in enumerate(types, start):
            assert written.get(location) == shape, "incompatible primitive input"
        if not decorated:
            attach.append(f"OpDecorate {key} PerPrimitiveEXT")
    if not attach:
        return fragment

    capability = "OpCapability MeshShadingEXT"
    extension = 'OpExtension "SPV_EXT_mesh_shader"'
    lines = fragment.splitlines(keepends=True)
    present = {line.strip() for line in lines}
    before = next(
        i for i, line in enumerate(lines) if line.lstrip().startswith("OpDecorate ")
    )
    lines[before:before] = [f"{value}\n" for value in attach]
    after = (
        max(
            i
            for i, line in enumerate(lines)
            if line.lstrip().startswith("OpCapability ")
        )
        + 1
    )
    lines[after:after] = [
        f"{value}\n" for value in (capability, extension) if value not in present
    ]
    return "".join(lines)
