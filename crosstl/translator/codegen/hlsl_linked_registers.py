"""The registers of the values that one Direct3D stage hands to the next.

Direct3D links an input to the output of the same semantic, and both need the same register (error 660 of Direct3D 12's
debug layer, ``CREATEGRAPHICSPIPELINESTATE_SHADER_LINKAGE_REGISTERINDEX``). DXC gives out the registers in the order of
the declarations, and in SPIR-V the locations. A pixel shader that leaves out an output, orders them differently or
declares ``SV_IsFrontFace`` in front of them got other registers, and the pipeline could not be made::

    struct VOut { float4 p : SV_POSITION; float2 uv : TEXCOORD0; float4 c : TEXCOORD1; };    // p v0, uv v1, c v2
    float4 PSMain(bool front : SV_IsFrontFace, float4 c : TEXCOORD1) : SV_Target             // front v0, c v1

:func:`link_registers` declares the inputs as the stage before writes them, with those that the shader does not read
up to the last one that it reads, and the values that the rasterizer makes behind them::

    float4 PSMain(float4 p : SV_POSITION, float2 uv : TEXCOORD0, float4 c : TEXCOORD1, bool front : SV_IsFrontFace)

A program that holds several stages an input could come from, with other registers in each, stays as it is, and so does
one whose stages declare a semantic with different types. The outputs of a mesh shader link by semantic alone (DirectX
mesh shader specification, "Signatures").
"""

from __future__ import annotations

import re
from typing import NamedTuple

__all__ = ["link_registers"]

_ENTRY = re.compile(
    r"^(?P<result>[A-Za-z_][\w<>, ]*?)\s+(?P<name>(?P<stage>VS|HS|DS|GS|PS)Main(?:_\d+)?)\((?P<parameters>[^;{}]*)\)"
    r"(?:\s*:\s*(?P<semantic>\w+))?\s*(?=\{)",
    re.M,
)
_STRUCT = re.compile(r"^struct (?P<name>\w+) \{\n(?P<body>.*?)^\};", re.M | re.S)
_ELEMENT = re.compile(
    r"\s*(?P<modifiers>(?:(?:const|in|out|inout|precise|nointerpolation|linear|centroid|noperspective|sample|"
    r"row_major|column_major)\b\s*)*)(?P<type>[A-Za-z_]\w*)\s+(?P<name>[A-Za-z_]\w*)\s*(?P<array>(?:\[\w+\]\s*)*)"
    r"(?::\s*(?P<semantic>[A-Za-z_]\w*?)(?P<index>\d*)\s*)?;?\s*"
)
_STREAM = re.compile(r"\b(?:Point|Line|Triangle)Stream\s*<\s*(\w+)\s*>")
_OUTPUT = re.compile(r"(?:\w+\s+)*?out\s+([A-Za-z_]\w*)\s+\w+")
_PATCH = re.compile(r"\b(?:InputPatch|OutputPatch)\s*<\s*(\w+)\s*,[^>]*>")
_PRIMITIVE = re.compile(
    r"\b(?:point|line|triangle|lineadj|triangleadj)\s+(\w+)\s+\w+\s*\["
)
_INTERPOLATION = ("nointerpolation", "linear", "centroid", "noperspective", "sample")
_INTEGER = re.compile(r"(?:bool|u?int(?:16_t|64_t)?|min1[26]u?int)[1-4]?(?:x[1-4])?")
# The stages that a stage can read from, the nearest first.
_SOURCES = {
    "HS": ("VS",),
    "DS": ("HS",),
    "GS": ("DS", "VS"),
    "PS": ("GS", "DS", "VS"),
}
_POSITION = ("SV_POSITION", 0)
_CONSERVATIVE_DEPTHS = frozenset({"SV_DEPTHLESSEQUAL", "SV_DEPTHGREATEREQUAL"})
# These take an input itself, not a copy of it.
_INPUT_ONLY = re.compile(r"\b(?:EvaluateAttribute|GetAttribute)\w+")
# What the rasterizer or the input assembler makes for a stage, when the one before does not write it.
_GENERATED = frozenset(
    "SV_ISFRONTFACE SV_PRIMITIVEID SV_SAMPLEINDEX SV_COVERAGE SV_INNERCOVERAGE SV_BARYCENTRICS SV_VIEWID "
    "SV_RENDERTARGETARRAYINDEX SV_VIEWPORTARRAYINDEX SV_SHADINGRATE SV_INSTANCEID SV_VERTEXID SV_GSINSTANCEID "
    "SV_OUTPUTCONTROLPOINTID SV_DOMAINLOCATION SV_TESSFACTOR SV_INSIDETESSFACTOR SV_CULLPRIMITIVE".split()
)


class _Element(NamedTuple):
    text: str  # The declaration, without what separates it from the next.
    name: str
    semantic: tuple  # The upper-case name and the index.
    shape: tuple  # The type and the array extents.
    interpolation: tuple


class _Struct(NamedTuple):
    start: int
    end: int
    elements: (
        list | None
    )  # ``None`` for a structure that is no plain list of semantics.


class _Entry(NamedTuple):
    stage: str
    name: str
    start: int
    end: int
    parameters: list
    result: str
    semantic: str | None


def link_registers(code: str) -> str:
    """``code`` with the inputs of each stage in the registers that the stage before writes."""
    code = _with_centroid_positions(code)
    if len({match["stage"] for match in _ENTRY.finditer(code)}) < 2:
        return code
    code = _interpolated(code)
    position = 0
    while True:
        entries = _entries(code)
        structs = _structs(code)
        for number in range(position, len(entries)):
            changed = _linked(code, entries, structs, entries[number])
            position = number + 1
            if changed is not None:
                code = changed
                break
        else:
            return code


def _with_centroid_positions(code):
    """``code`` whose pixel shaders with a conservative depth read the position at the centroid.

    DXC refuses another interpolation than this one and the one per sample ("Interpolation mode for PS input position
    must be linear_noperspective_centroid or linear_noperspective_sample when outputting oDepthGE or oDepthLE").
    """
    structs = _structs(code)
    edits = {}
    for entry in _entries(code):
        written = (_written(entry, structs) or ()) if entry.stage == "PS" else ()
        if not any(element.semantic[0] in _CONSERVATIVE_DEPTHS for element in written):
            continue
        parameters = list(entry.parameters)
        for parameter, name, elements in _read(entry, structs) or ():
            stated = [
                (
                    _with_interpolation(element, ("centroid", "noperspective"))
                    if element.semantic == _POSITION
                    and "sample" not in element.interpolation
                    else element
                )
                for element in elements
            ]
            if stated == elements:
                continue
            if name is None:
                parameters[parameters.index(parameter)] = stated[0].text
            else:
                body = "".join(f"{_member(element)}\n" for element in stated)
                edits[structs[name].start] = (structs[name].end, body)
        if parameters != entry.parameters:
            edits[entry.start] = (entry.end, ", ".join(parameters))
    return _edited(code, [(start, *edit) for start, edit in edits.items()])


def _interpolated(code):
    """``code`` whose outputs state the interpolation of the inputs they go to.

    DXC puts values of one interpolation into a register only, in the outputs as well.
    """
    entries, structs = _entries(code), _structs(code)
    wanted = (
        {}
    )  # Structure of a writer -> semantic -> the interpolations of its readers.
    for reader in entries:
        inputs = _read(reader, structs) if reader.stage == "PS" else None
        read = [element for _, _, elements in inputs or () for element in elements]
        for writer in entries:
            if writer.stage not in _SOURCES["PS"] or not read:
                continue
            written = _written(writer, structs)
            if written and _order(written, read) is not None:
                name = _output_structure(writer, structs)
                for element in read:
                    wanted.setdefault(name, {}).setdefault(element.semantic, set()).add(
                        element.interpolation
                    )
    edits = []
    for name, semantics in wanted.items():
        elements = structs[name].elements if name else []
        stated = [
            (
                _with_interpolation(element, *semantics.get(element.semantic, ()))
                if len(semantics.get(element.semantic, ())) == 1
                else element
            )
            for element in elements
        ]
        if stated != elements:
            body = "".join(f"{_member(element)}\n" for element in stated)
            edits.append((structs[name].start, structs[name].end, body))
    return _edited(code, edits)


def _output_structure(entry, structs):
    """The name of the only structure that ``entry`` writes, or ``None``."""
    if entry.stage == "GS":
        names = {match[1] for match in map(_STREAM.search, entry.parameters) if match}
    else:
        names = {
            match[1] for match in map(_OUTPUT.fullmatch, entry.parameters) if match
        }
        names = ({entry.result} | names) & structs.keys()
    return names.pop() if len(names) == 1 else None


def _with_interpolation(element, interpolation):
    if element.interpolation == interpolation:
        return element
    kept = re.sub(rf"\b(?:{'|'.join(_INTERPOLATION)})\s+", "", element.text)
    text = re.sub(
        rf"\b{re.escape(element.shape[0])}(?=\s+{re.escape(element.name)}\b)",
        " ".join([*interpolation, element.shape[0]]),
        kept,
    )
    return element._replace(text=text, interpolation=interpolation)


def _edited(code, edits):
    for start, end, text in sorted(edits, reverse=True):
        code = code[:start] + text + code[end:]
    return code


def _entries(code):
    return [
        _Entry(
            match["stage"],
            match["name"],
            match.start("parameters"),
            match.end("parameters"),
            _split(match["parameters"]),
            match["result"].strip(),
            match["semantic"],
        )
        for match in _ENTRY.finditer(code)
    ]


def _split(parameters):
    """The parameters of the list, commas between angle brackets or parentheses aside."""
    found, depth, start = [], 0, 0
    for i, character in enumerate(parameters):
        if character in "<([":
            depth += 1
        elif character in ">)]":
            depth -= 1
        elif character == "," and depth == 0:
            found.append(parameters[start:i].strip())
            start = i + 1
    last = parameters[start:].strip()
    return [*found, last] if last else found


def _structs(code):
    structs = {}
    for match in _STRUCT.finditer(code):
        elements, held = [], []
        for line in match["body"].splitlines():
            if not line.strip():
                continue
            held.append(line)
            if line.lstrip().startswith(
                ("#", "[[", "//")
            ) and not line.rstrip().endswith(";"):
                continue
            elements.append(_element("\n".join(held)))
            held = []
        plain = bool(elements) and None not in elements and not held
        structs[match["name"]] = _Struct(
            match.start("body"), match.end("body"), elements if plain else None
        )
    return structs


def _element(text):
    """The declaration ``text`` with a semantic, or ``None``."""
    lines = [
        line
        for line in text.splitlines()
        if not line.lstrip().startswith(("#", "//"))
        and not re.fullmatch(r"\s*\[\[.*\]\]\s*", line)
    ]
    declared = re.sub(r"\[\[.*?\]\]", " ", " ".join(lines))
    match = _ELEMENT.fullmatch(declared)
    if match is None or match["semantic"] is None:
        return None
    modifiers = match["modifiers"].split()
    interpolation = tuple(word for word in _INTERPOLATION if word in modifiers)
    if not interpolation and _INTEGER.fullmatch(match["type"]):
        interpolation = ("nointerpolation",)
    return _Element(
        text,
        match["name"],
        (match["semantic"].upper(), int(match["index"] or 0)),
        (match["type"], re.sub(r"\s", "", match["array"])),
        tuple(word for word in interpolation if word != "linear"),
    )


def _written(entry, structs):
    """The elements that ``entry`` hands to the next stage, or ``None``."""
    if entry.stage == "GS":
        struct = structs.get(_output_structure(entry, structs))
        return struct.elements if struct else None
    elements = []
    if entry.result in structs:
        elements += structs[entry.result].elements or [None]
    elif entry.semantic:
        elements.append(_element(f"{entry.result} result : {entry.semantic}"))
    for parameter in entry.parameters:
        held = _OUTPUT.fullmatch(parameter)
        if held and held[1] in structs:
            elements += structs[held[1]].elements or [None]
        elif re.match(r"(?:\w+\s+)*?out\s", parameter):
            elements.append(_element(parameter))
    return None if None in elements else elements


def _read(entry, structs):
    """``(parameter, structure or None, elements)`` for each input of ``entry``, or ``None``."""
    inputs = []
    for parameter in entry.parameters:
        if re.match(r"(?:\w+\s+)*?(?:out|inout)\s", parameter):
            continue
        if entry.stage == "PS":
            held = re.fullmatch(r"(?:(?:const|in)\s+)*(\w+)\s+\w+", parameter)
        else:
            held = _PATCH.search(parameter) or _PRIMITIVE.search(parameter)
            if held is None:
                continue  # What the tessellator makes, or a patch constant.
        if held:
            struct = structs.get(held[1])
            if struct is None or struct.elements is None:
                return None
            inputs.append((parameter, held[1], struct.elements))
            continue
        element = _element(parameter)
        if element is None:
            return None
        inputs.append((parameter, None, [element]))
    return inputs


def _linked(code, entries, structs, reader):
    """``code`` with the inputs of ``reader`` as the stage before writes them, or ``None`` when nothing changes."""
    inputs = _read(reader, structs) if reader.stage in _SOURCES else None
    if not inputs:
        return None
    read = [element for _, _, elements in inputs for element in elements]
    for stage in _SOURCES[reader.stage]:
        orders = []
        for entry in entries:
            written = _written(entry, structs) if entry.stage == stage else None
            order = written and _order(written, read)
            if order and _same(order, read):
                return None
            if order and not any(_same(order, other) for other in orders):
                orders.append(order)
        if orders:
            return (
                _declared(code, structs, reader, inputs, orders[0])
                if len(orders) == 1
                else None
            )
    return None


def _same(order, read):
    return [element.semantic for element in order] == [
        element.semantic for element in read
    ]


def _order(written, read):
    """The declarations that give each element of ``read`` its register in ``written``, or ``None``."""
    outputs = {element.semantic: element for element in written}
    made = [
        element
        for element in read
        if element.semantic not in outputs and element.semantic[0] in _GENERATED
    ]
    linked = {element.semantic: element for element in read if element not in made}
    if (
        not linked
        or len(linked) + len(made) != len(read)
        or not linked.keys() <= outputs.keys()
    ):
        return None
    order = []
    for element in written:
        own = linked.pop(element.semantic, None)
        if own and own.shape != element.shape:
            return None
        order.append(own or element)
        if not linked:
            return [*order, *made]
    return None


def _declared(code, structs, reader, inputs, order, spread=frozenset()):
    """``code`` with the inputs of ``reader`` in ``order``.

    The structures of the inputs in ``spread`` become locals, filled from a parameter for each member.
    """
    owners = {
        element.semantic: number
        for number, (_, _, elements) in enumerate(inputs)
        for element in elements
    }
    names = {element.name for _, _, elements in inputs for element in elements}
    # A parameter would hide what the body names alike.
    finish = code.find("\n}", reader.end)
    body = code[reader.start : finish]
    names.update(re.findall(r"[A-Za-z_]\w*", body))
    groups = []  # ``[number of the input, declarations]`` in the new order.
    waiting, copies = [], []
    for element in order:
        owner = owners.get(element.semantic)
        if owner is None:
            waiting.append(_unread(element, names))
            continue
        struct = inputs[owner][1]
        if groups and groups[-1][0] == owner:
            groups[-1][1] += [*waiting, element]
        elif struct is None or owner in spread:
            groups += [[None, [unread]] for unread in waiting]
            if struct is None:
                groups.append([owner, [element]])
            else:
                local = inputs[owner][0].split()[-1]
                parameter = _named(element, names, f"{local}_{element.name}")
                copies.append(f"    {local}.{element.name} = {parameter.name};\n")
                groups.append([None, [parameter]])
        else:
            groups.append([owner, [*waiting, element]])
        waiting = []
    numbers = [number for number, _ in groups if number is not None]
    fixed = {number for number in numbers if numbers.count(number) > 1}
    fixed |= {
        number
        for number, elements in groups
        if number is not None
        and inputs[number][1] is not None
        and not _same(elements, inputs[number][2])
        and not _may_change(code, structs, reader, inputs[number][1])
    }
    if fixed:
        # Members of two inputs alternate, or something else needs the structure as it is.
        if reader.stage != "PS" or _INPUT_ONLY.search(body):
            return None
        return _declared(code, structs, reader, inputs, order, spread | fixed)
    edits = []
    for number in spread:
        parameter, name, _ = inputs[number]
        copies.insert(0, f"    {name} {parameter.split()[-1]};\n")
    if copies:
        start = code.index("{\n", reader.end) + 2
        edits.append((start, start, "".join(copies)))
    parameters = [
        parameter
        for parameter in reader.parameters
        if parameter not in {i[0] for i in inputs}
    ]
    ordered = []
    for number, elements in groups:
        if number is None:
            ordered.append(_parameter(elements[0]))
            continue
        parameter, name, before = inputs[number]
        ordered.append(parameter)
        if name is not None and not _same(elements, before):
            members = "".join(f"{_member(element)}\n" for element in elements)
            edits.append((structs[name].start, structs[name].end, members))
    edits.append((reader.start, reader.end, ", ".join([*ordered, *parameters])))
    return _edited(code, edits)


def _named(element, names, name):
    """``element`` as an input called ``name``, or alike when ``names`` holds that already."""
    while name in names:
        name += "_"
    names.add(name)
    text = re.sub(
        rf"\b{re.escape(element.name)}\b(?=\s*(?:\[\w+\]\s*)*:)", name, element.text
    )
    text = re.sub(r"\bout\s+", "", text, count=1)
    return element._replace(text=text, name=name)


def _unread(element, names):
    """``element`` of the stage before under a name that the reader does not use."""
    found = _named(element, names, element.name)
    if (
        element.interpolation == ("nointerpolation",)
        and "nointerpolation" not in found.text
    ):
        kind = re.escape(element.shape[0])
        text = re.sub(
            rf"\b{kind}(?=\s+{found.name}\b)",
            f"nointerpolation {element.shape[0]}",
            found.text,
        )
        return found._replace(text=text)
    return found


def _parameter(element):
    """``element`` as a parameter; lines of the preprocessor stay on their own."""
    text = element.text.strip().rstrip(";").rstrip()
    return f"\n{text}" if text.startswith("#") else text


def _member(element):
    """``element`` as the member of a structure."""
    text = element.text.strip("\n").rstrip()
    indent = "" if text.startswith((" ", "#")) else "    "
    return f"{indent}{text}" + ("" if text.endswith(";") else ";")


def _may_change(code, structs, reader, name):
    """Whether structure ``name`` is only an input of stages like ``reader``, and is never made from a list."""
    if re.search(rf"\b{name}\s+\w+(?:\[\w*\])*\s*=\s*\{{|\b{name}\s*\(", code):
        return False
    for entry in _entries(code):
        if entry.stage == reader.stage:
            used = entry.result
        else:
            used = " ".join([entry.result, *entry.parameters])
        if re.search(rf"\b{name}\b", used):
            return False
    return not any(
        re.search(rf"\b{name}\b", code[struct.start : struct.end])
        for other, struct in structs.items()
        if other != name
    )
