"""Traces that call Metal's intersection functions, in terms of inline ray queries and tables of functions.

``i.intersect(r, scene, mask, table, payload)`` calls a function of the table for each non-opaque triangle and each
bounding box that the ray meets (Metal Shading Language Specification, sections 5.1.6 and 6.19.2)::

    [[intersection(bounding_box, instancing)]]
    Hit sphere(float3 origin [[origin]], uint id [[primitive_id]], constant Sphere* s [[buffer(0)]]) { ... }

An inline query stops at the same candidates and leaves the decision to the shader. So the table becomes one of
``[[visible]]`` functions with one signature, which every target can call (:mod:`crosstl.translator.semantics
.function_tables`). Each intersection function keeps its body under another name, and a function with its own name reads
the arguments from a structure that describes the candidate::

    [[visible]] metal_verdict sphere(metal_candidate candidate, constant Sphere* table_s) { ... }

The place in the table is the instance's offset, which DXR and Vulkan call the contribution to the hit group index, plus
the index of the geometry. An empty place accepts a triangle and passes over a box.

A Metal host binds the buffers of intersection functions to the table. Here they are buffers of the kernel, named after
the table and the function's parameter: ``table_s``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import NamedTuple

from .text_scanners import (
    blank_comments,
    mask_comments_and_literals,
    split_top_level_commas,
)

__all__ = ["TableTraces", "lower_intersection_tables"]

_PREFIX = "metal_"
_FUNCTION = re.compile(r"\[\[\s*intersection\s*\(")
_TABLE = re.compile(
    r"(?<![\w:])(?:(?:metal\s*::\s*)?raytracing\s*::\s*)?intersection_function_table\s*<(?P<tags>[^<>;{}()]*)>"
    r"\s*&?\s*(?P<name>[A-Za-z_]\w*)(?P<binding>\s*\[\[)?"
)
_IS_NULL = re.compile(r"\bis_null_intersection_function_table\b")
_ATTRIBUTE = re.compile(r"\[\[(.*)\]\]", re.S)
_VERDICT_MEMBERS = ("accept_intersection", "continue_search", "distance")

# Attribute of a parameter: (type, value for a bounding box, value for a triangle). ``None`` stands for zero.
_INPUTS = {
    "origin": ("float3", "query.CandidateObjectRayOrigin()"),
    "direction": ("float3", "query.CandidateObjectRayDirection()"),
    "min_distance": ("float", "traced.min_distance"),
    "max_distance": ("float", "farthest"),
    "primitive_id": ("uint", "query.CandidatePrimitiveIndex()"),
    "geometry_id": ("uint", "query.CandidateGeometryIndex()"),
    "instance_id": ("uint", "query.CandidateInstanceIndex()"),
    "user_instance_id": ("uint", "query.CandidateInstanceID()"),
    "geometry_intersection_function_table_offset": (
        "uint",
        "query.CandidateGeometryIndex()",
    ),
    "instance_intersection_function_table_offset": (
        "uint",
        "query.CandidateInstanceContributionToHitGroupIndex()",
    ),
    "world_space_origin": ("float3", "query.WorldRayOrigin()"),
    "world_space_direction": ("float3", "query.WorldRayDirection()"),
    "object_to_world_transform": ("float4x3", "query.CandidateObjectToWorld3x4()"),
    "world_to_object_transform": ("float4x3", "query.CandidateWorldToObject3x4()"),
}
_TRIANGLE_INPUTS = {
    "barycentric_coord": (
        "float2",
        "float2(0.0f)",
        "query.CandidateTriangleBarycentrics()",
    ),
    "front_facing": ("bool", "false", "query.CandidateTriangleFrontFace()"),
    "distance": ("float", "0.0f", "query.CandidateTriangleRayT()"),
}
# A query stops at a triangle only if it is not opaque.
_BOX_INPUTS = {
    "opaque": ("bool", "false", "!query.CandidateProceduralPrimitiveNonOpaque()"),
}


class _Buffer(NamedTuple):
    """A buffer of an intersection function: its place in the table, declaration and further attributes."""

    index: str
    declared: str
    conditions: tuple
    name: str


@dataclass
class _Function:
    """An ``[[intersection(...)]]`` function of the source."""

    start: int
    end: int
    name: str
    result: str
    triangle: bool
    tags: frozenset
    parameters: list  # (declaration up to the name, name, attribute, its arguments)
    body: str  # behind as many line breaks as the declaration has


@dataclass
class _Family:
    """The intersection functions of one list of tags, which one table can hold."""

    suffix: str
    functions: list
    payload: str | None = None
    buffers: list = field(default_factory=list)

    def signature(self):
        types = [f"{_PREFIX}candidate{self.suffix}"]
        if self.payload is not None:
            types.append(f"thread {self.payload}&")
        types += [buffer.declared for buffer in self.buffers]
        return f"{_PREFIX}verdict({', '.join(types)})"


class TableTraces(NamedTuple):
    """What :func:`lower_intersection_tables` needs from the lowering of the rest of the library.

    ``calls(code)`` finds the member calls of the intersectors, ``refuse(reason)`` makes the error, ``descriptor`` is
    the text that describes the ray ``traced``, and ``outcome`` the text that returns the result of ``query``.
    """

    calls: object
    refuse: object
    descriptor: str
    outcome: str


def lower_intersection_tables(code, library):
    """Rewrite the traces of ``code`` that take a table of intersection functions, whose names ``library`` lowered.

    Returns the code, the structures to declare, the functions that trace, and the position in the code of the first use of
    the structures. The position is ``None`` when no trace takes a table.
    """
    masked = mask_comments_and_literals(code)
    tables = {}
    for match in _TABLE.finditer(masked):
        tags = _tag_set(match.group("tags"))
        if tables.setdefault(match.group("name"), tags) != tags:
            raise library.refuse(
                f"two intersection function tables named '{match.group('name')}' have different tags"
            )
    traces = [
        (start, receiver, arguments, end, place)
        for start, receiver, method, arguments, end in library.calls(code)
        if method == "intersect"
        and (place := _table_place(arguments, tables, library)) is not None
    ]
    if not traces:
        return code, "", "", None
    lowering = _Lowering(code, masked, tables, library)
    code, first = lowering.rewrite(traces)
    return code, lowering.declarations(), lowering.traces_text(), first


def _tag_set(text):
    names = (
        re.sub(r"^.*::\s*", "", tag.strip(), flags=re.S) for tag in text.split(",")
    )
    return frozenset(name for name in names if name)


def _split(text):
    """The parts of a list between its commas, without comments."""
    parts = split_top_level_commas(
        blank_comments(text), lambda source, at: (source[at], 1)
    )
    return [part.strip() for part in parts if part.strip()]


def _table_place(arguments, tables, library):
    """The position of the table among the ``arguments`` of ``intersect``, or ``None``."""
    place = next((i for i, a in enumerate(arguments) if a.strip() in tables), None)
    if place is None and len(arguments) > 3:
        raise library.refuse(
            "'intersector::intersect' with a time, or with an intersection function table that is no parameter of its "
            "own, has no CrossGL equivalent"
        )
    if place is not None and (place not in (2, 3) or len(arguments) > place + 2):
        raise library.refuse(
            "'intersector::intersect' takes a ray, an acceleration structure, a mask, an intersection function table "
            f"and a payload; it has the arguments ({', '.join(arguments)})"
        )
    return place


def _closing(masked, position):
    """The end of the brackets that open at ``position``."""
    depth = 0
    for index in range(position, len(masked)):
        if masked[index] in "([{":
            depth += 1
        elif masked[index] in ")]}":
            depth -= 1
            if not depth:
                return index + 1
    return len(masked)


def _replace(code, pieces):
    """``code`` with ``pieces``, each a start, an end and a text, that keep the numbers of the lines behind them."""
    for start, end, text in sorted(pieces, reverse=True):
        lines = code.count("\n", start, end) - text.count("\n")
        code = code[:start] + text + "\n" * lines + code[end:]
    return code


class _Lowering:
    def __init__(self, code, masked, tables, library):
        self.code = code
        self.masked = masked
        self.tables = tables
        self.library = library
        self.functions = [
            function
            for match in _FUNCTION.finditer(masked)
            if (function := self.read_function(match)) is not None
        ]
        self.families = {}

    # Reading ----------------------------------------------------------------------------------------------------------

    def read_function(self, match):
        """The definition of the intersection function whose attribute starts at ``match``, or ``None``."""
        attribute_end = _closing(self.masked, match.start())
        kind, *tags = _split(self.masked[match.end() : attribute_end - 2].rstrip()[:-1])
        opening = self.masked.find("(", attribute_end)
        closing = _closing(self.masked, opening)
        body = re.compile(r"\s*\{").match(self.masked, closing)
        head = re.fullmatch(
            r"\s*(.*?)\b([A-Za-z_]\w*)\s*", self.code[attribute_end:opening], re.S
        )
        if body is None or head is None:
            return None
        end = _closing(self.masked, body.end() - 1)
        name = head.group(2)
        return _Function(
            match.start(),
            end,
            name,
            head.group(1).strip(),
            kind.strip() == "triangle",
            (
                _tag_set(",".join(tags))
                if kind.strip() != "curve"
                else frozenset({"curve"})
            ),
            [
                self.read_parameter(p, name)
                for p in _split(self.code[opening + 1 : closing - 1])
            ],
            "\n" * self.code.count("\n", match.start(), closing)
            + self.code[closing:end],
        )

    def read_parameter(self, text, function):
        attribute = _ATTRIBUTE.search(text)
        declaration = re.fullmatch(
            r"(.*?[\s*&])([A-Za-z_]\w*)\s*",
            text[: attribute.start()] if attribute else text,
            re.S,
        )
        if attribute is None or declaration is None:
            return text, "", None, ()
        names = _split(attribute.group(1))
        return (
            " ".join(declaration.group(1).split()).replace("ray_data ", "thread "),
            declaration.group(2),
            names[0].split("(")[0].strip(),
            tuple(names),
        )

    def family(self, table):
        """The functions that fit ``table``."""
        tags = self.tables[table]
        if tags not in self.families:
            fitting = [f for f in self.functions if f.tags == tags]
            if not fitting:
                raise self.library.refuse(
                    f"no intersection function of this program has the tags of the table '{table}', "
                    f"<{', '.join(sorted(tags))}>, so a target without pointers to functions cannot call them"
                )
            family = _Family(
                str(len(self.families) + 1) if self.families else "", fitting
            )
            self.families[tags] = family
            for function in fitting:
                self.read_inputs(family, function)
        return self.families[tags]

    def read_inputs(self, family, function):
        """Note the payload and the buffers of ``function``, and refuse an input that a query does not have."""
        for declared, name, attribute, names in function.parameters:
            if attribute == "payload":
                payload = re.sub(r"\bthread\b|&", "", declared).strip()
                if family.payload not in (None, payload):
                    raise self.library.refuse(
                        f"intersection functions of one table take payloads of the types '{family.payload}' and "
                        f"'{payload}'"
                    )
                family.payload = payload
            elif attribute == "buffer":
                index = re.sub(r"\D", "", names[0])
                known = [(b.index, b.declared) for b in family.buffers]
                if (index, declared) not in known:
                    family.buffers.append(_Buffer(index, declared, names[1:], name))
            elif attribute not in {*_INPUTS, *_TRIANGLE_INPUTS, *_BOX_INPUTS}:
                raise self.library.refuse(
                    f"the parameter '{name or declared}' of the intersection function '{function.name}' "
                    + (
                        f"is '[[{attribute}]]', which no inline ray query reports"
                        if attribute
                        else "has no attribute that says what it receives"
                    )
                )

    # Writing ----------------------------------------------------------------------------------------------------------

    def rewrite(self, traces):
        pieces = []
        for start, receiver, arguments, end, place in traces:
            family = self.family(arguments[place].strip())
            pieces.append(
                (start, end, self.trace_call(family, receiver, arguments, place))
            )
        traced = {name for name, tags in self.tables.items() if tags in self.families}
        spans = [(start, end) for start, end, _text in pieces]
        for match in _TABLE.finditer(self.masked):
            if match.group("name") in traced:
                spans.append(match.span())
                pieces.append(
                    (*self.declaration_span(match), self.table_parameter(match))
                )
        # A helper that takes the table takes its buffers too.
        named = "|".join(sorted(traced))
        for match in re.finditer(
            rf"(?<=[(,])\s*(?P<name>{named})\s*(?=[,)])", self.masked
        ):
            if any(start <= match.start() < end for start, end in spans):
                continue
            if self.masked[: match.start() - 1].rstrip().endswith("function_table"):
                continue
            name = match.group("name")
            buffers = self.buffer_names(self.family(name), name)
            pieces.append((*match.span("name"), ", ".join([name, *buffers])))
        for match in _IS_NULL.finditer(self.masked):
            pieces.append((*match.span(), "is_null_visible_function_table"))
        for family in self.families.values():
            for function in family.functions:
                pieces.append(
                    (function.start, function.end, self.function_text(family, function))
                )
        code = _replace(self.code, pieces)
        return self.without_verdict_attributes(code), min(piece[0] for piece in pieces)

    def without_verdict_attributes(self, code):
        """``code`` whose results of intersection functions are ordinary structures, unless others still return them."""
        lowered = {id(f) for family in self.families.values() for f in family.functions}
        if any(id(function) not in lowered for function in self.functions):
            return code
        marks = "|".join(_VERDICT_MEMBERS)
        return re.sub(rf"\s*\[\[\s*(?:{marks})\s*\]\](?=\s*[;,=])", "", code)

    def buffer_names(self, family, table):
        names = []
        for buffer in family.buffers:
            name = f"{table}_{buffer.name}"
            names.append(f"{name}_{buffer.index}" if name in names else name)
        return names

    def declaration_span(self, match):
        """The table's parameter with its attribute."""
        if match.group("binding") is None:
            return match.span()
        return match.start(), _closing(self.masked, match.end() - 2)

    def table_parameter(self, match):
        """The declaration of the table and its buffers in the place of the parameter at ``match``."""
        name = match.group("name")
        family = self.family(name)
        start, end = self.declaration_span(match)
        attribute = self.code[match.end() - 2 : end] if match.group("binding") else ""
        text = (
            f"visible_function_table<{family.signature()}> {name} {attribute}".rstrip()
        )
        free = self.free_buffer(start) if attribute else None
        for number, (buffer, parameter) in enumerate(
            zip(family.buffers, self.buffer_names(family, name))
        ):
            text += f", {buffer.declared} {parameter}"
            if free is not None:
                places = [f"buffer({free + number})", *buffer.conditions]
                text += f" [[{', '.join(places)}]]"
        return text

    def free_buffer(self, position):
        """The first buffer index behind those of the entry point whose parameter stands at ``position``.

        Several tables of one entry point take turns.
        """
        opening = self.opening(position)
        parameters = self.masked[opening : _closing(self.masked, opening)]
        used = [int(n) for n in re.findall(r"\bbuffer\s*\(\s*(\d+)\s*\)", parameters)]
        taken = sum(
            len(self.family(match.group("name")).buffers)
            for match in _TABLE.finditer(self.masked, opening, position)
            if self.tables[match.group("name")] in self.families
        )
        return max(used, default=-1) + 1 + taken

    def opening(self, position):
        depth = 0
        for index in range(position - 1, -1, -1):
            if self.masked[index] in ")]}":
                depth += 1
            elif self.masked[index] in "([{":
                if not depth:
                    return index
                depth -= 1
        return 0

    def trace_call(self, family, receiver, arguments, place):
        traced, scene, *mask = (argument.strip() for argument in arguments[:place])
        table = arguments[place].strip()
        payload = [argument.strip() for argument in arguments[place + 1 :]]
        if family.payload is None:
            payload = []
        elif not payload:
            raise self.library.refuse(
                f"the intersection functions of the table '{table}' take a payload of the type '{family.payload}', and "
                "'intersector::intersect' passes none"
            )
        values = [receiver, traced, scene, *(mask or ["0xFFFFFFFFu"]), table, *payload]
        values += self.buffer_names(family, table)
        return f"{_PREFIX}trace_with_table{family.suffix}({', '.join(values)})"

    def function_text(self, family, function):
        """The function under another name, and the one of the table's signature that calls it."""
        kept, values = [], []
        for declared, name, attribute, names in function.parameters:
            kept.append(f"{declared} {name}")
            if attribute == "payload":
                values.append("payload")
            elif attribute == "buffer":
                index = re.sub(r"\D", "", names[0])
                number = next(
                    n
                    for n, buffer in enumerate(family.buffers)
                    if (buffer.index, buffer.declared) == (index, declared)
                )
                values.append(f"buffer{number}")
            else:
                values.append(f"candidate.{attribute}")
        parameters = [f"{_PREFIX}candidate{family.suffix} candidate"]
        if family.payload is not None:
            parameters.append(f"thread {family.payload}& payload")
        parameters += [
            f"{buffer.declared} buffer{number}"
            for number, buffer in enumerate(family.buffers)
        ]
        body = re.sub(r"\bray_data\b", "thread", function.body)
        return (
            f"{function.result} {_PREFIX}{function.name}({', '.join(kept)}){body} "
            f"[[visible]] {_PREFIX}verdict {function.name}({', '.join(parameters)}) {{ "
            f"{self.verdict_text(function, ', '.join(values))} }}"
        )

    def verdict_text(self, function, values):
        call = f"{_PREFIX}{function.name}({values})"
        text = f"{_PREFIX}verdict verdict; verdict.go_on = true; verdict.place = 0.0f; "
        if function.result == "bool":
            return f"{text}verdict.accept = {call}; return verdict;"
        members = self.verdict_members(function)
        text += f"{function.result} result = {call}; verdict.accept = result.{members['accept_intersection']}; "
        if "continue_search" in members:
            text += f"verdict.go_on = result.{members['continue_search']}; "
        if "distance" in members:
            text += f"verdict.place = result.{members['distance']}; "
        return text + "return verdict;"

    def verdict_members(self, function):
        """The members of the structure that ``function`` returns, by their attributes."""
        name = function.result.split()[-1] if function.result else ""
        head = re.search(rf"\bstruct\s+{re.escape(name)}\s*\{{", self.masked)
        body = (
            self.code[head.end() : _closing(self.masked, head.end() - 1)]
            if head
            else ""
        )
        found = {
            attribute: member
            for member, attribute in re.findall(
                rf"([A-Za-z_]\w*)\s*\[\[\s*({'|'.join(_VERDICT_MEMBERS)})\s*\]\]", body
            )
        }
        if "accept_intersection" not in found:
            raise self.library.refuse(
                f"the intersection function '{function.name}' returns '{function.result}', which has no member "
                "'[[accept_intersection]]'"
            )
        return found

    # Declarations -----------------------------------------------------------------------------------------------------

    def declarations(self):
        """The structures of the signature."""
        text = f"struct {_PREFIX}verdict {{ bool accept; bool go_on; float place; }}; "
        for family in self.families.values():
            fields = "".join(
                f" {self.input_of(name)[0]} {name};" for name in self.inputs(family)
            )
            text += f"struct {_PREFIX}candidate{family.suffix} {{{fields or ' uint kind;'} }}; "
        return text

    def inputs(self, family):
        """The attributes that the functions of ``family`` read."""
        read = {p[2] for function in family.functions for p in function.parameters}
        every = {**_INPUTS, **_TRIANGLE_INPUTS, **_BOX_INPUTS}
        return [name for name in every if name in read]

    @staticmethod
    def input_of(name):
        return {**_INPUTS, **_TRIANGLE_INPUTS, **_BOX_INPUTS}[name]

    def traces_text(self):
        """The function that traces with the tables of each family."""
        return " ".join(self.trace_text(family) for family in self.families.values())

    def trace_text(self, family):
        always, triangle, box = [], [], []
        for name in self.inputs(family):
            _type, value, *others = self.input_of(name)
            always.append(f"candidate.{name} = {value};")
            if others:
                chosen = triangle if name in _TRIANGLE_INPUTS else box
                chosen.append(f"candidate.{name} = {others[0]};")
        always = always or ["candidate.kind = 0u;"]
        payload = [f"thread {family.payload}& payload"] if family.payload else []
        buffers = [f"{b.declared} buffer{n}" for n, b in enumerate(family.buffers)]
        parameters = [
            f"{_PREFIX}intersector tracer",
            f"{_PREFIX}ray traced",
            "accelerationStructureEXT scene",
            "uint mask",
            f"visible_function_table<{family.signature()}> functions",
            *payload,
            *buffers,
        ]
        values = ["candidate"] + ["payload"] * len(payload)
        values += [f"buffer{n}" for n in range(len(buffers))]
        chosen = ""
        if triangle:
            chosen += f"if (is_triangle) {{ {' '.join(triangle)} }} "
        if box:
            chosen += f"if (!is_triangle) {{ {' '.join(box)} }} "
        candidate = f"{_PREFIX}candidate{family.suffix}"
        return f"""
{_PREFIX}intersection_result {_PREFIX}trace_with_table{family.suffix}({', '.join(parameters)}) {{
RayQuery<0> query; {self.library.descriptor} query.TraceRayInline(scene, tracer.flags, mask, {_PREFIX}desc);
while (query.Proceed()) {{
bool is_triangle = query.CandidateType() == 0u;
uint place = query.CandidateInstanceContributionToHitGroupIndex() + query.CandidateGeometryIndex();
if (functions[place] == nullptr) {{ if (is_triangle) {{ query.CommitNonOpaqueTriangleHit(); }} continue; }}
float farthest = traced.max_distance;
if (query.CommittedStatus() != 0u) {{ farthest = query.CommittedRayT(); }}
{candidate} candidate; {' '.join(always)} {chosen}
{_PREFIX}verdict verdict = functions[place]({', '.join(values)});
if (verdict.accept) {{
if (is_triangle) {{ query.CommitNonOpaqueTriangleHit(); }}
else if (verdict.place >= traced.min_distance && verdict.place <= farthest) {{
query.CommitProceduralPrimitiveHit(verdict.place); }} }}
if (!verdict.go_on) {{ query.Abort(); }} }}
{self.library.outcome} }}"""
