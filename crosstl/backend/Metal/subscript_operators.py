"""Calls of a structure's own ``operator[]``, such as ``range[i]`` with ``int operator[](int i) const``.

The importer lowers member functions to free functions from calls with a name and parentheses. ``x[i]`` with ``x`` of
such a structure means ``x.operator[](i)`` ([over.sub]/1), so each operator gets a named copy and the subscripts call
the copy. The operator itself stays in the structure: a subscript that no object could be found for is refused there.
"""

import re
from typing import Any, Iterable, List, Optional, Sequence, Set, Tuple

from .array_element_receivers import array_rank_at

__all__ = [
    "SUBSCRIPT_METHOD",
    "VALUE_SUBSCRIPT_RE",
    "drop_lowered_operators",
    "name_subscript_operators",
]

SUBSCRIPT_METHOD = "crosstl_subscript"
_OPERATOR_RE = re.compile(r"\boperator\s*\[\s*\]")
_EXPLICIT_CALL_RE = re.compile(r"(?<=[.>])\s*operator\s*\[\s*\]\s*(?=\()")
_ROOT_RE = re.compile(
    r"(?<![\w.>:])(?:(?P<object>[A-Za-z_]\w*)|\(\s*\*\s*(?P<pointer>[A-Za-z_]\w*)\s*\))"
    r"(?=\s*(?:\[(?!\[)|\.|->))"
)
_WHOLE_RE = re.compile(
    r"(?P<object>[A-Za-z_]\w*)|\(\s*\*\s*(?P<pointer>[A-Za-z_]\w*)\s*\)"
)
_MEMBER_RE = re.compile(r"\s*(?P<access>\.|->)\s*(?P<name>[A-Za-z_]\w*)")
_CALL_RE = re.compile(r"\s*\(")
_OPEN_RE = re.compile(r"\s*\[(?!\[)")
# Subscripts of values whose structure the text does not name.
VALUE_SUBSCRIPT_RE = re.compile(r"\)\s*\[(?!\[)|\bauto\b")
_VALUE_QUALIFIERS_RE = re.compile(
    r"\b(?:const|constexpr|inline|static|thread|threadgroup|device|constant)\b|&"
)

Edit = Tuple[int, int, str]


def name_subscript_operators(
    preprocessor: Any, code: str, structs: Sequence[Any], type_aliases: Any
) -> str:
    """``code`` with the subscripts of objects whose structure declares ``operator[]`` as calls of a named member."""
    if _OPERATOR_RE.search(code) is None:
        return code
    ignored = preprocessor._find_comment_and_literal_spans(code)
    owners = {
        struct.name: copies
        for struct in structs
        if (copies := _named_copies(preprocessor, code, struct, ignored))
    }
    if not owners:
        return code
    skipped = sorted(ignored + preprocessor._find_template_declaration_spans(code))
    by_name = {struct.name: struct for struct in structs}
    copies = [
        edit
        for struct in structs
        if struct.name in owners
        and all(method.name != SUBSCRIPT_METHOD for method in struct.methods)
        for edit in owners[struct.name]
    ]
    edits: List[Edit] = []
    places = _Places(preprocessor, code, by_name, type_aliases, owners)
    for match in _ROOT_RE.finditer(code):
        if preprocessor._containing_span(match.start(), skipped) is None:
            edits.extend(places.subscripts(match))
    edits.extend(places.deduced)
    for match in _EXPLICIT_CALL_RE.finditer(code):
        if preprocessor._containing_span(match.start(), skipped) is None:
            edits.append((*match.span(), SUBSCRIPT_METHOD))
    if not edits and VALUE_SUBSCRIPT_RE.search(code) is not None:
        # The code generator finds the operator of ``(a + b)[1]``. A reference it cannot carry.
        copies = [edit for edit in copies if "&" not in edit[2].partition("(")[0]]
    elif not edits:
        return code
    return (
        preprocessor._apply_text_replacements(code, copies + edits)
        if copies or edits
        else code
    )


def drop_lowered_operators(functions: Sequence[str], code: str) -> List[str]:
    """``functions`` without the named operators that ``code`` has from an earlier round of member lowering.

    The operator stays in its structure, so each round copies it again.
    """
    return [
        function
        for function in functions
        if SUBSCRIPT_METHOD not in function or function.strip() not in code
    ]


def _named_copies(
    preprocessor: Any, code: str, struct: Any, ignored: Sequence[Tuple[int, int]]
) -> List[Edit]:
    """Insertions that give each ``operator[]`` that ``struct`` defines a copy with a name."""
    start, end = struct.body_span
    copies: List[Edit] = []
    for match in _OPERATOR_RE.finditer(code, start, end):
        if preprocessor._containing_span(match.start(), ignored) is not None:
            continue
        head = max(code.rfind(";", start, match.start()), start - 1)
        head = max(code.rfind("}", start, match.start()), head) + 1
        brace = code.find("{", match.end(), end)
        close = None if brace < 0 else preprocessor._find_matching_brace(code, brace)
        if close is None or ";" in code[match.end() : brace]:
            continue
        definition = (
            f"{code[head:match.start()]}{SUBSCRIPT_METHOD}{code[match.end():close]}"
        )
        copies.append((close, close, definition))
    return copies


class _Places:
    """The structures of places such as ``tile.rows[i]``, by the declarations of their names."""

    def __init__(self, preprocessor, code, by_name, type_aliases, owners):
        self.preprocessor = preprocessor
        self.code = code
        self.by_name = by_name
        self.type_aliases = type_aliases
        self.owners = owners
        # ``Row`` for the ``auto`` of ``auto& row = matrix[1];``, where a subscript of ``row`` needs its structure.
        self.deduced: Set[Edit] = set()

    def subscripts(self, match) -> List[Edit]:
        """The edits that call the operators of the place that starts at ``match``, a match of ``_ROOT_RE``."""
        return self._walk(match)[1]

    def _declared(self, name, position, depth):
        """``(structure, levels)`` of ``name``, with the subscripts, or the ``*``, that give the structure."""
        if name == "this":
            around = _enclosing_struct(position, self.by_name.values())
            return (around, 1) if around is not None else None
        declaration, owner = self.preprocessor._receiver_struct_type_at(
            self.code, name, position, set(self.by_name), self.type_aliases
        )
        if declaration is None:
            return self._member_of_enclosing(name, position)
        end = declaration.declaration_end
        if owner is None:
            if declaration.declared_type != "auto" or depth > 8:
                return None
            place = self._initialized(end, depth)
            if place is not None and place[1] == 0 and place[0] in self.owners:
                start = declaration.type_position
                self.deduced.add((start, start + len("auto"), place[0]))
            return place
        return owner, declaration.raw_type_text.count("*") + array_rank_at(
            self.code, end
        )

    def _member_of_enclosing(self, name, position):
        """The type of the data member ``name`` of the structure whose method names it without ``this``."""
        around = _enclosing_struct(position, self.by_name.values())
        return self._member(around, name) if around is not None else None

    def _initialized(self, end, depth):
        """What ``auto& row = tile.rows[i];`` names, or the object that ``auto row = tile.rows[i];`` copies."""
        start = re.compile(r"\s*=\s*").match(self.code, end)
        match = start and _WHOLE_RE.match(self.code, start.end())
        if not match:
            return None
        place, _edits, stop = self._walk(match, depth + 1)
        return place if re.match(r"\s*;", self.code[stop:]) else None

    def _member(self, owner, name):
        member_type = self.by_name[owner].data_member_types.get(name, "")
        levels = member_type.count("*") + member_type.count("[")
        named = _VALUE_QUALIFIERS_RE.sub(
            "", re.sub(r"\*|\[.*", " ", member_type)
        ).strip()
        return (named, levels) if named in self.by_name else None

    def _referenced(self, owner, name):
        """The structure that the methods ``name`` of ``owner`` return a reference to."""
        returned = {
            method.return_type.strip().endswith("&")
            and _VALUE_QUALIFIERS_RE.sub("", method.return_type).strip()
            for method in self.by_name[owner].methods
            if method.name == name
        }
        named = returned.pop() if len(returned) == 1 else ""
        return (named, 0) if named in self.by_name else None

    def _returned(self, owner):
        """The structure that the operators of ``owner`` return."""
        returned = {
            _VALUE_QUALIFIERS_RE.sub(
                "", definition.partition(SUBSCRIPT_METHOD)[0]
            ).strip()
            for _start, _end, definition in self.owners[owner]
        }
        named = returned.pop() if len(returned) == 1 else ""
        return (named, 0) if named in self.by_name else None

    def _walk(self, match, depth=0):
        """``(place, edits, end)`` of the steps after a name: members, elements and operators."""
        code, start, position = self.code, match.start(), match.end()
        name = match.group("object") or match.group("pointer")
        place = self._declared(name, start, depth)
        if match.group("pointer") and place is not None:
            place = (place[0], place[1] - 1) if place[1] else None
        edits: List[Edit] = []
        while place is not None:
            owner, levels = place
            member = _MEMBER_RE.match(code, position)
            if member is not None:
                if levels != (member["access"] == "->"):
                    return None, edits, position
                position = member.end()
                call = _CALL_RE.match(code, position)
                if call is None:
                    place = self._member(owner, member["name"])
                    continue
                close = self.preprocessor._find_matching_delimiter(
                    code, call.end() - 1, "(", ")"
                )
                if close is None:
                    return None, edits, position
                place, position = self._referenced(owner, member["name"]), close + 1
                continue
            opening = _OPEN_RE.match(code, position)
            if opening is None:
                break
            end = self.preprocessor._find_matching_delimiter(
                code, opening.end() - 1, "[", "]"
            )
            if end is None:
                return None, edits, position
            if levels:
                place = (owner, levels - 1)
            elif owner in self.owners:
                call = f".{SUBSCRIPT_METHOD}("
                if match.group("pointer") and position == match.end():
                    edits.append((start, opening.end(), f"{name}->{call[1:]}"))
                else:
                    edits.append((position, opening.end(), call))
                edits.append((end, end + 1, ")"))
                place = self._returned(owner)
            else:
                return None, edits, position
            position = end + 1
        return place, edits, position


def _enclosing_struct(position: int, structs: Iterable[Any]) -> Optional[str]:
    around = [
        struct
        for struct in structs
        if struct.body_span[0] <= position < struct.body_span[1]
    ]
    return max(around, key=lambda struct: struct.body_span[0]).name if around else None
