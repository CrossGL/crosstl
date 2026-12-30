"""Enumerations declared inside a structure.

::

    struct Light {                                   enum Light_Mode { Light_Off, Light_On = 3 };
      enum Mode { Off, On = 3 };                     enum class Light_Kind : uchar { Point, Spot };
      enum class Kind : uchar { Point, Spot };       struct Light {
      Mode mode;                                       Light_Mode mode;
      Kind kind;                                       Light_Kind kind;
    };                                               };
    light.mode == Light::On                          light.mode == Light_On

A class may declare types ([class.mem]/1), and its scope holds the enumerators of an unscoped enumeration
([dcl.enum]/11). CrossGL declares enumerations at program scope, and the parser read ``enum Mode {`` as a member with
no declarator. :func:`lift_member_enums` writes such a unit in the second form: a type has no state of its own, so
where it is declared changes nothing that the program computes.

An unnamed one without a member of its type, ``enum { Lanes = 4 };``, becomes constants of the structure.

An enumeration stays where it is, and is refused as before, when its values depend on other names of the structure or
its template parameters, when a member of any structure has one of its names, and when several structures have the
name of its owner. A name reached through an alias or a template parameter, ``T::Mode`` or ``T::On``, finds a
type alias or a constant that is left in the structure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import NamedTuple

from .enum_declarations import ENUM, enumerators
from .member_enums import _INT_MAX, _literal_value
from .name_patterns import any_name
from .text_scanners import blank_comments, mask_comments_and_literals

__all__ = ["lift_member_types"]

_IDENT = r"[A-Za-z_]\w*"
_STRUCT_HEAD = re.compile(
    rf"\b(?:struct|class|union)\s+(?:alignas\s*\([^)]*\)\s*)?(?:\[\[[^\]]*\]\]\s*)?(?P<name>{_IDENT})"
    r"\s*(?P<arguments><[^;{}]*>)?\s*(?:final\s*)?(?::(?!:)(?P<bases>[^;{}]*))?\Z"
)
_LIBRARY_TYPE = re.compile(
    r"(?:packed_)?(?:bool|bfloat|double|float|half|u?(?:char|int|long|short))(?:[2-4](?:x[2-4])?)?"
)
_ALIAS = re.compile(rf"\busing\s+(?P<alias>{_IDENT})\s*=[^;{{}}()]*;")
_STATEMENT_END = re.compile(
    r"[;{}]|\b(?:public|private|protected)\s*:(?!:)|^[ \t]*#[^\n]*\n", re.MULTILINE
)


@dataclass
class _Block:
    start: int  # of the statement that the block belongs to
    open: int
    end: int
    structure: re.Match | None  # the head of the structure whose body it is
    parent: _Block | None

    def outermost(self):
        """The structure at namespace scope that holds this one."""
        block = self
        while block.parent is not None and block.parent.structure is not None:
            block = block.parent
        return block


class _Lifted(NamedTuple):
    owner: _Block
    span: tuple[int, int]
    declaration: (
        str | None
    )  # what stands in front of the structure, None for the text of the span
    members: str  # what stays in the structure
    name: str | None  # its name in the structure
    names: dict[str, str]  # the new spelling of each name of the structure's scope


def lift_member_types(code: str) -> str:
    """``code`` with the types that its structures declare in front of them."""
    while True:
        masked = mask_comments_and_literals(code)
        blocks = _blocks(masked)
        found = (
            _lifted_enum(code, masked, block, blocks)
            or _lifted_structure(code, masked, block, blocks)
            for block in blocks
            if block.parent is not None and block.parent.structure is not None
        )
        lifted = next((type_ for type_ in found if type_ is not None), None)
        if lifted is None:
            return code
        code = _moved(code, masked, blocks, lifted)


def _moved(code, masked, blocks, lifted):
    start, (low, high) = lifted.owner.outermost().start, lifted.span
    references = list(_references(masked, blocks, lifted))
    declaration = lifted.declaration
    # Every line behind the declaration keeps its number.
    lines = "\n" * code.count("\n", low, high)
    if declaration is None:
        close = masked.rfind("}", low, high) + 1
        text = blank_comments(_edited(code, low, close, references))
        declaration = text.replace("\n", " ") + ";"
    edits = [edit for edit in references if not low <= edit[0] < high]
    edits.append((low, high, lifted.members + lines))
    if declaration:
        edits.append((start, start, declaration + " "))
    return _edited(code, 0, len(code), edits)


def _edited(code, start, end, edits):
    """``code[start:end]`` after the ``edits`` in it."""
    parts = []
    for low, high, text in sorted(edits):
        if start <= low and high <= end:
            parts += [code[start:low], text]
            start = high
    return "".join([*parts, code[start:end]])


def _blocks(masked):
    """Every brace block of ``masked`` in source order."""
    blocks, waiting, start = [], [], 0
    for token in _STATEMENT_END.finditer(masked):
        if token.group() == "{":
            head = masked[start : token.start()].lstrip()
            blocks.append(
                _Block(
                    token.start() - len(head),
                    token.start(),
                    len(masked),
                    _STRUCT_HEAD.search(head),
                    waiting[-1] if waiting else None,
                )
            )
            waiting.append(blocks[-1])
        elif token.group() == "}" and waiting:
            waiting.pop().end = token.end()
        start = token.end()
    return blocks


def _place(code, masked, body, blocks):
    """The structure around ``body``, where the statement of ``body`` ends and what it declares, or ``None`` where a
    type of that structure cannot be told by its name."""
    owner, close = body.parent, masked.find(";", body.end)
    name = owner.structure["name"]
    named = [b for b in blocks if b.structure and b.structure["name"] == name]
    declarators = code[body.end : close].strip()
    if len(named) != 1 or close < 0 or "{" in declarators:
        return None
    return owner, name, close + 1, declarators


def _has_functions(masked, structure, blocks):
    """Whether ``structure``, or one inside it, has the body of a function."""
    return any(
        structure.open < block.start < structure.end
        and block.structure is None
        and "(" in masked[block.start : block.open]
        for block in blocks
    )


def _lifted_structure(code, masked, body, blocks):
    """The structure of ``body`` as it is written outside the one that declares it, or ``None`` where it stays.

    The parser reads one in a structure at global scope where neither has functions. The functions of a structure move
    out of it, where the name alone would not find the type.
    """
    head = body.structure
    if head is None or head.start():
        # A template, or no structure.
        return None
    inner, outer = masked[body.open : body.end], body.parent.outermost()
    if outer.parent is None and not _has_functions(masked, outer, blocks):
        return None
    place = _place(code, masked, body, blocks)
    if place is None:
        return None
    owner, structure, end, declarators = place
    around = masked[outer.start : body.start] + ";" + masked[end : outer.end]
    used = set(re.findall(rf"(?<![\w.]){_IDENT}", (head["bases"] or "") + inner))
    # `a * float(b)` looks like the declaration of a pointer, and nothing declares these.
    used = {name for name in used if not _LIBRARY_TYPE.fullmatch(name)}
    if _declares(around, {name for name in used if not _declares(inner, {name})}):
        return None
    old = head["name"]
    name = _fresh(f"{structure}_{old}", set(re.findall(_IDENT, masked)))
    kept = [f"{name} {declarators};"] if declarators else []
    if _is_reached_otherwise(masked, _spellings(masked, {structure}), old):
        kept.append(f"using {old} = {name};")
    return _Lifted(owner, (body.start, end), None, " ".join(kept), old, {old: name})


def _lifted_enum(code, masked, body, blocks):
    """The enumeration of ``body`` as it is written outside its structure, or ``None`` where it stays."""
    match = ENUM.fullmatch(masked, body.start, body.open + 1)
    members = enumerators(masked, body.open, code) if match else None
    place = _place(code, masked, body, blocks)
    if members is None or place is None:
        return None
    owner, structure, end, declarators = place
    span = (match.start(), end)
    if not match["name"] and not declarators:
        constants = _constants(match["type"], members)
        return constants and _Lifted(owner, span, "", constants, None, {})
    taken = set(re.findall(_IDENT, masked))
    name = _fresh(f"{structure}_{match['name'] or 'Enum'}", taken)
    names = {} if match["name"] is None else {match["name"]: name}
    constants = {member: member for member, _value in members}
    if not match["scoped"]:
        for member in constants:
            constants[member] = _fresh(f"{structure}_{member}", taken)
        names.update(constants)
    if names and re.search(rf"(?:\.|->)\s*(?:{any_name(names)})(?!\w)", masked):
        return None
    outer = owner.outermost()
    around = masked[outer.start : span[0]] + ";" + masked[span[1] : outer.end]
    used = " ".join([match["type"] or "", *(value or "" for _member, value in members)])
    used = set(re.findall(rf"(?<![\w.]){_IDENT}", used)) - {*names, *constants}
    if _declares(around, used):
        return None
    values = ", ".join(
        constants[member]
        + (f" = {_renamed(value, {**names, **constants})}" if value else "")
        for member, value in members
    )
    kind = " ".join(["enum", *(["class"] if match["scoped"] else []), name])
    kept = [f"{name} {declarators};"] if declarators else []
    owners = _spellings(masked, {structure})
    if match["name"] and _is_reached_otherwise(masked, owners, match["name"]):
        kept.append(f"using {match['name']} = {name};")
    if not match["scoped"]:
        kept += [
            f"static constant constexpr {name} {member} = {name}::{names[member]};"
            for member in constants
            if _is_reached_otherwise(masked, {*owners, match["name"]}, member)
        ]
    return _Lifted(
        owner,
        span,
        f"{kind} {match['type'] or ''}{{ {values} }};",
        " ".join(kept),
        match["name"],
        names,
    )


def _constants(underlying, members):
    """The enumerators of an unnamed enumeration as constants of the structure, which its functions can name."""
    if not underlying and any(
        value and (_literal_value(value) or 0) > _INT_MAX for _member, value in members
    ):
        # The parser says why it refuses them.
        return None
    kind = underlying.lstrip(":").strip() if underlying else "int"
    texts, previous = [], None
    for member, value in members:
        value = value or (f"{previous} + 1" if previous else "0")
        texts.append(f"static constant constexpr {kind} {member} = {value};")
        previous = member
    return " ".join(texts)


def _fresh(name, taken):
    while name in taken:
        name += "_"
    taken.add(name)
    return name


def _declares(text, names):
    """Whether ``text``, a structure with its template parameters, may declare one of ``names``."""
    return names and re.search(
        rf"(?:\b(?!(?:return|else|case)\b){_IDENT}\s|>)[\s*&]*(?<!\w)(?:{any_name(names)})\s*[=;,>\[{{(]",
        text,
    )


def _renamed(text, names):
    return re.sub(
        rf"(?<![\w.])(?:{any_name(names)})(?!\w)", lambda m: names[m.group()], text
    )


def _is_reached_otherwise(masked, owners, name):
    """Whether something other than ``owners`` qualifies ``name``."""
    for match in re.finditer(rf"::\s*{re.escape(name)}\b", masked):
        if _qualifier(masked, match.start())[0] not in owners:
            return True
    return False


def _spellings(masked, structures):
    """``structures`` with the aliases of their types, as ``using Lamp = Light;`` declares one."""
    found = set(structures)
    for match in _ALIAS.finditer(masked):
        owner, _start = _qualifier(masked, match.end() - 1)
        if owner in found:
            found.add(match["alias"])
    return found


def _qualifier(masked, end):
    """The name that ends at ``end``, without template arguments, and where it starts."""
    position = len(masked[:end].rstrip())
    if masked[position - 1 : position] == ">":
        depth = 0
        while position:
            position -= 1
            depth += {">": 1, "<": -1}.get(masked[position], 0)
            if not depth or masked[position] in ";{}":
                break
        position = len(masked[:position].rstrip())
    name = re.search(rf"(?<!\w){_IDENT}\Z", masked[max(0, position - 200) : position])
    return (name.group(), position - len(name.group())) if name else (None, end)


def _references(masked, blocks, lifted):
    """``(start, end, new text)`` for each use of a name of ``lifted``."""
    if not lifted.names:
        return
    scopes = _scopes(lifted.owner, blocks)
    owners = _spellings(masked, {scope.structure["name"] for scope in scopes})
    for match in re.finditer(rf"(?<!\w)(?:{any_name(lifted.names)})(?!\w)", masked):
        start, end, new = match.start(), match.end(), lifted.names[match.group()]
        before = masked[:start].rstrip()
        if not before.endswith("::"):
            if any(scope.open < start < scope.end for scope in scopes):
                yield start, end, new
            continue
        owner, begin = _qualifier(masked, len(before) - 2)
        if owner == lifted.name and match.group() != lifted.name:
            # `Mode::On`: an unscoped enumeration qualifies its enumerators too.
            yield start, end, new
        elif owner in owners:
            yield _path_start(masked, begin, lifted.owner.parent), end, new


def _path_start(masked, start, outer):
    """Where the structures that qualify the one at ``start`` begin, with the ``typename`` in front of them."""
    while outer is not None and outer.structure is not None:
        before = masked[:start].rstrip()
        if not before.endswith("::"):
            break
        name, begin = _qualifier(masked, len(before) - 2)
        if name != outer.structure["name"]:
            break
        start, outer = begin, outer.parent
    typename = re.search(r"\btypename\s+\Z", masked[max(0, start - 40) : start])
    return start - len(typename.group()) if typename else start


def _scopes(owner, blocks):
    """The bodies of ``owner`` and of the structures derived from it."""
    scopes = [owner]
    for block in blocks:
        bases = block.structure and block.structure["bases"]
        if bases and any(
            re.search(rf"\b{scope.structure['name']}\b", bases) for scope in scopes
        ):
            scopes.append(block)
    return scopes
