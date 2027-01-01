"""Typedefs that declare several names, a tag beside the name, or an array type, as C-style headers write them.

A typedef is a simple-declaration ([dcl.typedef]/1): it can declare several names, each through its own declarator,
and its type can define a structure with a tag of its own::

    typedef struct RayTag { float3 origin; float t; } Ray, *RayPointer;
    typedef float Weights[4], Scalar;

The parser reads one plain declarator per typedef. :func:`normalize_typedef_declarators` rewrites the source into the
declarations the C++ rules make it equal to:

- each declarator gets a typedef of its own, the structure's body stays with its first plain name, and the other names
  are typedefs of that name;
- the tag of a structure, union or enumeration names the same type as the typedef, so a use of the tag as a type is
  spelled with the typedef name;
- a second name of an enumeration is spelled with its first one, since CrossGL aliases name no enumerations;
- a name for an array type is replaced by the declarator it stands for, ``Weights w[2]`` by ``float w[2][4]`` and
  ``thread Weights& w`` by ``thread float (&w)[4]`` ([dcl.array]), because CrossGL aliases name types without extents.
  A pointer to it, ``device Weights* w``, is ``device float (*w)[4]``, which :mod:`.array_pointers` lowers;
- a typedef that repeats one of Metal's own, ``typedef unsigned int uint;`` ([dcl.typedef]/3), is left out.

A use of an array name that has no such spelling, a pointer to a pointer to it or a template argument, is refused with
:class:`MetalArrayAliasUnsupportedError`; dropping the extents would read or write other elements.
"""

from __future__ import annotations

import re

from crosstl.translator.diagnostics import CODE_PREFIX
from crosstl.translator.refusals import MetalSourceRefusal

from .declarator_lists import _statement_end, _top_level_declarators
from .standard_array_names import expand_standard_array_names
from .text_scanners import mask_comments_and_literals

__all__ = ["MetalArrayAliasUnsupportedError", "normalize_typedef_declarators"]


class MetalArrayAliasUnsupportedError(MetalSourceRefusal):
    """A name of an array type used where the array has no declarator to carry its extents."""

    code = f"{CODE_PREFIX}metal-array-alias-unsupported"
    project_diagnostic_code = "project.translate.metal-array-alias"
    missing_capabilities = ("metal.array-type-alias",)


_IDENT = r"[A-Za-z_]\w*"
_TYPEDEF = re.compile(r"(?<![\w.])typedef\b")
_AGGREGATE = re.compile(
    rf"\s*(?:(?:const|volatile)\s+)*(?P<kind>struct|class|union|enum(?:\s+(?:class|struct))?)\b"
    rf"(?P<head>[^;{{}}()]*?)\{{"
)
_TAG = re.compile(rf"\s*(?:\[\[[^\]]*\]\]\s*)*(?P<tag>{_IDENT})\s*(?::[^{{}}]*)?$")
_EXTENTS = r"(?:\s*\[[^\[\]]*\])"
_DECLARATOR = re.compile(
    rf"\s*(?P<indirection>(?:[*&]\s*(?:(?:const|volatile)\b\s*)*)*)(?P<name>{_IDENT})(?P<extents>{_EXTENTS}*)\s*"
)
_LAST_NAME = re.compile(rf"(?P<name>{_IDENT})(?P<extents>{_EXTENTS}*)\s*$")
_USING_ARRAY = re.compile(
    rf"(?<![\w.])using\s+(?P<name>{_IDENT})\s*=\s*(?P<type>[^;{{}}()=]*?)(?P<extents>{_EXTENTS}+)\s*;"
)
_ENUM = re.compile(rf"\benum\b(?:\s+(?:class|struct))?(?:\s+(?P<name>{_IDENT}))?")
_USING_NAME = re.compile(
    rf"(?<![\w.])using\s+(?P<name>{_IDENT})\s*=\s*(?P<type>{_IDENT})\s*;"
)
_TYPEDEF_NAME = re.compile(
    rf"(?<![\w.])typedef\s+(?:enum\s+)?(?P<type>{_IDENT})\s+(?P<name>{_IDENT})\s*;"
)
# Metal's own names for integers, each with the plain name of its type.
_OWN_NAMES = {
    **dict.fromkeys(("uchar", "uint8_t"), "unsigned char"),
    **dict.fromkeys(("ushort", "uint16_t"), "unsigned short"),
    **dict.fromkeys(("uint", "uint32_t"), "unsigned int"),
    **dict.fromkeys(("ulong", "uint64_t", "size_t"), "unsigned long"),
    **{"int8_t": "signed char", "int16_t": "short", "int32_t": "int"},
    **dict.fromkeys(("int64_t", "ptrdiff_t"), "long"),
}
_REPEATED = re.compile(
    r"(?<![\w.])(?:typedef\s+(?P<type>\w[\w\s]*?)\s+(?P<name>{names})\s*;"
    r"|using\s+(?P<alias>{names})\s*=\s*(?P<aliased>\w[\w\s]*?)\s*;)".replace(
        "{names}", "|".join(_OWN_NAMES)
    )
)
_SPECIFIERS = re.compile(
    r"(?:\b(?:const|volatile|constexpr|static|thread|threadgroup|device|constant|mutable)\b\s*)*$"
)
_SCOPE = re.compile(r"\s*::")
# A pointer to an array name that declares a name, or that ends a cast's type.
_ARRAY_POINTER = re.compile(
    r"(?P<cv>(?:\s*\b(?:const|volatile)\b)*)\s*\*\s*(?:(?P<name>[A-Za-z_]\w*)(?=\s*[;,)=\[:])(?!\s*\[(?!\[))|(?=\)))"
)
_ARRAY_USE = re.compile(
    rf"(?P<cv>(?:\s+(?:const|volatile|thread|threadgroup|device|constant)\b)*)\s*(?P<reference>&\s*)?"
    rf"(?P<name>{_IDENT})\b(?P<extents>{_EXTENTS}*)"
)


def normalize_typedef_declarators(code: str) -> str:
    """Return ``code`` with one plain declarator per typedef and without names for array types."""
    code = _without_repeated_names(code)
    code = expand_standard_array_names(code)
    if (
        _TYPEDEF.search(code) is None
        and _USING_ARRAY.search(code) is None
        and (_ENUM.search(code) is None or _USING_NAME.search(code) is None)
    ):
        return code
    return _expand_array_names(_rename_enumeration_aliases(_split_typedefs(code)))


def _without_repeated_names(code: str) -> str:
    if _REPEATED.search(code) is None:
        return code
    pieces: list[str] = []
    cursor = 0
    for match in _REPEATED.finditer(mask_comments_and_literals(code)):
        name = match["name"] or match["alias"]
        if _plain_integer(match["type"] or match["aliased"]) == _OWN_NAMES[name]:
            pieces += [code[cursor : match.start()], "\n" * match.group().count("\n")]
            cursor = match.end()
    return "".join([*pieces, code[cursor:]])


def _plain_integer(spelling: str) -> str:
    """The plain name of the integer type ``spelling``: ``unsigned int`` for ``unsigned`` and ``uint32_t``."""
    words = spelling.split()
    if len(words) == 1 and words[0] in _OWN_NAMES:
        return _OWN_NAMES[words[0]]
    sizes = [word for word in words if word in ("char", "short", "long")]
    sign = [word for word in words if word == "unsigned"]
    if set(words) - {"char", "short", "long", "int", "signed", "unsigned"}:
        return spelling
    if sizes == ["char"] and "signed" in words:
        sign = ["signed"]
    return " ".join([*sign, *(sizes or ["int"])])


def _split_typedefs(code: str) -> str:
    masked = mask_comments_and_literals(code)
    renamed: list[tuple[str, str]] = []
    pieces: list[str] = []
    cursor = 0
    for match in _TYPEDEF.finditer(masked):
        if match.start() < cursor:
            continue
        end = _statement_end(masked, match.end())
        if end is None:
            continue
        split = _split_typedef(code, masked, match.end(), end)
        if split is None:
            continue
        text, tag, name = split
        if tag is not None and _names_only_a_type(masked, tag):
            renamed.append((tag, name))
        if text is not None:
            pieces += [code[cursor : match.start()], text]
            cursor = end + 1
    code = "".join([*pieces, code[cursor:]])
    for tag, name in renamed:
        code = _rename(code, tag, name)
    return code


def _split_typedef(code: str, masked: str, start: int, end: int):
    """``(replacement or None, tag, name)`` of the typedef whose text after the keyword is ``code[start:end]``."""
    aggregate = _AGGREGATE.match(masked, start, end)
    if aggregate is None:
        return _split_plain_typedef(code, masked, start, end)
    body_end = _statement_brace_end(masked, aggregate.end() - 1, end)
    if body_end is None:
        return None
    declarators = [
        _DECLARATOR.fullmatch(piece)
        for piece in _top_level_declarators(masked[body_end + 1 : end])
    ]
    if None in declarators:
        return None
    first = next(
        (d for d in declarators if not d["indirection"] and not d["extents"]), None
    )
    if first is None:
        return None
    name = first["name"]
    tag_match = _TAG.match(aggregate["head"])
    tag = tag_match["tag"] if tag_match is not None else None
    if tag == name:
        tag = None
    if len(declarators) == 1:
        return None, tag, name
    others = "".join(
        f" typedef {name} {d['indirection']}{d['name']}{d['extents']};"
        for d in declarators
        if d is not first
    )
    return f"typedef{code[start : body_end + 1]} {name};{others}", tag, name


def _split_plain_typedef(code: str, masked: str, start: int, end: int):
    pieces = _top_level_declarators(masked[start:end])
    if len(pieces) < 2 or not all(_DECLARATOR.fullmatch(piece) for piece in pieces[1:]):
        return None
    first = _LAST_NAME.search(pieces[0])
    if first is None:
        return None
    specifiers = pieces[0][: first.start()].rstrip("*& \t\r\n")
    # A comma between template arguments, `typedef vec<float, 2> V;`, separates no declarators.
    if not specifiers.strip() or specifiers.count("<") != specifiers.count(">"):
        return None
    head = pieces[0][len(specifiers) :]
    if _DECLARATOR.fullmatch(head) is None:
        return None
    text = " ".join(
        f"typedef{specifiers} {declarator.strip()};"
        for declarator in (head, *pieces[1:])
    )
    return text, None, None


def _statement_brace_end(masked: str, opening: int, end: int) -> int | None:
    depth = 0
    for index in range(opening, end):
        if masked[index] == "{":
            depth += 1
        elif masked[index] == "}":
            depth -= 1
            if depth == 0:
                return index
    return None


def _rename_enumeration_aliases(code: str) -> str:
    """Spell each second name of an enumeration, ``using H = G;``, with its first name ``G``."""
    masked = mask_comments_and_literals(code)
    if "enum" not in masked:
        return code
    enumerations = {match["name"] for match in _ENUM.finditer(masked) if match["name"]}
    for match in _TYPEDEF.finditer(masked):
        aggregate = _AGGREGATE.match(masked, match.end())
        if aggregate is None or not aggregate["kind"].startswith("enum"):
            continue
        end = _statement_end(masked, match.end())
        declared = _LAST_NAME.search(masked[match.end() : end]) if end else None
        if declared is not None and not declared["extents"]:
            enumerations.add(declared["name"])
    aliases = sorted(
        [*_USING_NAME.finditer(masked), *_TYPEDEF_NAME.finditer(masked)],
        key=lambda match: match.start(),
    )
    competing = set()
    if aliases and "namespace" in masked:
        # An enum and an alias in another namespace can share a name.
        # Substituting that name at a later use loses the declaring scope.
        names = re.finditer(
            rf"\busing\s+({_IDENT})\s*=|\btypedef\b[^;{{}}]*\b({_IDENT})\s*;",
            masked,
        )
        competing = {m[1] or m[2] for m in names} & enumerations
    targets = {}
    for alias in aliases:
        target = alias["type"]
        if target in targets:
            target = targets[target]
        if target not in enumerations or alias["name"] in targets:
            continue
        if target in competing and re.compile(r"\busing\s+namespace\b").search(
            masked, alias.end(), _scope_end(masked, alias.end())
        ):
            continue
        declaration = re.escape(alias.group())
        without = re.sub(declaration, "", masked, count=1)
        if alias["name"] != target and _names_only_a_type(without, alias["name"]):
            targets[alias["name"]] = target
            code = _rename(code.replace(alias.group(), "", 1), alias["name"], target)
    return code


def _text_before(masked: str, position: int) -> str:
    """The text before ``position`` without trailing space, as far as a declaration's specifiers can reach."""
    return masked[max(position - 200, 0) : position].rstrip()


def _character_after(masked: str, position: int) -> str:
    match = re.compile(r"\s*(\S)").match(masked, position)
    return match.group(1) if match is not None else ""


def _names_only_a_type(masked: str, tag: str) -> bool:
    """Whether every other use of ``tag`` names a type: C++ lets an object of the same name hide a tag."""
    uses = 0
    for match in re.finditer(rf"\b{tag}\b", masked):
        before = _text_before(masked, match.start())
        after = _character_after(masked, match.end())
        if re.search(r"(?:\b(?:struct|union|class|enum))$", before):
            uses += after != "{"
            continue
        if before[-1:] in (".", ">") or not (
            re.match(r"[A-Za-z_*&>)({]", after) or _SCOPE.match(masked, match.end())
        ):
            return False
        if re.search(r"[\w\])]$", before) and not re.search(
            r"\b(?:const|volatile|thread|device|constant|threadgroup|static|inline)$",
            before,
        ):
            return False
        uses += 1
    return uses > 0


def _rename(code: str, tag: str, name: str) -> str:
    masked = mask_comments_and_literals(code)
    definition = re.compile(r"\s*(?:\{|:(?!:))")
    pieces: list[str] = []
    cursor = 0
    for match in re.finditer(
        rf"(?:\b(?:struct|union|class|enum)\s+)?\b{tag}\b", masked
    ):
        if definition.match(masked, match.end()):
            continue  # The definition keeps its tag.
        pieces += [code[cursor : match.start()], name]
        cursor = match.end()
    return "".join([*pieces, code[cursor:]])


def _expand_array_names(code: str) -> str:
    position = 0
    while True:
        masked = mask_comments_and_literals(code)
        found = _first_array_name(masked, position)
        if found is None:
            return code
        start, end, name, element, extents = found
        scope_end = _scope_end(masked, end)
        if re.search(rf"\b{name}\b", masked[end:scope_end]) is None:
            # An unused name loses no extents, but the parser reads none in an alias declaration.
            if masked.startswith("using", start):
                code = f"{code[:start]}{code[end:]}"
                end = start
            position = end
            continue
        body = _expand_uses(
            code[end:scope_end], masked[end:scope_end], name, element, extents
        )
        code = f"{code[:start]}{body}{code[scope_end:]}"


def _first_array_name(masked: str, position: int):
    """The span, name, element type and extents of the first typedef or alias of an array type from ``position`` on."""
    candidates = []
    for match in _TYPEDEF.finditer(masked, position):
        end = _statement_end(masked, match.end())
        if end is None:
            continue
        text = masked[match.end() : end]
        declarator = _LAST_NAME.search(text)
        if (
            "{" in text
            or "(" in text
            or declarator is None
            or not declarator["extents"]
        ):
            continue
        element = text[: declarator.start()].strip()
        if element:
            candidates.append(
                (
                    match.start(),
                    end + 1,
                    declarator["name"],
                    element,
                    declarator["extents"].strip(),
                )
            )
            break
    using = _USING_ARRAY.search(masked, position)
    if using is not None and using["type"].strip():
        candidates.append(
            (
                using.start(),
                using.end(),
                using["name"],
                using["type"].strip(),
                using["extents"].strip(),
            )
        )
    return min(candidates, default=None)


def _scope_end(masked: str, start: int) -> int:
    depth = 0
    for match in re.compile(r"[{}]").finditer(masked, start):
        depth += 1 if match.group() == "{" else -1
        if depth < 0:
            return match.start()
    return len(masked)


def _expand_uses(code: str, masked: str, name: str, element: str, extents: str) -> str:
    pieces: list[str] = []
    cursor = 0
    sizes = "".join(f" * ({size})" for size in re.findall(r"\[([^\]]*)\]", extents))
    for match in re.finditer(
        rf"\bsizeof\s*\(\s*{name}\s*\)|(?<![\w.])(?<!->)\b{name}\b", masked
    ):
        if match.start() < cursor:
            continue
        if match.group() != name:
            pieces += [code[cursor : match.start()], f"(sizeof({element}){sizes})"]
            cursor = match.end()
            continue
        replacement, end = _expand_use(masked, match, name, element, extents)
        pieces += [code[cursor : match.start()], replacement]
        cursor = end
    return "".join([*pieces, code[cursor:]])


def _expand_use(masked: str, match, name: str, element: str, extents: str):
    before = _text_before(masked, match.start())
    pointer = _ARRAY_POINTER.match(masked, match.end())
    if pointer is not None and not before.endswith(("::", "<")):
        text = f"{element}{pointer['cv']} (*{pointer['name'] or ''}){extents}"
        return text, pointer.end()
    use = _ARRAY_USE.match(masked, match.end())
    following = _character_after(masked, use.end()) if use is not None else ""
    if use is None or following not in tuple(";,)={[:") or before.endswith(("::", "<")):
        raise MetalArrayAliasUnsupportedError(
            f"Metal input names the array type '{name}' ('{element}{extents}') where no declarator can carry its "
            "extents, such as a pointer to it, a cast or a template argument; declare the array itself there"
        )

    def declarator(target: str, own: str, reference) -> str:
        return f"(&{target}){extents}" if reference else f"{target}{own}{extents}"

    text = f"{element}{use['cv']} {declarator(use['name'], use['extents'], use['reference'])}"
    end = use.end()
    statement = _SPECIFIERS.sub("", before)
    if not use["reference"] and statement.rstrip()[-1:] in ("", ";", "{", "}"):
        # Later names of the same declaration are arrays of this type too.
        stop = _statement_end(masked, end)
        if stop is not None:
            rest = _top_level_declarators(masked[end:stop])
            text += rest[0]
            for piece in rest[1:]:
                other = _DECLARATOR.match(piece)
                if other is None or other["indirection"] and other["extents"]:
                    raise MetalArrayAliasUnsupportedError(
                        f"Metal input declares pointers to the array type '{name}' ('{element}{extents}') in a form "
                        "CrossGL has no equivalent for"
                    )
                named = (
                    f"({other['indirection'].strip()}{other['name']}){extents}"
                    if other["indirection"]
                    else declarator(other["name"], other["extents"], None)
                )
                text += f", {named}{piece[other.end():]}"
            end = stop
    return text, end
