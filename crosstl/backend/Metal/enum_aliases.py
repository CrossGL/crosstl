"""Other names of an enumeration: ``using Fail = Modes::AlphaFail;`` and ``typedef AlphaFail Fail;``.

An alias names the same type ([dcl.typedef]/1), so ``Fail::KEEP`` is ``Modes::AlphaFail::KEEP``. An alias of CrossGL
names no enumeration: :func:`name_aliased_enumerations` writes the enumeration's own name instead of the alias, in the
namespace or the function that declares it. The alias of a structure is a part of its interface (``typename
Traits::mode``) and stays.
"""

from __future__ import annotations

import re

from .enum_declarations import namespace_enums
from .name_patterns import any_name
from .struct_homonyms import _qualifier, _Scopes
from .text_scanners import mask_comments_and_literals

__all__ = ["name_aliased_enumerations"]

_IDENT = r"[A-Za-z_]\w*"
_ARGUMENTS = re.compile(r"\s*\(")
_STRUCTURE_HEAD = re.compile(r"\b(?:struct|class|union)\b[^;{}()]*\Z")
# What can stand in front of the name of a type.
_BEFORE_TYPE = (
    "case class const constant constexpr device else enum friend inline ray_data return static struct thread threadgroup "
    "threadgroup_imageblock volatile"
).split()


def name_aliased_enumerations(code: str) -> str:
    """``code`` with the enumerations that other names stand for named by their own."""
    if "enum" not in code or not re.search(r"\b(?:using|typedef)\b", code):
        return code
    while True:
        masked = mask_comments_and_literals(code)
        scopes = _Scopes(masked)
        enums = {}
        for enum in namespace_enums(masked, scopes):
            if enum.name:
                enums.setdefault(enum.name, set()).add(enum.namespace)
        if not enums:
            return code
        target = rf"(?P<target>(?:(?:::\s*)?(?:{_IDENT}\s*::\s*)*){any_name(enums)})"
        alias = re.compile(
            rf"\b(?:using\s+(?P<name>{_IDENT})\s*=\s*(?:enum\s+)?{target}"
            rf"|typedef\s+(?:enum\s+)?{target.replace('target', 'aliased')}\s+(?P<other>{_IDENT}))\s*;"
        )
        for match in alias.finditer(masked):
            renamed = _without_alias(code, masked, scopes, enums, match)
            if renamed is not None:
                code = renamed
                break
        else:
            return code


def _without_alias(code, masked, scopes, enums, match):
    """``code`` without the alias that ``match`` declares, or ``None`` when it has to stay."""
    name = match["name"] or match["other"]
    target = match["target"] or match["aliased"]
    path, separator, own = re.sub(r"\s+", "", target).rpartition("::")
    origin = scopes.namespace_at(match.start())
    if not separator:
        owner = _visible(enums[own], origin)
    else:
        owner = scopes.resolve(path, origin) if path else ""
    frame = scopes.innermost(match.start())
    if (
        name == own
        or owner not in enums[own]
        or frame is not None
        and frame.namespace is None
        and _STRUCTURE_HEAD.search(masked, 0, frame.start)
    ):
        return None
    local = frame is not None and frame.namespace is None
    region = masked[frame.start : frame.end] if local else masked
    if len(_declarations(region, name)) > 1:
        return None  # First comes the alias of a block in this one.
    if separator or (owner and owner == origin and not local):
        target = f"{owner}::{own}"
    else:
        target = _alias_target(masked, scopes, own, owner, origin, match.start())
        if target is None:
            return None
    first = target.partition("::")[0] if "::" in target else ""
    hidden = None
    edits = [(match.start(), match.end(), "")]
    end = frame.end if local else len(masked)
    for use in re.compile(rf"(?<![\w.]){name}\b").finditer(masked, match.end(), end):
        if masked[: use.start()].endswith("->"):
            continue
        qualifier, qualified = _qualifier(masked, use.start())
        place = scopes.namespace_at(use.start())
        # The namespace named at the alias may be hidden at its use.
        spelling = (
            f"::{target}" if first and scopes.resolve(first, place) != first else target
        )
        # An alias still constructs its enum after a function hides the
        # original name. Substituting the bare name would call that function.
        if _ARGUMENTS.match(masked, use.end()):
            if hidden is None:
                hidden = any(
                    decl["type"] is not None and decl[0].endswith("(")
                    for decl in _declarations(masked, own)
                )
            if hidden:
                spelling = f"static_cast<{spelling}>"
        if not qualified:
            if local or not origin or f"{place}::".startswith(f"{origin}::"):
                edits.append((use.start(), use.end(), spelling))
        elif not local and qualifier is not None:
            if (
                scopes.resolve(qualifier, place) if qualifier != "::" else ""
            ) == origin:
                start = _path_start(masked, use.start())
                edits.append((start, use.end(), spelling))
    for start, stop, text in reversed(edits):
        code = code[:start] + text + code[stop:]
    return code


def _visible(namespaces, origin):
    """The namespace among ``namespaces`` whose enumeration a plain name in ``origin`` finds."""
    parts = origin.split("::") if origin else []
    for depth in range(len(parts), -1, -1):
        if "::".join(parts[:depth]) in namespaces:
            return "::".join(parts[:depth])
    return None


def _path_start(masked, end):
    path = re.search(
        rf"(?:::\s*)?(?:{_IDENT}\s*::\s*)+\Z|::\s*\Z", masked[max(0, end - 500) : end]
    )
    return end - len(path.group())


def _alias_target(masked, scopes, name, owner, origin, position):
    """Use the type visible at the alias even if another type hides it at a later use."""
    declarations = _declarations(masked, name)
    if len(declarations) <= 1:
        return f"{owner}::{name}" if owner else name
    for declaration in declarations:
        if declaration.start() >= position:
            break
        if declaration["type"] is not None:
            continue  # A value, such as a parameter of another function.
        frame = scopes.innermost(declaration.start())
        if frame is None:
            continue
        if frame.namespace is None:
            if frame.end > position:
                return None  # A block-local type must stay in its block.
        elif len(frame.namespace) > len(owner) and f"{origin}::".startswith(
            f"{frame.namespace}::"
        ):
            owner = frame.namespace
    return f"{owner}::{name}"


def _declarations(masked, name):
    """Declarations that can hide the alias or the enumeration it names."""
    # Match the declaration first. Otherwise the typed-name branch
    # consumes `class Word :` and then discards class as a qualifier.
    declared = re.compile(
        rf"\b(?:struct|class|union|enum|typename|using|namespace)\s+{name}\b"
        rf"|\btypedef\b[^;{{}}]*\b{name}\s*(?=;|\[)"
        rf"|\b(?P<type>{_IDENT})[\s*&]+{name}\s*(?:[=;,)\[({{]|:(?!:))"
    )
    return [
        match
        for match in declared.finditer(masked)
        if match["type"] is None or match["type"] not in _BEFORE_TYPE
    ]
