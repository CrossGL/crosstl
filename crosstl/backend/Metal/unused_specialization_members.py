"""Drop the lowered members of class template specializations that nothing calls.

Implicitly instantiating a class template specialization instantiates the declarations of its member functions but
not their definitions; a member definition is instantiated only when it is used ([temp.inst]/3-4). A member body may
therefore be ill-formed for some template arguments, for example ``simd_prefix_inclusive_sum(x)`` with ``U = cplx``,
as long as the program never calls that member of that specialization.

Member lowering emits every non-template member of a materialized specialization such as ``Sum<cplx>`` as a free
helper ``Sum_cplx__scan_impl``. An unreferenced helper is code the source program never instantiates, and keeping it
asks every target to translate a body the source compiler never checked.
:func:`prune_unreferenced_specialization_members` removes those helpers once lowering has finished. A helper stays
whenever any text outside the removed helpers names it, including a prototype or a qualified ``Sum_cplx::member``
spelling. Operator members stay as well, because code generation binds them to expressions without naming them. A
source without an entry point is a library: nothing in it instantiates anything, and its helpers are left as lowered.
An instantiation of a function template that only such helpers call goes with them: ``And<bool>::atomic_update`` calls
``mlx_atomic_store_explicit<bool>``, which a kernel that reads ``And<bool>::init`` alone does not need.
"""

import re
from typing import Any, Dict, List, Set, Tuple

from .value_receiver_calls import ValueMemberNames, functions_called_on_values

_LOWERED_HEADER_RE = re.compile(
    r"(?m)^[ \t]*static[ \t]+inline\b[^;{}()]*?\b(?P<name>[A-Za-z_]\w*)\s*\("
)
_EXPLICIT_SPECIALIZATION_RE = re.compile(r"template\s*<\s*>")
_IDENTIFIER_RE = re.compile(r"[A-Za-z_]\w*")
_QUALIFIED_MEMBER_RE = re.compile(r"\b(?P<owner>[A-Za-z_]\w*)\s*::\s*(?P<member>\w+)")
_ENTRY_RE = re.compile(
    r"\b(?:kernel|vertex|fragment)\s+[A-Za-z_]"
    r"|\[\[(?:[^\[\]]*,)?\s*(?:kernel|vertex|fragment|mesh|object)\s*(?:,|\]\])"
)


def _specialization_member(name: str, specializations: List[str]) -> Tuple[str, str]:
    """The (specialization, member) a lowered helper name belongs to, or empty strings."""
    for specialization in specializations:
        prefix = f"{specialization}__"
        if name.startswith(prefix) and len(name) > len(prefix):
            member = name[len(prefix) :].split("__", 1)[0]
            if member and not member.startswith("operator"):
                return specialization, member
    return "", ""


def _lowered_definitions(
    preprocessor: Any, masked: str, specializations: List[str]
) -> Dict[str, List[Tuple[int, int, str, str]]]:
    """Helper name -> [(start, end, specialization, member)] for each lowered member definition."""
    definitions: Dict[str, List[Tuple[int, int, str, str]]] = {}
    for match in _LOWERED_HEADER_RE.finditer(masked):
        name = match.group("name")
        specialization, member = _specialization_member(name, specializations)
        if not specialization:
            continue
        close = preprocessor._find_matching_delimiter(masked, match.end() - 1, "(", ")")
        if close is None:
            continue
        brace = re.match(r"[^;{}]*", masked[close + 1 :])
        brace_at = close + 1 + brace.end()
        if brace_at >= len(masked) or masked[brace_at] != "{":
            # A prototype or an unrecognized declarator is not a definition this pass owns.
            continue
        end = preprocessor._find_matching_brace(masked, brace_at)
        if end is None:
            continue
        start = match.start()
        while start > 0 and masked[start - 1] in " \t":
            start -= 1
        definitions.setdefault(name, []).append((start, end, specialization, member))
    return definitions


def _add_instantiated_functions(
    preprocessor: Any,
    code: str,
    masked: str,
    definitions: Dict[str, List[Tuple[int, int, str, str]]],
) -> None:
    """Add the instantiations of function templates, which a member that goes may be the only one to call."""
    names = preprocessor._materialized_function_names
    if not names:
        return
    for function in preprocessor._find_non_template_function_definitions(
        code, preprocessor._find_template_declaration_spans(code)
    ):
        start, end = function.span
        if (
            function.name in names
            and function.name not in definitions
            and not function.name.startswith("operator")
            and _ENTRY_RE.search(masked[start : function.body_span[0]]) is None
        ):
            definitions[function.name] = [(start, end, "", "")]


def _implicit_member_call(masked: str, start: int, end: int) -> bool:
    """Whether the identifier at ``masked[start:end]`` is an unqualified call, so names a member of the implicit
    object rather than a member of another object (``a.f()``, ``p->f()``) or a qualified name (``N::f()``).
    """

    before = start - 1
    while before >= 0 and masked[before].isspace():
        before -= 1
    if before >= 0 and (
        masked[before] == "."
        or (before >= 1 and masked[before - 1 : before + 1] in {"->", "::"})
    ):
        return False
    after = end
    while after < len(masked) and masked[after].isspace():
        after += 1
    return after < len(masked) and masked[after] == "("


def _referencing_definitions(
    masked: str,
    definitions: Dict[str, List[Tuple[int, int, str, str]]],
    spans: List[Tuple[int, int, str]],
) -> Tuple[Dict[str, Set[str]], Set[str]]:
    """For each helper, the helpers its body names, and the helpers named anywhere else.

    A helper's own name in its header is its declaration, not a use of it.
    """
    callees: Dict[str, Set[str]] = {name: set() for name in definitions}
    external: Set[str] = set()
    by_member: Dict[Tuple[str, str], List[str]] = {}
    for name, entries in definitions.items():
        for _start, _end, specialization, member in entries:
            if member:
                by_member.setdefault((specialization, member), []).append(name)
    owner_specializations = {
        name: {specialization for _s, _e, specialization, _m in entries}
        for name, entries in definitions.items()
    }
    member_names = {member for _specialization, member in by_member}
    span_index = 0
    for match in _IDENTIFIER_RE.finditer(masked):
        name = match.group()
        if name not in definitions and name not in member_names:
            continue
        position = match.start()
        while span_index < len(spans) and spans[span_index][1] <= position:
            span_index += 1
        owner = ""
        if span_index < len(spans) and spans[span_index][0] <= position:
            owner = spans[span_index][2]
        if name not in definitions:
            # A member body may call a sibling through the implicit object, as in ``post_in(x)``; member lowering
            # leaves a call among overloads for code generation to resolve, so it names every overload of the member.
            if owner and _implicit_member_call(masked, match.start(), match.end()):
                for specialization in owner_specializations[owner]:
                    callees[owner].update(by_member.get((specialization, name), ()))
            continue
        if owner == name:
            continue
        if owner:
            callees[owner].add(name)
        else:
            external.add(name)
    for match in _QUALIFIED_MEMBER_RE.finditer(masked):
        external.update(
            by_member.get((match.group("owner"), match.group("member")), ())
        )
    return callees, external


def _without_templates(preprocessor: Any, masked: str) -> str:
    """``masked`` with blanks for its templates, except explicit specializations, which are concrete code."""
    parts, position = [], 0
    for start, end in preprocessor._find_template_declaration_spans(masked):
        if start < position or _EXPLICIT_SPECIALIZATION_RE.match(masked, start):
            continue
        parts += [masked[position:start], " " * (end - start)]
        position = end
    return "".join([*parts, masked[position:]])


def prune_unreferenced_specialization_members(preprocessor: Any, code: str) -> str:
    """Remove lowered specialization members that the translated program never uses."""
    specializations = sorted(
        preprocessor._materialized_struct_specializations,
        key=lambda name: (-len(name), name),
    )
    if not specializations:
        return code
    masked = preprocessor._mask_comments_and_literals(code)
    if _ENTRY_RE.search(masked) is None:
        return code
    definitions = _lowered_definitions(preprocessor, masked, specializations)
    _add_instantiated_functions(preprocessor, code, masked, definitions)
    if not definitions:
        return code
    spans = sorted(
        (start, end, name)
        for name, entries in definitions.items()
        for start, end, _specialization, _member in entries
    )
    if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
        return code
    callees, external = _referencing_definitions(masked, definitions, spans)
    # Code generation finds the member that ``(a + b).norm()`` names once it knows the type of the value. A call in a
    # template is no use yet: its instantiations name what they call.
    called_from = _without_templates(preprocessor, masked)
    value_members = ValueMemberNames(definitions)
    outside, position = [], 0
    for start, end, name in spans:
        outside.append(called_from[position:start])
        position = end
        callees[name].update(
            functions_called_on_values(called_from[start:end], value_members)
        )
    outside.append(called_from[position:])
    external.update(functions_called_on_values("".join(outside), value_members))
    # A helper is live when code outside the helpers names it, or when a live helper does.
    live: Set[str] = set()
    pending = sorted(external)
    while pending:
        name = pending.pop()
        if name in live:
            continue
        live.add(name)
        pending.extend(sorted(callees[name] - live))
    replacements = [
        (start, end, re.sub(r"[^\r\n]", "", code[start:end]))
        for start, end, name in spans
        if name not in live
    ]
    if not replacements:
        return code
    return preprocessor._apply_text_replacements(code, replacements)
