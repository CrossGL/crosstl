"""Concrete structs whose member functions a function template still to be instantiated calls.

Member lowering (preprocessing/struct_member_lowering.py) moves the member functions of each concrete struct out of
the struct and rewrites every member call it finds. A member call in a function template body is dependent::

    template <typename T, int M, int N>
    void tile_add(thread Tile<T, M, N>& D, thread Tile<T, M, N>& A) { D.frag_at(0, 0) += A.frag_at(0, 0); }

``D.frag_at`` names a member of whichever specialization a call binds ``D`` to, so it is lowered in an instantiation
([temp.dep]). The passes that instantiate deduced calls run after member lowering for calls in member function bodies
(``tile_add(P, Q)`` in ``Block::run``) and for carrier templates (method_struct_carriers.py). Lowering every struct
first leaves the instantiation ``tile_add_float_1_1`` calling ``frag_at`` on a ``Tile_float_1_1`` without members.

:func:`pending_receiver_struct_names` names the concrete structs member lowering keeps whole instead: a struct with
member functions that a pending free function template names, either by its own name or, for a specialization the
struct-template pass materialized, by its primary template with an argument list that mentions the template's own
parameters, or with any argument list when the body calls a temporary (``Dequantize<4, float>{}(w)``). A template is pending when concrete code calls it, directly or through other pending templates, and its
body makes a member call. Once the instantiation round has replaced those calls, the next member-lowering pass lowers
these structs with the instantiated bodies. :func:`final_member_lowering` turns the deferral off for the last pass, so
a struct never reaches CrossGL with its members because a call to a template stayed generic.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from contextlib import contextmanager
from typing import Any, Iterator, Sequence

from .deduced_tags import tag_deducing_template_names
from .method_struct_carriers import method_struct_template_uses
from .name_patterns import any_name
from .value_receiver_calls import deduces_receiver_type

_DEFERRAL_ATTRIBUTE = "_defer_pending_receiver_structs"
_DEFERRED_ATTRIBUTE = "_deferred_receiver_structs"
_MEMBER_CALL_RE = re.compile(
    r"(?:\.|->)\s*(?:template\s+)?[A-Za-z_]\w*\s*(?:<[^;{}()]*>\s*)?\("
)
_MEMBER_TEMPLATE_CALL_RE = re.compile(
    r"(?:\.|->|::)\s*(?:template\s+)?[A-Za-z_]\w*\s*<([^;{}()]*)>\s*\("
)
# `Op op;`, `apply_helper<T, Op> helper;` or `Indexer<T> next {dims};`: a local whose call `op(a, b)` is a call of its
# operator().
_LOCAL_DECLARATION_RE = re.compile(
    r"(?:^|[;{}])\s*(?:const\s+)?(?:thread\s+)?(?!(?:struct|class|union|enum|return|else)\b)"
    r"[A-Za-z_][\w:]*\s*(?:<[^;{}()]*>)?\s+([A-Za-z_]\w*)\s*(?=[;{=])"
)
# `Dequantize<4, float>{}(w)`, `Op()(a, b)`: a call of a temporary's operator().
_TEMPORARY_CALL_RE = re.compile(
    r"(?<![\w.])([A-Za-z_]\w*)\s*(?:<[^;{}()]*>)?\s*(?:\{\s*\}|\(\s*\))\s*\("
)


def _unqualified(name: str) -> str:
    return name.rsplit("::", 1)[-1]


def _called_names(
    masked: str, call_re: re.Pattern[str], start: int, end: int
) -> list[tuple[int, str]]:
    return [
        (match.start(1), match.group(1))
        for match in call_re.finditer(masked, start, end)
    ]


def _makes_receiver_call(masked: str, start: int, end: int) -> bool:
    """Whether ``masked[start:end]`` calls a member, or calls a local declared there as a functor (``op(a, b)``)."""

    if _MEMBER_CALL_RE.search(masked, start, end):
        return True
    body = masked[start:end]
    for match in _LOCAL_DECLARATION_RE.finditer(body):
        if re.search(
            rf"(?<![\w.:]){re.escape(match.group(1))}\s*\(", body[match.end() :]
        ):
            return True
    return False


def _calls_member_of_parameter(masked: str, template: Any) -> bool:
    """Whether ``template`` calls a member of, or calls, a parameter whose type is its own type parameter (``Op op``)."""

    types = [name for name in template.template_parameters if name]
    if not types:
        return False
    header = masked[template.span[0] : template.body_start]
    body = masked[template.body_start : template.span[1]]
    declared = re.compile(
        r"(?<![\w:])(?:"
        + "|".join(re.escape(name) for name in types)
        + r")\s*(?:const\b\s*)?[&*]?\s*([A-Za-z_]\w*)\s*(?=[,)])"
    )
    return any(
        re.search(
            rf"(?<![\w.:]){re.escape(match.group(1))}\s*(?:\)\s*|(?:\.|->)\s*[A-Za-z_]\w*\s*)?\(",
            body,
        )
        for match in declared.finditer(header)
    )


def _calls_static_member_of_parameter(masked: str, template: Any) -> bool:
    """Whether ``template`` calls ``Op::reduce(x)`` for a type parameter ``Op`` or ``using Op = OpFn<T>;`` of one."""

    types = [
        re.escape(name)
        for name in template.template_parameters
        if name and name not in template.template_parameter_types
    ]
    if not types:
        return False
    body = masked[template.body_start : template.span[1]]
    named = "|".join(types)
    types += re.findall(
        rf"\busing\s+([A-Za-z_]\w*)\s*=\s*(?:typename\s+)?(?:{named})\b[^;]*;", body
    )
    return bool(
        re.search(
            rf"(?<![\w:.])(?:{'|'.join(types)})\s*(?:<[^;{{}}()]*>\s*)?::\s*[A-Za-z_]\w*\s*(?:<[^;{{}}()]*>\s*)?\(",
            body,
        )
    )


def parameter_receiver_template_names(
    preprocessor: Any, code: str, templates: Sequence[Any]
) -> set[str]:
    """Names of the ``templates`` that call members of a parameter, while a struct keeps its members for them.

    ``scan(op, x)`` deduces ``Op``, so ``op.get(x)`` in its body names a member only in the instantiation.
    """

    if not deferred_receiver_structs(preprocessor):
        return set()
    masked = preprocessor._mask_comments_and_literals(code)
    return {
        template.name
        for template in templates
        if _calls_member_of_parameter(masked, template)
    }


_OBJECT_DECLARATION_RE = re.compile(
    r"(?<![\w.])([A-Za-z_]\w*)\s*(?:<[^;{}()]*>)?\s*&?\s+([A-Za-z_]\w*)(?=\s*[;={(,)])"
)
_TYPE_ALIAS_RE = re.compile(
    r"\busing\s+([A-Za-z_]\w*)\s*=\s*(?:typename\s+)?(?:::\s*)?(?:[A-Za-z_]\w*\s*::\s*)*([A-Za-z_]\w*)"
)


def _object_declarations(masked: str) -> dict[str, list[tuple[int, str]]]:
    """Where each variable and type alias is declared, in source order, and the name of the type it stands for."""

    found: dict[str, list[tuple[int, str]]] = {}
    for match in _TYPE_ALIAS_RE.finditer(masked):
        found.setdefault(match.group(1), []).append((match.end(), match.group(2)))
    for match in _OBJECT_DECLARATION_RE.finditer(masked):
        found.setdefault(match.group(2), []).append((match.end(), match.group(1)))
    for declarations in found.values():
        declarations.sort()
    return found


def _declared_type(
    declarations: dict[str, list[tuple[int, str]]], name: str, position: int
) -> str | None:
    """The type name of the nearest declaration of ``name`` before ``position``."""

    declared = declarations.get(name, [])
    index = bisect_left(declared, (position, ""))
    return declared[index - 1][1] if index else None


def _passed_struct_names(
    preprocessor: Any,
    masked: str,
    open_paren: int,
    names: set[str],
    declarations: dict[str, list[tuple[int, str]]],
) -> set[str]:
    """Those of ``names`` that the arguments of the call at ``open_paren`` are objects of.

    An argument is a temporary (``Scale{2.0}``), or a variable or the call of a function, whose nearest declaration
    before the call gives its type.
    """

    close = preprocessor._find_matching_delimiter(masked, open_paren, "(", ")")
    if close is None:
        return set()
    found = set()
    for identifier in set(
        re.findall(
            r"(?<![\w.:>])([A-Za-z_]\w*)(?=\s*(?:<[^;{}()]*>\s*)?[{(]|\s*(?:,|$))",
            masked[open_paren + 1 : close],
        )
    ):
        if identifier in names:
            found.add(identifier)
            continue
        declared = _declared_type(declarations, identifier, open_paren)
        if declared is not None and declared not in names:
            # `using loader_t = Loader_float_4; loader_t loader(x);`
            declared = _declared_type(declarations, declared, open_paren)
        if declared in names:
            found.add(declared)
    return found


def _template_argument_names(masked: str, open_angle: int) -> set[str]:
    """Identifiers in the template argument list that starts at ``masked[open_angle] == '<'``."""

    depth = 0
    for index in range(open_angle, len(masked)):
        character = masked[index]
        if character == "<":
            depth += 1
        elif character == ">":
            depth -= 1
            if depth == 0:
                return set(re.findall(r"[A-Za-z_]\w*", masked[open_angle + 1 : index]))
        elif character in ";{}":
            break
    return set()


def _argument_list_start(masked: str, position: int) -> int | None:
    """Where the arguments of the call whose name ends at ``position`` open, behind any template arguments."""

    match = re.compile(r"\s*(?:<[^;{}()]*>\s*)?\(").match(masked, position)
    return None if match is None else match.end() - 1


def pending_receiver_struct_names(
    preprocessor: Any,
    code: str,
    structs: Sequence[Any],
    template_spans: Sequence[tuple[int, int]],
) -> set[str]:
    """Names of the structs in ``structs`` whose members a pending function template call needs."""

    if not getattr(preprocessor, _DEFERRAL_ATTRIBUTE, True) or "template" not in code:
        return set()
    method_structs = [
        struct for struct in structs if struct.methods or struct.template_methods
    ]
    if not method_structs:
        return set()
    aggregate_spans = sorted(
        [struct.span for struct in preprocessor._find_concrete_struct_definitions(code)]
        + [struct.span for struct in preprocessor._find_template_structs(code)]
    )
    templates = [
        template
        for template in preprocessor._find_template_functions(code)
        if preprocessor._containing_span(template.span[0], aggregate_spans) is None
    ]
    if not templates:
        return set()
    masked = preprocessor._mask_comments_and_literals(code)
    primaries = method_struct_template_uses(preprocessor, code, templates)
    concrete_names = sorted({struct.name for struct in method_structs})
    specializations = preprocessor._materialized_struct_specializations
    functor_names = {
        _unqualified(str(specializations[struct.name][0]).lstrip(":"))
        for struct in method_structs
        if struct.name in specializations
    }.union(concrete_names)
    concrete_re = re.compile(r"(?<![\w:])(" + any_name(concrete_names) + r")\b")
    uses: dict[str, set[str]] = {}
    # A template that deduces a value is instantiated after this pass, so ``S::load(x, step)`` waits for it too.
    instantiated = tag_deducing_template_names(preprocessor, code, templates)
    static_call_re = re.compile(concrete_re.pattern + r"\s*::")
    for template in templates:
        named = {
            match.group(1)
            for match in _TEMPORARY_CALL_RE.finditer(
                masked, template.body_start, template.span[1]
            )
        } & functor_names
        calls_receiver = _makes_receiver_call(
            masked, template.body_start, template.span[1]
        )
        if calls_receiver:
            named.update(primaries.get(template.name, ()))
            named.update(
                match.group(1)
                for match in concrete_re.finditer(
                    masked, template.span[0], template.span[1]
                )
            )
        if template.name in instantiated:
            named.update(
                match.group(1)
                for match in static_call_re.finditer(
                    masked, template.body_start, template.span[1]
                )
            )
        # `Op op; op(a, b)` of a type parameter names no structure here, but the arguments of a call do.
        if (
            named
            or calls_receiver
            or _calls_member_of_parameter(masked, template)
            or _calls_static_member_of_parameter(masked, template)
        ):
            uses.setdefault(template.name, set()).update(named)
    if not uses:
        return set()

    call_re = re.compile(
        r"(?<![\w.:])(?<!->)("
        + any_name(sorted({t.name for t in templates}))
        + r")\s*[<(]"
    )
    # A member function of a concrete struct, a member template included, is lowered and instantiated in this pass,
    # so the template calls in its body are pending like calls in concrete functions.
    member_bodies = sorted(
        span for struct in method_structs for span in struct.member_function_body_spans
    )
    pending: set[str] = set()
    call_arguments: dict[str, set[str]] = {}
    declarations = _object_declarations(masked)
    for position, name in _called_names(masked, call_re, 0, len(masked)):
        if (
            preprocessor._containing_span(position, list(template_spans)) is None
            or preprocessor._containing_span(position, member_bodies) is not None
        ):
            pending.add(name)
            # `combine<T, Add<T>>(a, b)`: the instantiation calls members of the structs its arguments name.
            open_paren = _argument_list_start(masked, position + len(name))
            if open_paren is not None:
                # `scan(op, x)`: it calls members of the structs its arguments are objects of.
                call_arguments.setdefault(name, set()).update(
                    _passed_struct_names(
                        preprocessor, masked, open_paren, functor_names, declarations
                    )
                )
            open_angle = masked.find("<", position + len(name))
            if (
                open_angle != -1
                and not masked[position + len(name) : open_angle].strip()
            ):
                call_arguments.setdefault(name, set()).update(
                    _template_argument_names(masked, open_angle)
                )
    worklist = sorted(pending)
    while worklist:
        name = worklist.pop()
        for template in templates:
            if template.name != name:
                continue
            for _position, callee in _called_names(
                masked, call_re, template.body_start, template.span[1]
            ):
                if callee not in pending:
                    pending.add(callee)
                    worklist.append(callee)
    needed = {
        _unqualified(struct_name)
        for name in pending
        for struct_name in uses.get(name, ())
    }
    for name, arguments in sorted(call_arguments.items()):
        if _reaches_receiver_call(name, templates, masked, call_re, uses):
            needed |= {_unqualified(argument) for argument in arguments}
    if not needed:
        return set()
    deferred = {
        struct.name
        for struct in method_structs
        if struct.name in needed
        or (
            struct.name in specializations
            and _unqualified(str(specializations[struct.name][0]).lstrip(":")) in needed
        )
    }
    # A kept struct's member bodies are lowered in the later pass, so the structs they name (`Op op; op(a, b)` with
    # `Op = Add<uint>`) keep their members for that pass too.
    by_name = {struct.name: struct for struct in method_structs}
    if deferred:
        # So do the structs that a call of a member template names: `tile.template row_reduce<MaxOp>(row)`.
        for match in _MEMBER_TEMPLATE_CALL_RE.finditer(masked):
            deferred.update(
                name
                for name in re.findall(r"[A-Za-z_]\w*", match.group(1))
                if name in by_name
            )
    worklist = sorted(deferred)
    while worklist:
        start, end = by_name[worklist.pop()].span
        for match in concrete_re.finditer(masked, start, end):
            if match.group(1) not in deferred:
                deferred.add(match.group(1))
                worklist.append(match.group(1))
    if deferred:
        recorded = getattr(preprocessor, _DEFERRED_ATTRIBUTE, None)
        if recorded is None:
            recorded = set()
            setattr(preprocessor, _DEFERRED_ATTRIBUTE, recorded)
        recorded.update(deferred)
    return deferred


def _reaches_receiver_call(
    name: str,
    templates: Sequence[Any],
    masked: str,
    call_re: re.Pattern[str],
    uses: dict[str, set[str]],
) -> bool:
    """Whether template ``name``, or a template it calls, calls a member of a struct it names."""

    seen = {name}
    worklist = [name]
    while worklist:
        current = worklist.pop()
        if current in uses:
            return True
        for template in templates:
            if template.name != current:
                continue
            for _position, callee in _called_names(
                masked, call_re, template.body_start, template.span[1]
            ):
                if callee not in seen:
                    seen.add(callee)
                    worklist.append(callee)
    return False


def deferred_receiver_structs(preprocessor: Any) -> set[str]:
    """The structs member lowering has kept whole since the last :func:`reset_deferred_receiver_structs`."""

    return set(getattr(preprocessor, _DEFERRED_ATTRIBUTE, ()))


def keeps_members_for_a_later_pass(preprocessor: Any, struct_name: str) -> bool:
    """Whether member lowering keeps ``struct_name`` whole for now, so its calls stay for a later pass too."""

    return getattr(preprocessor, _DEFERRAL_ATTRIBUTE, True) and struct_name in getattr(
        preprocessor, _DEFERRED_ATTRIBUTE, ()
    )


def receiver_keeps_members(preprocessor: Any, declaration: Any) -> bool:
    """Whether a later pass lowers the member calls on the object that ``declaration`` declares.

    Its structure is kept whole, or its type is ``auto`` (value_receiver_calls.py). A type name of the file, such as
    ``typedef Tile<float, 2> Row;``, stands for its structure.
    """

    if declaration is None:
        return False
    if deduces_receiver_type(declaration):
        return True
    names = {
        declaration.raw_type_text.strip().rsplit(maxsplit=1)[-1],
        declaration.declared_type,
        preprocessor._resolve_struct_type_alias_at(
            preprocessor._source_type_alias_bindings,
            declaration.declared_type,
            declaration.type_position,
        ),
    }
    return any(
        name and keeps_members_for_a_later_pass(preprocessor, name) for name in names
    )


def functor_member_keeps_members(
    preprocessor: Any,
    declaration: Any,
    member: str,
    structs_by_name: dict[str, Any],
) -> bool:
    """Whether ``member`` of the declared object is itself an object of a struct whose members a later pass lowers.

    ``value = operate(value, x)`` in a member of ``struct Loader { Operation operate; ... }`` is
    ``self.operate(value, x)`` once ``Loader`` is lowered, while ``Operation`` may still wait for a template call.
    """

    owner = (
        None if declaration is None else structs_by_name.get(declaration.declared_type)
    )
    return owner is not None and keeps_members_for_a_later_pass(
        preprocessor, owner.data_member_types.get(member, "")
    )


def reset_deferred_receiver_structs(preprocessor: Any) -> None:
    setattr(preprocessor, _DEFERRAL_ATTRIBUTE, True)
    setattr(preprocessor, _DEFERRED_ATTRIBUTE, set())


def keeps_whole_structs(preprocessor: Any, code: str) -> bool:
    """Whether a structure in ``code`` still has the members that a pending template call kept it whole for."""

    deferred = deferred_receiver_structs(preprocessor)
    return bool(deferred) and any(
        struct.name in deferred and (struct.methods or struct.template_methods)
        for struct in preprocessor._find_concrete_struct_definitions(code)
    )


@contextmanager
def final_member_lowering(preprocessor: Any) -> Iterator[None]:
    """Lower every struct, including the ones a pending template call kept whole."""

    previous = getattr(preprocessor, _DEFERRAL_ATTRIBUTE, True)
    setattr(preprocessor, _DEFERRAL_ATTRIBUTE, False)
    try:
        yield
    finally:
        setattr(preprocessor, _DEFERRAL_ATTRIBUTE, previous)


@contextmanager
def restarted_member_deferral(preprocessor: Any) -> Iterator[None]:
    """Decide anew which structs member lowering keeps whole; afterwards the earlier ones count as deferred again.

    ``tile_add(P, Q)`` in a member of ``Block`` is instantiated only once ``Block`` is lowered. When a pending call kept
    both ``Block`` and ``Tile`` whole until now, ``Tile`` has to stay so for one pass longer.
    """

    earlier = deferred_receiver_structs(preprocessor)
    setattr(preprocessor, _DEFERRED_ATTRIBUTE, set())
    try:
        yield
    finally:
        setattr(
            preprocessor,
            _DEFERRED_ATTRIBUTE,
            earlier | deferred_receiver_structs(preprocessor),
        )
