"""Choose among the free function templates that all deduce their arguments for one call.

Metal programs overload helpers on the address space of a pointer, and on the type of a function passed as a template
argument::

    template <typename S> S offset(uint i, device const int* shape, device const S* strides, int n);
    template <typename S> S offset(uint i, constant const int* shape, constant const S* strides, int n);

    typedef void (whole_t)(device const float*, device float*, int);
    typedef void (tail_t)(device const float*, device float*);
    template <whole_t f> void run(device const float* a, device float* b, int n);
    template <tail_t f> void run(device const float* a, device float* b, int n);

Deduction looks at neither: it matches the shape of each parameter type without its qualifiers, and binds a function
name to a parameter of any type. Every overload then fits, and the call used to stay unresolved.

``select_template_matches`` applies the rules that tell them apart:

* A pointer converts to another address space only where one contains the other, which none of Metal's named spaces do
  (MSL 4, section 4), and never loses ``const`` ([conv.qual]). A non-``const`` reference binds only an object of its own
  address space.
* A function converts to a template parameter of function type only when the two types are the same
  ([temp.arg.nontype]/5). Template arguments that ``impl<float>`` leaves out are deduced from the parameter's type
  ([temp.deduct.funcaddr]).
* Of two viable functions, the one that converts no argument worse and at least one better is selected
  ([over.match.best]/2.1). Two conversions are compared only where both parameters are built-in values, or pointers to
  one type that differ in ``const``.
* Otherwise the most specialized template is selected (overload_partial_order.py).

An address space, a type or a signature that isn't known rules nothing out, and more than one candidate that remains is
returned as it is, so the caller still refuses the call.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from .overload_partial_order import most_specialized_templates
from .overload_precedence import _builtin_value_type

__all__ = ["select_template_matches"]

_ADDRESS_SPACES = frozenset(
    {
        "constant",
        "device",
        "object_data",
        "ray_data",
        "thread",
        "threadgroup",
        "threadgroup_imageblock",
    }
)
_QUALIFIERS = _ADDRESS_SPACES | {"const", "volatile"}
_TOKEN_RE = re.compile(r"[A-Za-z_]\w*|\S")
# Fundamental type keywords cannot name a user-declared function type.
# Keep aliases such as uint32_t out of this set.
_FUNDAMENTAL_TYPES = frozenset(
    {
        "bool",
        "char",
        "short",
        "int",
        "long",
        "float",
        "double",
        "signed",
        "unsigned",
        "void",
    }
)
_FUNCTION_TYPEDEF = (
    r"\btypedef\s+(?P<result>[^;(){{}}]+?)\s*(?:\(\s*\*?\s*{name}\s*\)|\b{name})\s*\("
)
_FUNCTION_ALIAS = (
    r"\busing\s+{name}\s*=\s*(?P<result>[^;(){{}}]+?)\s*(?:\(\s*\*\s*\)\s*)?\("
)
_OBJECT_RE = re.compile(
    r"(?P<dereference>\*\s*)?(?P<name>[A-Za-z_]\w*)\s*(?P<subscript>\[[^\[\]]*\])?"
)
_TEMPLATE_ID_RE = re.compile(r"(?:::)?(?P<name>[A-Za-z_]\w*)\s*(?P<arguments><.*>)?")


def _pointee(type_text: str) -> tuple[str | None, bool, str] | None:
    """The address space, ``const`` and unqualified type that a pointer or an array of one level refers to."""
    text = type_text.strip().rstrip("&").strip()
    text = re.sub(r"\s*\[[^\[\]]*\]$", " *", text)  # An array decays to a pointer.
    if text.count("*") != 1 or not re.search(r"\*\s*(?:const\s*)?$", text):
        return None
    tokens = _TOKEN_RE.findall(text[: text.index("*")])
    spaces = [token for token in tokens if token in _ADDRESS_SPACES]
    if len(spaces) > 1:
        return None
    unqualified = " ".join(token for token in tokens if token not in _QUALIFIERS)
    return spaces[0] if spaces else None, "const" in tokens, unqualified


def _reference_accepts(parameter: str, argument: str) -> bool:
    """Whether a reference parameter can bind the argument, as far as their address spaces tell."""
    if "*" in parameter or "*" in argument:
        return True
    tokens = set(_TOKEN_RE.findall(parameter))
    expected = tokens & _ADDRESS_SPACES
    actual = set(_TOKEN_RE.findall(argument)) & _ADDRESS_SPACES
    # A const reference to thread storage can bind a temporary copy of an object that lives elsewhere.
    copies = "const" in tokens and expected <= {"thread"}
    return copies or not expected or not actual or expected == actual


def _with_address_space(
    argument: str, type_text: str | None, environment: Mapping[str, str]
) -> str | None:
    """The type of an argument that names an object, with the address space the object lives in."""
    match = _OBJECT_RE.fullmatch(argument.strip())
    if type_text is None or match is None or _pointee(type_text) is not None:
        return type_text
    declared = environment.get(match["name"])
    if declared is None or set(_TOKEN_RE.findall(type_text)) & _ADDRESS_SPACES:
        return type_text
    if match["subscript"] or match["dereference"]:
        pointee = _pointee(declared)
        space = pointee[0] if pointee is not None else None
    else:
        spaces = set(_TOKEN_RE.findall(declared)) & _ADDRESS_SPACES
        space = None if spaces or re.search(r"[*&\[]", declared) else "thread"
    return f"{space} {type_text}" if space else type_text


def _accepts(parameter: str, argument: str | None) -> bool:
    if argument is None:
        return True
    expected, actual = _pointee(parameter), _pointee(argument)
    if expected is not None and actual is not None:
        spaces = {expected[0], actual[0]} - {None}
        return len(spaces) < 2 and (expected[1] or not actual[1])
    return not parameter.rstrip().endswith("&") or _reference_accepts(
        parameter, argument
    )


def _conversion_rank(pre: Any, parameter: str, argument: str | None) -> int | None:
    """0 when the argument already has the parameter's type, 1 when it is converted, None when it isn't known."""
    if argument is None:
        return None
    expected, actual = _pointee(parameter), _pointee(argument)
    if expected is not None and actual is not None:
        return int(expected[1] != actual[1]) if expected[2] == actual[2] else None
    values = []
    for type_text in (parameter, argument):
        tokens = _TOKEN_RE.findall(type_text.rstrip().rstrip("&"))
        text = " ".join(token for token in tokens if token not in _QUALIFIERS)
        values.append(_builtin_value_type(pre, text))
    return None if None in values else int(values[0] != values[1])


def _outranks(better: Sequence[int | None], worse: Sequence[int | None]) -> bool:
    wins = False
    for left, right in zip(better, worse):
        if left is None or right is None:
            if left is not right:
                return False
        elif left > right:
            return False
        elif left < right:
            wins = True
    return wins


def _parameter_types(pre: Any, parameters: str) -> tuple[str, ...]:
    """The canonical types of a function's parameters, without names and top-level ``const``."""
    types = []
    for parameter in pre._split_top_level_commas(parameters):
        if not parameter.strip() or parameter.strip() == "void":
            continue
        text = pre._normalize_function_parameter_type_text(parameter) or parameter
        head, star, tail = text.rpartition("*")
        tokens = _TOKEN_RE.findall(head if star else text)
        qualifiers = sorted(token for token in tokens if token in _QUALIFIERS)
        if not star and "&" not in text:
            qualifiers = []
        value = " ".join(token for token in tokens if token not in _QUALIFIERS)
        value = _builtin_value_type(pre, value) or value
        types.append(" ".join([*qualifiers, value, star, "&" * tail.count("&")]))
    return tuple(types)


def _parenthesized(pre: Any, text: str, opening: int) -> str | None:
    closing = pre._find_matching_delimiter(text, opening, "(", ")")
    return None if closing is None else text[opening + 1 : closing]


def _function_type_parameters(
    pre: Any, name: str, source: str
) -> tuple[str, ...] | None:
    """The parameter types of the function type that ``name`` is a typedef or alias of."""
    if name in _FUNDAMENTAL_TYPES or not re.fullmatch(r"[A-Za-z_]\w*", name):
        return None
    for pattern in (_FUNCTION_TYPEDEF, _FUNCTION_ALIAS):
        match = re.search(pattern.format(name=name), source)
        if match is not None and "decltype" not in match.group("result"):
            parameters = _parenthesized(pre, source, match.end() - 1)
            return None if parameters is None else _parameter_types(pre, parameters)
    return None


def _declared_functions(
    pre: Any, argument: str, source: str
) -> list[tuple[tuple[str, ...], frozenset[str]]] | None:
    """The parameter types of each function that a template argument such as ``impl<float>`` can name.

    The second item of a pair has the template parameters that the argument leaves out.
    """
    match = _TEMPLATE_ID_RE.fullmatch(argument.strip().lstrip("&").strip())
    if match is None:
        return None
    signatures = []
    spelled = match.group("arguments")
    if spelled is not None:
        arguments = pre._split_top_level_commas(spelled[1:-1])
        for template in pre._find_template_functions(source):
            if template.name != match.group("name"):
                continue
            opening = re.search(rf"\b{template.name}\s*\(", template.source)
            if opening is None:
                return None
            bindings, _variadic = pre._template_argument_bindings(template, arguments)
            parameters = _parenthesized(pre, template.source, opening.end() - 1)
            if parameters is None:
                return None
            unbound = frozenset(template.template_parameters) - set(bindings)
            types = _parameter_types(
                pre, pre._replace_identifiers(parameters, bindings)
            )
            signatures.append((types, unbound))
        return signatures or None
    spans = pre._find_template_declaration_spans(source)
    for function in pre._find_non_template_function_definitions(source, spans):
        if function.name != match.group("name"):
            continue
        header = source[function.span[0] : function.body_span[0]]
        opening = re.search(rf"\b{function.name}\s*\(", header)
        parameters = (
            None if opening is None else _parenthesized(pre, header, opening.end() - 1)
        )
        if parameters is None:
            return None
        signatures.append((_parameter_types(pre, parameters), frozenset()))
    return signatures or None


def _is_function_type(
    expected: Sequence[str], declared: Sequence[str], unbound: frozenset[str]
) -> bool:
    """Whether one choice of the ``unbound`` template parameters makes ``declared`` the types ``expected``."""
    seen: set[str] = set()

    def pattern(token: re.Match[str]) -> str:
        name = token.group()
        if name not in unbound:
            return re.escape(name)
        if name in seen:
            return f"(?P={name})"
        seen.add(name)
        return f"(?P<{name}>[^,]+?)"

    spelled = _TOKEN_RE.sub(pattern, ",".join(declared))
    return re.fullmatch(spelled, ",".join(expected)) is not None


def _function_arguments_fit(
    pre: Any, template: Any, arguments: Sequence[str], source: str
) -> bool:
    """Whether each function given as a template argument has the function type its parameter declares."""
    types = getattr(template, "template_parameter_types", None) or {}
    for name, argument in zip(template.template_parameters, arguments):
        expected = _function_type_parameters(pre, types.get(name, ""), source)
        if expected is None:
            continue
        declared = _declared_functions(pre, argument, source)
        if declared is not None and not any(
            _is_function_type(expected, types, unbound) for types, unbound in declared
        ):
            return False
    return True


def binding_references(
    pre: Any,
    enabled: Sequence[tuple[Any, Mapping[str, str]]],
    call_arguments: Sequence[str],
    argument_types: Sequence[str | None],
    buffers: Mapping[str, Any],
    variables: Mapping[str, str],
) -> list[tuple[Any, Mapping[str, str]]]:
    """The candidates whose reference parameters bind the arguments, or all of them when none does.

    ``buffers`` and ``variables`` have the types of the pointers and of the other names visible at the call.
    """
    environment = {}
    for argument in call_arguments:
        match = _OBJECT_RE.fullmatch(argument.strip())
        if match is not None:
            name = match["name"]
            pointer = getattr(buffers.get(name), "pointer_type", None)
            declared = pointer or variables.get(name)
            if declared is not None:
                environment[name] = declared
    argument_types = [
        _with_address_space(argument, type_text, environment)
        for argument, type_text in zip(call_arguments, argument_types)
    ]
    binding = [
        candidate
        for candidate in enabled
        if all(
            map(
                _accepts,
                pre._split_top_level_commas(
                    _named_reference_text(
                        pre._template_function_parameter_text(candidate[0]) or ""
                    )
                ),
                argument_types,
            )
        )
    ]
    return binding or list(enabled)


def _named_reference_text(parameters: str) -> str:
    """``parameters`` without the names that follow a ``&``."""
    return re.sub(r"&\s*[A-Za-z_]\w*(?=\s*(?:,|$))", "&", parameters)


def _without_empty_packs(pre: Any, matches: Sequence[Any], count: int) -> list[Any]:
    """``matches`` without those whose parameter pack takes none of ``count`` arguments, where another has no pack.

    ``void f(T)`` is more specialized than ``void f(T, Args...)`` for ``f(x)`` ([temp.deduct.partial]/11).
    """

    def types(match: Any) -> tuple[str, ...]:
        template, arguments, parameters = match
        bindings = dict(zip(template.template_parameters, arguments))
        return tuple(
            pre._replace_identifiers(type_text, bindings)
            for type_text, _name, variadic in parameters
            if not variadic
        )

    exact = {
        types(match)
        for match in matches
        if not any(variadic for _type, _name, variadic in match[2])
    }
    return [
        match
        for match in matches
        if not (
            any(variadic for _type, _name, variadic in match[2])
            and len(types(match)) == count
            and types(match) in exact
        )
    ]


def select_template_matches(
    pre: Any,
    matches: Sequence[tuple[Any, list[str], list[tuple[str, str, bool]]]],
    call_arguments: Sequence[str],
    argument_types: Sequence[str | None],
    environment: Mapping[str, str],
    source: str,
) -> list[tuple[Any, list[str], list[tuple[str, str, bool]]]]:
    """The deduced matches that stay after overload resolution: one, or all of them when none is proven better."""
    argument_types = [
        _with_address_space(argument, type_text, environment)
        for argument, type_text in zip(call_arguments, argument_types)
    ]
    matches = _without_empty_packs(pre, matches, len(call_arguments))
    viable = []
    for match in matches:
        template, arguments, parameters = match
        if any(variadic for _type, _name, variadic in parameters):
            return list(matches)
        bindings: Mapping[str, str] = dict(zip(template.template_parameters, arguments))
        types = [
            pre._replace_identifiers(type_text, bindings)
            for type_text, _name, _variadic in parameters
        ]
        if all(map(_accepts, types, argument_types)) and _function_arguments_fit(
            pre, template, arguments, source
        ):
            ranks = [
                _conversion_rank(pre, type_text, argument)
                for type_text, argument in zip(types, argument_types)
            ]
            viable.append((match, ranks))
    for match, ranks in viable:
        others = [other for other in viable if other[0] is not match]
        if all(_outranks(ranks, other) for _match, other in others):
            return [match]
    best = most_specialized_templates(
        pre,
        [
            (match[0], match)
            for match, ranks in viable
            if not any(_outranks(other, ranks) for _match, other in viable)
        ],
    )
    if len(best) == 1:
        return [best[0][1]]
    return [match for match, _ranks in viable] or list(matches)
