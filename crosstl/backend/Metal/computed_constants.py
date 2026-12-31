"""``constexpr`` functions that compute their value step by step, and the calls that Metal evaluates while it compiles.

::

    constexpr int log2i(int n) { return n <= 1 ? 0 : 1 + log2i(n / 2); }
    constexpr uint reverse(uint v, int bits) { uint r = 0; for (int i = 0; i < bits; i++) { ... } return r; }

    template <int N, int Stages = log2i(N)> struct Fft { ... };
    if constexpr (log2i(N) > 3) { ... }

The preprocessor evaluates a function that is one ``return`` after some constants. One that calls itself, or has loops,
branches or variables, is evaluated here: the function and the functions it calls become a small CrossGL program, whose
constant evaluator (:mod:`crosstl.translator.semantics.constant_calls`) follows C++'s rules and gives up where a value
is not certain.

:func:`fold_computed_calls` writes the value in place of such a call whose arguments are numbers, so that the recursion,
which no GPU language allows, is gone where Metal has none either. It does the same for the functions that count the
elements of an array (:mod:`.array_length_calls`).
"""

import re

from .array_length_calls import array_length_functions, with_array_lengths
from .identifier_scan import named_identifiers

__all__ = [
    "computed_value",
    "computes_its_value",
    "finish_computed_calls",
    "fold_computed_calls",
]

_COMPUTES = re.compile(r"\b(?:for|while|do|if|switch)\b|\+\+|--|[-+*/%&|^]=|<<=|>>=")
_VARIABLE = re.compile(
    r"[;{]\s*(?!return\b|constexpr\b|const\b|static\b)[A-Za-z_]\w*\s+[A-Za-z_]\w*\s*[=;{]"
)
_CONSTEXPR_CONDITION = re.compile(r"if\s+constexpr\s*\(")
_CONSTEXPR_VARIABLE = re.compile(
    r"\bconstexpr\s+(?:[A-Za-z_][\w:]*\s+)+[A-Za-z_]\w*\s*=([^;{}]*);"
)
_MEMBER_FUNCTION = re.compile(
    r"\b(?:static\s+constexpr|constexpr\s+static)\s+(?:inline\s+)?(?P<type>[A-Za-z_]\w*)\s+(?P<name>[A-Za-z_]\w*)\s*\("
)
_BODY = re.compile(r"\s*(?:const\s*)?(?:noexcept\s*)?\{")
_ARGUMENT_LIST = re.compile(r"\w\s*<(?![<=])")
_LABEL_END = re.compile(r"::|[?:;{}]")
_NEXT_TOKEN = re.compile(r"\S")
_DECLARED_TYPE = re.compile(r"([A-Za-z_]\w*)\s+$")
_BEFORE_VALUES = frozenset({"return", "else", "do", "case"})
_NAMES = re.compile(r"[A-Za-z_]\w*")


def _body(function):
    return function.source[function.source.find("{") :]


def computes_its_value(function):
    """Whether ``function`` calls itself or has statements other than constants and a ``return``."""
    body = _body(function)
    return (
        re.search(rf"\b{re.escape(function.name)}\s*(?:<[^;(]*>\s*)?\(", body)
        is not None
        or _COMPUTES.search(body) is not None
        or _VARIABLE.search(body) is not None
    )


def computed_value(preprocessor, function, bindings, functions, return_type):
    """The text of what ``function`` returns for the parameter values ``bindings``, or ``None``."""
    evaluators = preprocessor._computed_constant_evaluators
    source = _concrete_source(preprocessor, function, bindings)
    if source is None:
        return None
    text = "\n".join([*_called_sources(function, functions), source])
    if text not in evaluators:
        evaluators[text] = _evaluator(text)
    evaluator = evaluators[text]
    parameters = preprocessor._static_constexpr_function_parameters(function)
    if evaluator is None or parameters is None:
        return None
    if any(kind is None for _name, kind, _default in parameters):
        return None
    value = evaluator(function.name, [(bindings[p[0]], p[1]) for p in parameters])
    if value is None or isinstance(value, float):
        return None
    if return_type == "bool" or isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _concrete_source(preprocessor, function, bindings):
    """``function`` without its template parameters, whose values are in ``bindings`` too."""
    if not function.is_template:
        return function.source
    if function.variadic_template_parameters:
        return None
    values = {
        name: bindings[name]
        for name in function.template_parameters
        if name in bindings
    }
    opening = function.source.find("<")
    closing = preprocessor._find_matching_angle(function.source, opening)
    if closing is None:
        return None
    source = preprocessor._replace_identifiers(function.source[closing + 1 :], values)
    # A call of itself with other arguments is another function.
    if re.search(rf"\b{re.escape(function.name)}\s*<", source):
        return None
    return source


def _called_sources(function, functions):
    """The other plain functions that ``function`` may call, in the order of the program."""
    found, waiting = {}, [function]
    while waiting:
        for name in set(_NAMES.findall(_body(waiting.pop()))):
            for candidate in functions.get(name, ()):
                if not candidate.is_template and candidate.name != function.name:
                    if candidate.span not in found:
                        found[candidate.span] = candidate
                        waiting.append(candidate)
    return [found[span].source for span in sorted(found)]


def _evaluator(source):
    from ...translator import ast as A
    from ...translator import parse
    from ...translator.semantics.constant_calls import program_evaluators
    from .MetalCrossGLCodeGen import MetalToCrossGLConverter
    from .MetalLexer import MetalLexer
    from .MetalParser import MetalParser

    try:
        tokens = MetalLexer(source, preprocess=False).tokenize()
        program = parse(MetalToCrossGLConverter().generate(MetalParser(tokens).parse()))
    except (ValueError, SyntaxError, NotImplementedError, RecursionError):
        # The function has something that no constant is made of here, such as a name of the program.
        return None
    _scope, evaluator = next(iter(program_evaluators(program)))

    def evaluate(name, arguments):
        literals = [
            (
                A.LiteralNode(value == "true", A.PrimitiveType("bool"))
                if kind == "bool"
                else A.LiteralNode(
                    int(value), A.PrimitiveType(_LITERALS.get(kind, "int"))
                )
            )
            for value, kind in arguments
        ]
        return evaluator.value(A.FunctionCallNode(A.IdentifierNode(name), literals))

    return evaluate


_LITERALS = {"uint": "uint", "ulong": "uint", "size_t": "uint", "uint32_t": "uint"}


def fold_computed_calls(preprocessor, code):
    """Write the value of each call in ``code`` of a function that computes, where the arguments are constants.

    A condition of ``if constexpr``, a ``case`` label, a ``constexpr`` variable and a template argument need the value
    of the other ``constexpr`` functions too.
    """
    if "constexpr" not in code:
        return code
    functions = preprocessor._static_constexpr_function_index(code)
    # Comments can sit inside a function header or a case label.
    # Keep the original offsets for replacements and scope lookup.
    masked = preprocessor._mask_comments_and_literals(code)
    for function in _member_functions(preprocessor, code, masked):
        functions.setdefault(function.name, []).append(function)
    if not functions or next(named_identifiers(code, set(functions), 0), None) is None:
        return code
    computing = {
        name
        for name, candidates in functions.items()
        if any(map(computes_its_value, candidates))
    }
    lengths = array_length_functions(preprocessor, functions)
    constants = _constant_contexts(preprocessor, masked)
    replacements = []
    for call in preprocessor._find_static_constexpr_calls(code, set(functions)):
        if (
            call.name not in computing
            and call.name not in lengths
            and not any(start <= call.span[0] < end for start, end in constants)
            and not _is_template_argument(preprocessor, masked, *call.span)
        ):
            continue
        if _is_declaration(masked, *call.span):
            continue
        if call.name in lengths:
            call = with_array_lengths(preprocessor, code, call, functions)
        value = preprocessor._evaluate_static_constexpr_call(
            call, functions, call.span[0]
        )
        if value is not None:
            replacements.append((*call.span, value))
    return preprocessor._apply_text_replacements(code, replacements)


def _member_functions(preprocessor, code, masked):
    """The ``static constexpr`` member functions of the structures, which a call names as those of a namespace."""
    from .preprocessing.support import _MetalConstexprFunction

    matches = list(_MEMBER_FUNCTION.finditer(masked))
    if not matches:
        return
    structures = preprocessor._find_concrete_struct_definitions(code)
    visibility = preprocessor._metal_namespace_visibility(code)
    for match in matches:
        owner = max(
            (s for s in structures if s.span[0] < match.start() < s.span[1]),
            key=lambda s: s.span[0],
            default=None,
        )
        closing = preprocessor._find_matching_delimiter(
            masked, match.end() - 1, "(", ")"
        )
        body = None if closing is None else _BODY.match(masked, closing + 1)
        if owner is None or body is None:
            continue
        end = preprocessor._find_matching_brace(masked, body.end() - 1)
        if end is None:
            continue
        outer = preprocessor._namespace_at(
            list(visibility.namespace_spans), owner.span[0]
        )
        yield _MetalConstexprFunction(
            name=match["name"],
            span=(match.start(), end),
            source=f"constexpr {code[match.start('type') : end]}",
            namespace=f"{outer}::{owner.name}" if outer else owner.name,
            namespace_visibility=visibility,
        )


def _is_declaration(code, start, end):
    """Whether ``code[start:end]`` declares or defines a function, ``constexpr short factor() {``, and calls none."""
    token = _NEXT_TOKEN.search(code, end)
    following = token.group() if token else ""
    if following != ";":
        return following == "{"
    declared = _DECLARED_TYPE.search(code, max(0, start - 200), start)
    return declared is not None and declared.group(1) not in _BEFORE_VALUES


def _is_template_argument(preprocessor, code, start, end):
    """Whether ``code[start:end]`` is in the argument list of a template, as in ``Block<square(2)>``."""
    statement = max(code.rfind(mark, 0, start) for mark in ";{}") + 1
    for match in _ARGUMENT_LIST.finditer(code, statement, start):
        closing = preprocessor._find_matching_angle(code, match.end() - 1)
        if closing is not None and closing >= end:
            return True
    return False


def _constant_contexts(preprocessor, code):
    """The spans of the conditions of ``if constexpr``, of the ``case`` labels and of the values of ``constexpr``
    variables."""
    spans = [match.span(1) for match in _CONSTEXPR_VARIABLE.finditer(code)]
    for match in named_identifiers(code, {"if", "case"}):
        if match.group() == "case":
            end = _label_end(code, match.end())
            if end is not None:
                spans.append((match.end(), end))
            continue
        condition = _CONSTEXPR_CONDITION.match(code, match.start())
        if condition is not None:
            opening = condition.end() - 1
            end = preprocessor._find_matching_delimiter(code, opening, "(", ")")
            if end is not None:
                spans.append((opening + 1, end))
    return spans


def _label_end(code, start):
    """The position of the colon that ends the ``case`` label whose value starts at ``start``."""
    choices = 0
    for match in _LABEL_END.finditer(code, start):
        if match.group() == "?":
            choices += 1
        elif match.group() == ":":
            if not choices:
                return match.start()
            choices -= 1
        elif match.group() != "::":
            return None
    return None


def finish_computed_calls(preprocessor, code):
    """Fold the calls that the instances of the templates make, then leave out the plain functions that call themselves
    and that nothing else calls any more."""
    if "constexpr" not in code:
        return code
    code = fold_computed_calls(preprocessor, code)
    replacements = []
    for name, candidates in preprocessor._static_constexpr_function_index(code).items():
        for function in candidates:
            start, end = function.span
            if (
                not function.is_template
                and len(candidates) == 1
                and re.search(rf"\b{re.escape(name)}\s*\(", _body(function))
                and all(
                    start <= match.start() < end
                    for match in named_identifiers(code, {name}, 0)
                )
            ):
                replacements.append((start, end, ""))
    return preprocessor._apply_text_replacements(code, sorted(replacements))
