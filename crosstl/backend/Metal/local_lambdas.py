"""Lambda expressions of function bodies become free functions.

CrossGL has no closures. A lambda whose every use is a call needs none either: its body can be a function that takes
the captured variables as further parameters ([expr.prim.lambda.closure], [expr.prim.lambda.capture])::

    float k = d[i];                                 float scale_lambda(float x, float k) { return x * k; }
    auto scale = [&](float x) { return x * k; };
    d[i] = scale(2.0f);                             d[i] = scale_lambda(2.0f, k);

:func:`lift_local_lambdas` rewrites the functions of a unit that are not templates, before their templates are
instantiated and their member calls lowered, so the new functions pass through every later step like the source's own.

- An ``auto`` parameter makes the call operator a template. Each call gets a function for its argument types.
- A variable captured by reference that the body may change is passed by reference; any other by value. One captured
  by value that the enclosing function changes later is copied where the lambda stands.
- The result type is the one the lambda states, ``void`` without a returned value, or the type of the returned value.
- A lambda passed to a function template (``apply(scale, 2.0f)``) gives a copy of that template whose calls of the
  parameter are calls of the lambda's function. Where the template hands the parameter on to another one, that one is
  copied too.
- Local type aliases, constants and structures the body names are repeated in the function.

A lambda is left as it is, for the importer's typed refusal, when one of its uses is none of these, or when the type of
a capture, an argument or the result is not known.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any, Callable

from .deduced_types import write_deduced_types
from .local_decltypes import complete_declared_type, local_decltype_uses
from .local_scope_declarations import (
    ScopeDeclaration,
    matching_close,
    split_arguments,
    visible_declarations,
)

__all__ = ["instantiate_lambda_templates", "lift_local_lambdas"]

_IDENTIFIER = re.compile(r"[A-Za-z_]\w*")
# Start at the bracket. Trying a run of whitespace at each position in
# a masked comment is quadratic and can obscure the operand before it.
_LITERAL = re.compile(r"\[(?!\s*\[)")
_DECLARATION = re.compile(
    r"(?P<head>(?:(?:const|constexpr)\s+)*auto\s+(?:const\s+)?(?P<name>[A-Za-z_]\w*)\s*=\s*)\Z"
)
# Clang takes ``__attribute__`` on either side of the specifiers ([expr.prim.lambda] has no such form).
_LAMBDA_HEAD = re.compile(
    r"\s*(?P<specifiers>(?:(?:mutable|constexpr|noexcept)\b\s*|"
    r"__attribute__\s*\(\s*\(\s*(?:always_inline|noinline)\s*\)\s*\)\s*)*)"
    r"(?:->\s*(?P<result>[^{};()=]+?)\s*)?(?=\{)"
)
# Even an attribute we cannot lower introduces a scope. Its arguments may
# contain nested parentheses, so consume them with matching_close.
_ATTRIBUTE = re.compile(
    r"\s*(?:(?:mutable|constexpr|noexcept)\b\s*)*__attribute__\s*\("
)
_ADDRESS_SPACE = re.compile(r"\b(?:thread|threadgroup|device|constant)\b")
_HANDLE = re.compile(
    r"(?:metal::|raytracing::)*(?:texture|depth|sampler|acceleration_structure|instance_acceleration|"
    r"primitive_acceleration|intersection_function_table|visible_function_table|imageblock|command_buffer)\w*"
)
# ``apply`` or ``apply<float, Op>`` before the parenthesis of a call.
_CALLEE = re.compile(
    r"\b(?P<name>[A-Za-z_]\w*)\s*(?:<(?P<arguments>(?:[^;{}()]|\([^;{}()]*\))*)>\s*)?\Z"
)
_TYPE_OF = re.compile(r"\bdecltype\s*\(\s*\Z")
_COMPARISON = re.compile(r"&&|\|\||[=!<>]=|(?<!<)<(?!<)|(?<!>)>(?!>)")
_VALUE_TYPE = re.compile(
    r"(?:bool|char|uchar|short|ushort|int|uint|long|ulong|half|float|bfloat|size_t|ptrdiff_t|"
    r"u?int(?:8|16|32|64)_t|packed_\w+)(?:[234](?:x[234])?)?"
)


class _NotLifted(Exception):
    """This lambda has a use, a capture or a result the rewrite does not cover."""


@dataclass(frozen=True)
class _TemplateCall:
    """A call that takes a lambda: the name, where it starts, its parenthesis and the template arguments it writes."""

    name: str
    start: int
    opening: int
    template_arguments: list[str]


@dataclass(frozen=True)
class _Lambda:
    """A lambda expression in the text of one function."""

    start: int
    end: int
    captures: str
    parameters: str
    result: str
    mutable: bool
    body: str
    unsupported_attribute: bool


@dataclass(frozen=True)
class _Capture:
    """One further parameter of the lifted function and the variable each call passes for it."""

    name: str
    parameter: str
    argument: str


@dataclass
class _Lifted:
    """The functions one lambda became, by the types of its deduced arguments."""

    name: str
    expression: _Lambda
    captures: list[_Capture]
    prelude: str
    snapshots: str
    functions: dict[tuple[str, ...] | None, str] = field(default_factory=dict)
    # The names of the template copies that call these functions, by the template's place and its parameter.
    copies: dict[tuple[int, int], str] = field(default_factory=dict)
    definitions: list[str] = field(default_factory=list)


def lift_local_lambdas(preprocessor: Any, code: str) -> str:
    """Turn the lambda expressions of ``code``'s functions into functions (see the module docstring)."""
    code = write_deduced_types(preprocessor, code)
    if not _has_lambda(preprocessor._mask_comments_and_literals(code)):
        return code
    given_up: set[str] = set()
    copied: set[str] = set()
    while True:
        source = _Source(preprocessor, code)
        candidates = []
        for function in preprocessor._find_non_template_function_definitions(
            code, source.template_spans
        ):
            start, end = function.span
            text = code[start:end]
            if text in given_up:
                continue
            body = function.body_span[0] - start
            if not _has_lambda(preprocessor._mask_comments_and_literals(text[body:])):
                continue
            candidates.append((start, end, text, body))
            source.callers[start] = text
        # The functions occupy disjoint spans. Lift one lambda per caller
        # against the same declaration map, then rescan the rewritten bodies
        # together for calls that depend on a newly introduced helper.
        parts = []
        cursor = 0
        deduces = False
        for start, end, text, body in candidates:
            rewrite = _FunctionRewrite(source, text, start, body)
            lifted = rewrite.run()
            if lifted is None:
                given_up.add(text)
                continue
            definitions, text = lifted
            copied |= rewrite.copied
            lead = len(text) - len(text.lstrip())
            replacement = "\n" + "\n".join(definitions) + "\n" + text[lead:]
            deduces |= any("decltype" in definition for definition in definitions)
            # Only names that survived a successful lift can collide with
            # names in later functions. Failed probes also try fresh names.
            source.identifiers.update(_IDENTIFIER.findall(replacement))
            parts.extend((code[cursor:start], replacement))
            cursor = end
        if not parts:
            return _without_unused_templates(preprocessor, code, copied)
        parts.append(code[cursor:])
        code = "".join(parts)
        if deduces:
            # ``auto`` parameters have a type now, which the lambdas inside these may depend on.
            code = write_deduced_types(preprocessor, code)


def instantiate_lambda_templates(
    preprocessor: Any, code: str, instantiate: Callable[[str, set[str]], str]
) -> str:
    """Lift the lambdas of ``code``, those of called function templates once ``instantiate`` gave them concrete types.

    ``instantiate(code, names)`` instantiates the calls of the templates ``names`` alone. The calls in an instantiated
    body are bound after its lambdas are lifted, because the arguments may be parameters of a lambda.
    """
    while True:
        code = lift_local_lambdas(preprocessor, code)
        names = _lambda_template_names(
            preprocessor, preprocessor._find_template_functions(code)
        )
        with preprocessor._call_result_scope.active(code):
            instantiated = instantiate(code, names) if names else code
        if instantiated == code:
            return code
        code = instantiated


def _lambda_template_names(preprocessor: Any, templates: Any) -> set[str]:
    """The function templates with a lambda in their body, which only an instantiation gives concrete types."""
    return {
        template.name
        for template in templates
        if "[" in template.source
        and _has_lambda(preprocessor._mask_comments_and_literals(template.source))
    }


def _without_unused_templates(preprocessor: Any, code: str, copied: set[str]) -> str:
    """``code`` without the ``copied`` function templates whose every call took a lambda.

    What is left of them has a parameter no concrete type names. A unit without entry points keeps them, because the
    files that include it may call them.
    """
    if not copied or not any(
        function.is_entry
        for function in preprocessor._find_non_template_function_definitions(
            code, preprocessor._find_template_declaration_spans(code)
        )
    ):
        return code
    masked = preprocessor._mask_comments_and_literals(code)
    unused = [
        template
        for template in preprocessor._find_template_functions(code)
        if template.name in copied
    ]
    rest = masked
    for template in reversed(unused):
        start, end = template.span
        rest = rest[:start] + rest[end:]
    # A copied template can call another one, so a template that stays keeps those that it names.
    while True:
        named = set(re.findall(r"\b[A-Za-z_]\w*", rest))
        kept = [template for template in unused if template.name in named]
        if not kept:
            break
        unused = [template for template in unused if template.name not in named]
        rest = " ".join(masked[slice(*template.span)] for template in kept)
    for template in reversed(unused):
        start, end = template.span
        code = code[:start] + code[end:]
    return code


def _has_lambda(masked: str) -> bool:
    return any(
        not expr.unsupported_attribute for expr in _lambda_expressions(masked, masked)
    )


def _lambda_expressions(text: str, masked: str, start: int = 0):
    """The lambda expressions of ``text`` in source order, an outer one before those in its body."""
    for match in _LITERAL.finditer(masked, start):
        opening = match.start()
        if (opening and masked[opening - 1] == "[") or _is_subscript(
            masked, opening - 1
        ):
            continue
        closing = matching_close(masked, opening)
        if closing is None:
            continue
        position = closing + 1
        parameters = ""
        opened = re.compile(r"\s*\(").match(masked, position)
        if opened:
            end = matching_close(masked, opened.end() - 1)
            if end is None:
                continue
            parameters = text[opened.end() : end]
            position = end + 1
        head = _LAMBDA_HEAD.match(masked, position)
        unsupported_attribute = head is None
        while head is None and (attribute := _ATTRIBUTE.match(masked, position)):
            end = matching_close(masked, attribute.end() - 1)
            if end is None:
                break
            position = end + 1
            head = _LAMBDA_HEAD.match(masked, position)
        if head is None:
            continue
        body_end = matching_close(masked, head.end())
        if body_end is None:
            continue
        yield _Lambda(
            opening,
            body_end + 1,
            text[opening + 1 : closing].strip(),
            parameters,
            text[head.start("result") : head.end("result")] if head["result"] else "",
            "mutable" in head["specifiers"],
            text[head.end() + 1 : body_end],
            unsupported_attribute,
        )


def _is_subscript(masked: str, position: int) -> bool:
    """Whether the ``[`` after ``masked[: position + 1]`` follows an operand, which it then subscripts."""
    while position >= 0 and masked[position].isspace():
        position -= 1
    if position < 0 or not (masked[position].isalnum() or masked[position] in "_])"):
        return False
    if not masked.endswith("return", 0, position + 1):
        return True
    return re.search(r"\breturn\Z", masked[max(position - 6, 0) : position + 1]) is None


# What follows an expression in parentheses, or stands before it, when the expression may be written to.
_WRITTEN_AFTER = re.compile(
    r"(?:\s*(?:\.\s*\w+|\[[^\[\]]*\]))*\s*(?:(?:[-+*/%&|^]|<<|>>)?=(?!=)|\+\+|--|\()"
)
_WRITTEN_BEFORE = re.compile(
    r"(?:\+\+|--|(?<![\w\])&\s])\s*&|"
    r"(?<!\w)(?!(?:return|case|else|if|for|while|switch)\b)\w+)\s*$"
)


def _free_identifiers(masked: str):
    """``(name, position)`` of the identifiers of ``masked`` that are no member and no qualified name."""
    for match in _IDENTIFIER.finditer(masked):
        before = masked[: match.start()].rstrip()
        if before.endswith((".", "->", "::")) and not before.endswith("..."):
            continue
        yield match.group(), match.start()


def _chosen_objects(masked: str) -> str:
    """The conditionals in parentheses that ``masked`` writes to, takes the address of or calls something with."""
    found = []
    opened = []
    for position, character in enumerate(masked):
        if character == "(":
            opened.append(position)
        elif character == ")" and opened:
            start = opened.pop()
            text = masked[start : position + 1]
            if "?" in text and (
                _WRITTEN_AFTER.match(masked, position + 1)
                or _WRITTEN_BEFORE.search(masked[max(start - 80, 0) : start])
            ):
                found.append(text)
    return " ".join(found)


def _is_changed(masked: str, name: str, pointer: bool = False) -> bool:
    """Whether ``masked`` may change ``name``: an assignment, ``&name``, a method call or a call argument.

    So may the same of a conditional that can choose ``name``, and a reference to it. What a ``pointer`` points to is
    no part of it: ``p[i] = 1`` leaves ``p`` as it is.
    """
    path = rf"(?<![\w.]){re.escape(name)}\b"
    if pointer:
        # ``(p)[i]``, which a macro writes, passes nothing.
        masked = re.sub(
            rf"(?<![\w>\])\s])\s*\(\s*({path})\s*\)(?=\s*\[)", r" \1", masked
        )
    else:
        path += r"(?:\s*(?:\.\s*\w+|\[[^\[\]]*\]))*"
    return bool(
        re.search(rf"{path}\s*(?:(?:[-+*/%&|^]|<<|>>)?=(?!=)|\+\+|--|\()", masked)
        or re.search(rf"(?:\+\+|--|(?<![\w\])&\s])\s*&)\s*{path}", masked)
        or re.search(rf"[(,]\s*{path}\s*(?=[,)])", masked)
        or re.search(rf"[?:]\s*{path}\s*(?=[:,)])", _chosen_objects(masked))
        or re.search(rf"&\s*\w+\s*(?:=[^;]*?|\(|\{{)\s*{path}\s*[;:)}}]", masked)
    )


@dataclass
class _Source:
    """Analysis shared only until the next edit to this translation unit."""

    preprocessor: Any
    code: str
    callers: dict[int, str] = field(default_factory=dict)

    @cached_property
    def template_spans(self):
        return self.preprocessor._find_template_declaration_spans(self.code)

    @cached_property
    def identifiers(self):
        return set(_IDENTIFIER.findall(self.code))

    @cached_property
    def caller_context(self):
        # Specializations can precede the typedefs that their local variables
        # require. As for a generated helper, probe after the whole unit.
        # Append the callers together so the unit is scanned only once.
        parts = [self.code]
        offsets = {}
        position = len(self.code)
        for start, text in self.callers.items():
            offsets[start] = position + 1
            parts.append(text)
            position += 1 + len(text)
        probe = "\n".join(parts)
        return probe, self.context(probe), offsets

    def context(self, probe):
        structs = self.preprocessor._find_concrete_struct_definitions(probe)
        return self.preprocessor._reachability_type_context(
            probe,
            self.preprocessor._find_template_declaration_spans(probe),
            structs,
            self.preprocessor._find_template_structs(probe),
        )


class _FunctionRewrite:
    """Lifts the first lambda of one function that can be lifted."""

    def __init__(self, source: _Source, text: str, start: int, body: int):
        self.source = source
        self.preprocessor = source.preprocessor
        self.code = source.code
        self.text = text
        self.start = start
        self.body = body
        self.masked = self.preprocessor._mask_comments_and_literals(text)
        self.taken = source.identifiers.copy()
        self.copied: set[str] = set()

    def run(self) -> tuple[list[str], str] | None:
        for expression in _lambda_expressions(self.text, self.masked, self.body):
            if expression.unsupported_attribute:
                continue
            try:
                return self.lift(expression)
            except _NotLifted:
                continue
        return None

    # Names and types

    def fresh(self, name: str) -> str:
        candidate, index = name, 2
        while candidate in self.taken:
            candidate, index = f"{name}_{index}", index + 1
        self.taken.add(candidate)
        return candidate

    def inferrer(self, text: str, position: int):
        """A function that types an expression written at ``position`` of the function ``text``."""
        start = position
        preprocessor = self.preprocessor
        if text is self.text:
            probe, context, offsets = self.source.caller_context
            position += offsets[self.start]
        else:
            # A generated helper has its own parameters and body.
            probe = f"{self.code}\n{text}"
            context = self.source.context(probe)
            position += len(self.code) + 1
        views = (
            *preprocessor._lazy_variable_type_views_at(
                probe,
                context.buffer_element_types,
                context.local_variable_types,
                position,
            ),
            preprocessor._lazy_struct_field_types_at(
                context.receiver_variable_types, context.structs_by_name, position
            ),
        )

        def infer(expression: str) -> str | None:
            expression = re.sub(r"\A\s*(?:\+\+|--)|(?:\+\+|--)\s*\Z", "", expression)
            with preprocessor._call_result_scope.active(probe):
                found = preprocessor._infer_argument_type(
                    expression, *views, context.structs_by_name
                )
            if found is None and _is_condition(expression):
                return "bool"
            if found is None and _IDENTIFIER.fullmatch(expression.strip()):
                return self.declared_name(text, expression.strip(), start)
            return None if found is None else str(found)

        return infer

    def declared_name(self, text: str, name: str, position: int) -> str | None:
        """The file's name for the type of the object ``name``: ``Row`` for ``thread Row& r``, or ``None``."""
        masked = self.preprocessor._mask_comments_and_literals(text)
        body = self.body if text == self.text else masked.find("{")
        visible = visible_declarations(masked, body, position)
        declaration = visible.get(name)
        if declaration is None or declaration.kind == "definition":
            return None
        named = _ADDRESS_SPACE.sub("", _without_storage(declaration.type_text)).strip()
        reference = "".join(declaration.pointer.split())
        if declaration.extents or reference not in {"", "&"} or named in visible:
            return None
        return named if named != "auto" and _IDENTIFIER.fullmatch(named) else None

    # One lambda

    def with_declared_types(self, expression: _Lambda) -> _Lambda:
        """Resolve decltype(local) before a capture turns a value into a reference parameter."""
        if "decltype" not in expression.body:
            return expression
        body = expression.body
        masked = self.preprocessor._mask_comments_and_literals(body)
        visible = visible_declarations(self.masked, self.body, expression.start)
        _, _, initialized = _capture_list(expression.captures)
        parameters = {d.name for d in _parameter_declarations(expression.parameters)}
        nested = list(_lambda_expressions(body, masked))
        for start, end, name in reversed(list(local_decltype_uses(masked))):
            source = visible.get(name)
            if (
                source is None
                or source.kind != "variable"
                or name in parameters
                or name in initialized
            ):
                continue
            if any(inner.start <= start < inner.end for inner in nested):
                continue
            local = visible_declarations(masked, 0, start)
            if name in local:
                continue
            declared = complete_declared_type(
                source.type_text + source.pointer, source.extents
            )
            if declared is None:
                continue
            # A local alias of the same spelling might mean something else
            # in the lifted function. Leave dependent spellings unresolved.
            if any(
                token in local or token in parameters or token in visible
                for token in _IDENTIFIER.findall(declared)
            ):
                continue
            body = body[:start] + declared + body[end:]
        return replace(expression, body=body)

    def lift(self, expression: _Lambda) -> tuple[list[str], str]:
        expression = self.with_declared_types(expression)
        declared = _DECLARATION.search(self.masked, 0, expression.start)
        invoked = re.compile(r"\s*\(").match(self.masked, expression.end)
        if invoked:
            # `auto n = [](int x) { ... }(3);` declares the result.
            declared = None
        if declared:
            name = declared["name"]
            finish = re.compile(r"\s*;").match(self.masked, expression.end)
            if finish is None:
                raise _NotLifted
        elif invoked:
            name = "invoked"
        else:
            name = _enclosing_call(self.masked, expression.start, self.body).name
        lifted = _Lifted(
            self.fresh(f"{name}_lambda"),
            expression,
            *self.captured(expression, name, bool(declared)),
        )
        if declared:
            edits = self.rewritten_uses(lifted, name, finish.end())
            edits.append((declared.start("head"), finish.end(), lifted.snapshots))
        elif invoked:
            opening = invoked.end() - 1
            closing = matching_close(self.masked, opening)
            arguments = split_arguments(self.text, self.masked, opening, closing)
            call = self.call(lifted, arguments, self.text, opening)
            # In return[=]{...}() the bracket itself separated the tokens.
            if self.masked.endswith("return", 0, expression.start):
                call = " " + call
            edits = [(expression.start, closing + 1, call)]
        else:
            edits = [self.rewritten_template_call(expression.start, lifted)]
        if lifted.snapshots and not declared:
            raise _NotLifted
        text = self.text
        for start, end, replacement in sorted(edits, reverse=True):
            text = text[:start] + replacement + text[end:]
        return lifted.definitions, text

    def rewritten_uses(self, lifted: _Lifted, name: str, start: int) -> list:
        """The edits that replace each use of the closure ``name`` after ``start``."""
        edits = []
        done = -1
        # ``apply<float, decltype(scale)>(2.0f, scale)`` names the closure's type before the closure.
        types = []
        for found, position in _free_identifiers(self.masked):
            if found != name or position < start or position < done:
                continue
            declaration = visible_declarations(self.masked, self.body, position).get(
                name
            )
            if declaration is None or declaration.position > lifted.expression.start:
                continue
            if declaration.end < lifted.expression.start - 1:
                continue
            self.require_visible(lifted, position)
            opened = re.compile(r"\s*\(").match(self.masked, position + len(name))
            if opened is None and _TYPE_OF.search(self.masked, 0, position):
                types.append(position)
                continue
            if opened is None:
                edits.append(self.rewritten_template_call(position, lifted))
                done = edits[-1][1]
                continue
            closing = matching_close(self.masked, opened.end() - 1)
            arguments = split_arguments(
                self.text, self.masked, opened.end() - 1, closing
            )
            if any(re.search(rf"\b{name}\b", argument) for argument in arguments):
                raise _NotLifted
            call = self.call(lifted, arguments, self.text, position)
            edits.append((position, closing + 1, call))
            done = closing + 1
        if any(all(not start < use < end for start, end, _ in edits) for use in types):
            raise _NotLifted
        return edits

    def require_visible(self, lifted: _Lifted, position: int) -> None:
        """Refuse a call where another declaration hides a captured variable."""
        there = visible_declarations(self.masked, self.body, position)
        here = visible_declarations(self.masked, self.body, lifted.expression.start)
        for capture in lifted.captures:
            if capture.argument in here and (
                capture.argument not in there
                or there[capture.argument].position != here[capture.argument].position
            ):
                raise _NotLifted

    # Captures

    def captured(
        self, expression: _Lambda, name: str, declared: bool
    ) -> tuple[list[_Capture], str, str]:
        """``(captures, prelude, snapshots)``: the further parameters, repeated declarations and copies.

        Only a ``declared`` lambda can run after a variable it copied has changed.
        """
        by_value, explicit, copied = _capture_list(expression.captures)
        visible = visible_declarations(self.masked, self.body, expression.start)
        body = self.preprocessor._mask_comments_and_literals(expression.body)
        own = {
            declaration.name
            for declaration in _parameter_declarations(expression.parameters)
        }
        infer = None
        captures: dict[str, _Capture] = {}
        prelude: dict[str, tuple[int, str]] = {}
        snapshots = []
        uses = list(_free_identifiers(body))
        uses += [
            (used, -1)
            for used, _ in _free_identifiers(
                f"{expression.parameters} {expression.result}"
            )
        ]
        hidden: set[str] = set()
        # A parameter that refers to thread storage may refer to a captured variable.
        aliased = any(
            re.search(r"[&*]", parameter)
            and not re.search(r"\b(?:const|device|constant|threadgroup)\b", parameter)
            for parameter in split_arguments(expression.parameters)
        )
        for used, position in uses:
            if position >= 0 and used not in visible and used not in copied:
                continue
            inner = visible_declarations(body, 0, position) if position >= 0 else {}
            if used in own or used in inner:
                if position >= 0 and used in inner and inner[used].depth == 0:
                    hidden.add(used)
                continue
            if used in captures or used in prelude:
                continue
            if used in copied:
                infer = infer or self.inferrer(self.text, expression.start)
                value_type = infer(copied[used])
                if value_type is None:
                    raise _NotLifted
                copy = self.fresh(f"{name}_{used}")
                snapshots.append(f"{value_type} {copy} = {copied[used]};")
                captures[used] = _by_type(
                    used,
                    value_type,
                    copy,
                    expression.mutable and _is_changed(body, used),
                )
                continue
            declaration = visible.get(used)
            if declaration is None:
                continue
            if declaration.kind == "definition" or (
                "constexpr" in declaration.type_text.split()
            ):
                self.repeat(declaration, visible, prelude)
                continue
            if declaration.type_text.split()[-1:] == ["auto"]:
                infer = infer or self.inferrer(self.text, expression.start)
                found = infer(used)
                if found is None:
                    raise _NotLifted
                declaration = ScopeDeclaration(
                    used, found, "", "", declaration.position, declaration.end, 0
                )
            value = explicit.get(used, by_value)
            written = f"{declaration.type_text}{declaration.pointer}"
            pointer = "*" in written and not declaration.extents
            changed = _is_changed(body, used, pointer)
            argument = used
            later = self.masked[expression.end :] if declared else ""
            if value and (_is_changed(later, used) or (expression.mutable and changed)):
                if declaration.extents or "&" in declaration.pointer:
                    raise _NotLifted
                argument = self.fresh(f"{name}_{used}")
                written = f"{_without_storage(declaration.type_text)} {declaration.pointer}".strip()
                snapshots.append(f"{written} {argument} = {used};")
            captures[used] = _capture_parameter(
                declaration,
                argument,
                changed and not (value and not expression.mutable),
                aliased and not value,
            )
        if hidden & captures.keys():
            raise _NotLifted
        repeated = "".join(text for _, text in sorted(prelude.values()))
        return list(captures.values()), repeated, " ".join(snapshots)

    def repeat(
        self,
        declaration: ScopeDeclaration,
        visible: dict[str, ScopeDeclaration],
        prelude: dict[str, tuple[int, str]],
    ) -> None:
        """Repeat a local alias, structure or constant, and those it names, in the lifted function."""
        if declaration.name in prelude:
            return
        text = self.text[declaration.position : declaration.end].strip()
        prelude[declaration.name] = (declaration.position, f" {text}")
        masked = self.masked[declaration.position : declaration.end]
        for used, _ in _free_identifiers(masked):
            other = visible.get(used)
            if other is None or used == declaration.name:
                continue
            if other.kind != "definition" and (
                "constexpr" not in other.type_text.split()
            ):
                raise _NotLifted
            self.repeat(other, visible, prelude)

    # Functions

    def call(
        self,
        lifted: _Lifted,
        arguments: list[str],
        text: str,
        position: int,
        names: dict[str, str] | None = None,
    ) -> str:
        """The call of the function for ``arguments``, written at ``position`` of ``text``."""
        parameters = split_arguments(lifted.expression.parameters)
        if len(arguments) != len(parameters):
            raise _NotLifted
        passed = [
            (names or {}).get(capture.name, capture.argument)
            for capture in lifted.captures
        ]
        if names is not None and re.search(r"\bauto\b", lifted.expression.parameters):
            # In a copied template, the arguments have types that only its instantiation knows.
            name = self.generic_function(lifted, parameters)
            return f"{name}({', '.join([*arguments, *passed])})"
        deduced = []
        infer = None
        for parameter, argument in zip(parameters, arguments):
            if re.search(r"\bauto\b", parameter):
                infer = infer or self.inferrer(text, position)
                found = infer(argument)
                if found is None:
                    raise _NotLifted
                deduced.append(found)
        key = tuple(deduced)
        if key not in lifted.functions:
            name = lifted.name
            if lifted.functions:
                name = self.fresh(f"{lifted.name}_{len(lifted.functions) + 1}")
            self.define(lifted, name, parameters, deduced)
            lifted.functions[key] = name
        return f"{lifted.functions[key]}({', '.join([*arguments, *passed])})"

    def generic_function(self, lifted: _Lifted, parameters: list[str]) -> str:
        """The function template with a type parameter for each ``auto`` parameter of the lambda."""
        if None not in lifted.functions:
            count = sum(bool(re.search(r"\bauto\b", value)) for value in parameters)
            types = [self.fresh(f"Auto{index}") for index in range(count)]
            name = lifted.functions[None] = self.fresh(f"{lifted.name}_generic")
            self.define(lifted, name, parameters, types, generic=True)
        return lifted.functions[None]

    def define(
        self,
        lifted: _Lifted,
        name: str,
        parameters: list[str],
        deduced: list[str],
        generic: bool = False,
    ) -> None:
        types = iter(deduced)
        written = []
        for parameter in parameters:
            if re.search(r"\bauto\b", parameter):
                parameter = _bound_parameter(parameter, next(types))
            written.append(parameter)
        written += [capture.parameter for capture in lifted.captures]
        written = [_without_aliases(value, lifted.prelude) for value in written]
        head = f"{name}({', '.join(written)}) {{{lifted.prelude}"
        body = f"{lifted.expression.body}}}"
        result = lifted.expression.result.strip()
        lead = ""
        if generic:
            lead = f"template <{', '.join(f'typename {name}' for name in deduced)}>\n"
            returned = re.search(r"\breturn\b\s*[^;\s]", body)
            result = result or ("auto" if returned else "void")
        elif not result or result == "auto":
            typed = _without_aliases(body, lifted.prelude)
            result = self.result_type(f"void {head}", typed)
        result = _without_aliases(result, lifted.prelude)
        if lifted.prelude:
            _require_file_scope_types(f"{result} {', '.join(written)}", lifted.prelude)
        lifted.definitions.append(f"{lead}inline {result} {head}{body}\n")

    def result_type(self, head: str, body: str) -> str:
        """The type of the values ``body`` returns: every ``return`` of a lambda has the same one."""
        text = head + body
        masked = self.preprocessor._mask_comments_and_literals(text)
        for inner in _lambda_expressions(text, masked, len(head)):
            blank = " " * (inner.end - inner.start)
            masked = masked[: inner.start] + blank + masked[inner.end :]
        returns = [
            (match.start(), text[match.end() : masked.index(";", match.end())].strip())
            for match in re.finditer(r"\breturn\b", masked)
        ]
        values = [(position, value) for position, value in returns if value]
        if not values:
            return "void"
        for position, value in values:
            infer = self.inferrer(text, position)
            found = infer(value) or self.template_result(value, infer)
            if found is not None:
                return found
        raise _NotLifted

    def template_result(self, value: str, infer: Any) -> str | None:
        """The type of a call of overloaded templates that all return the type of the same argument."""
        called = re.match(r"([A-Za-z_]\w*)\s*\(", value)
        if called is None or matching_close(value, called.end() - 1) != len(value) - 1:
            return None
        arguments = split_arguments(value[called.end() : -1])
        results = set()
        for template in self.preprocessor._find_template_functions(self.code):
            if template.name != called.group(1):
                continue
            result = re.match(
                r"\s*(?:(?:inline|static|constexpr|METAL_FUNC)\s+)*(\w+)\s+\w+\s*\(",
                template.source,
            )
            parameters = split_arguments(
                self.preprocessor._template_function_parameter_text(template) or ""
            )
            bound = [
                argument
                for parameter, argument in zip(parameters, arguments)
                if result and re.fullmatch(rf"{result[1]}\s+\w+", parameter)
            ]
            if not bound or result[1] not in template.template_parameters:
                return None
            results.add(infer(bound[0]))
        return results.pop() if len(results) == 1 else None

    # Lambdas passed to function templates

    def rewritten_template_call(
        self, position: int, lifted: _Lifted
    ) -> tuple[int, int, str]:
        """The edit that calls a copy of a template with the lambda at ``position`` bound to its parameter."""
        callee = _enclosing_call(self.masked, position, self.body)
        written = lifted.expression
        used = _IDENTIFIER.match(self.masked, position)
        spelling = used.group() if used else self.text[written.start : written.end]
        passed = [capture.argument for capture in lifted.captures]
        return self.template_call(callee, spelling, self.text, lifted, passed)

    def template_call(
        self,
        callee: _TemplateCall,
        spelling: str,
        text: str,
        lifted: _Lifted,
        captures: list[str],
    ) -> tuple[int, int, str]:
        """The edit for the call ``callee`` in ``text`` whose argument ``spelling`` is the lambda."""
        masked = self.preprocessor._mask_comments_and_literals(text)
        closing = matching_close(masked, callee.opening)
        arguments = split_arguments(text, masked, callee.opening, closing)
        slots = [
            index
            for index, value in enumerate(arguments)
            if value.strip() == spelling.strip()
        ]
        if len(slots) != 1:
            raise _NotLifted
        copy, bound = self.copied_template(
            callee.name, slots[0], len(arguments), lifted
        )
        explicit = [
            argument
            for index, argument in enumerate(callee.template_arguments)
            if index != bound
        ]
        if explicit:
            copy += f"<{', '.join(explicit)}>"
        passed = [
            argument for index, argument in enumerate(arguments) if index != slots[0]
        ]
        return (
            callee.start,
            closing + 1,
            f"{copy}({', '.join([*passed, *captures])})",
        )

    def copied_template(
        self, name: str, slot: int, count: int, lifted: _Lifted
    ) -> tuple[str, int]:
        """The name of the copy of the template ``name`` that takes ``count`` arguments, with the lambda in ``slot``.

        The second value is the place of the template parameter that stood for the lambda's type.
        """
        templates = [
            template
            for template in self.preprocessor._find_template_functions(self.code)
            if template.name == name
            and self.preprocessor._callable_accepts_argument_count(
                self.preprocessor._template_function_parameter_text(template) or "",
                count,
            )
        ]
        if len(templates) != 1:
            raise _NotLifted
        template = templates[0]
        text = self.preprocessor._mask_comments_and_literals(
            self.code[template.span[0] : template.span[1]]
        )
        introduced = re.match(r"\s*template\s*<", text)
        if introduced is None or template.namespace:
            raise _NotLifted
        angle = self.preprocessor._find_matching_angle(text, introduced.end() - 1)
        opening = re.compile(rf"\b{template.name}\s*\(").search(text, angle)
        if opening is None:
            raise _NotLifted
        closing = matching_close(text, opening.end() - 1)
        parameters = split_arguments(text[opening.end() : closing])
        if len(parameters) != count:
            raise _NotLifted
        closure = re.fullmatch(
            r"(?:const\s+|thread\s+)*(?P<type>[A-Za-z_]\w*)(?:\s+const)?\s*&{0,2}\s*(?P<name>[A-Za-z_]\w*)",
            parameters[slot].strip(),
        )
        declared = split_arguments(text[introduced.end() : angle])
        bound = [
            parameter
            for parameter in declared
            if closure
            and re.fullmatch(
                rf"(?:typename|class)\s+{closure['type']}", parameter.strip()
            )
        ]
        if len(bound) != 1:
            raise _NotLifted
        rest = text[closing + 1 :]
        result = text[angle + 1 : opening.start()]
        place = declared.index(bound[0])
        key = (template.span[0], slot)
        if key in lifted.copies:
            if lifted.copies[key] is None:
                # ``const_for_loop`` hands the lambda to itself and has a pass of its own, which unrolls it.
                raise _NotLifted
            return lifted.copies[key], place
        extra = []
        names = {}
        for capture in lifted.captures:
            names[capture.name] = self.fresh(f"{lifted.name}_{capture.name}")
            extra.append(
                re.sub(
                    rf"\b{capture.name}\b(?=\W*(?:\[|\)|\Z))",
                    names[capture.name],
                    capture.parameter,
                )
            )
        kept = [value for index, value in enumerate(parameters) if index != slot]
        name = self.fresh(f"{template.name}_{lifted.name}")
        # Before the body is written, because the template can hand the lambda to itself.
        lifted.copies[key] = None if self.is_unrolled(template) else name
        remaining = [value for value in declared if value is not bound[0]]
        lead = f"template <{', '.join(remaining)}>" if remaining else ""
        head = f"{result} {name}({', '.join([*kept, *extra])})"
        body = self.with_calls(lifted, closure["name"], f"{head}{rest}", names)
        if re.search(rf"\b{closure['type']}\b", body):
            raise _NotLifted
        lifted.definitions.append(f"{lead}{body}\n")
        self.copied.add(template.name)
        return name, place

    def is_unrolled(self, template: Any) -> bool:
        """Whether ``template`` is the ``const_for_loop`` whose calls the preprocessor writes out itself."""
        verified = self.preprocessor._const_for_loop_contract_verified
        return verified and template.name == "const_for_loop"

    def with_calls(
        self, lifted: _Lifted, parameter: str, text: str, names: dict[str, str]
    ) -> str:
        """``text`` with every call of ``parameter`` calling the lambda's function, here or in the callee it goes to."""
        position = 0
        while True:
            found = re.compile(rf"(?<![\w.]){parameter}\b").search(text, position)
            if found is None:
                return text
            opened = re.compile(r"\s*\(").match(text, found.end())
            if opened is None:
                callee = _enclosing_call(text, found.start(), text.index("{"))
                passed = [names[capture.name] for capture in lifted.captures]
                start, end, call = self.template_call(
                    callee, parameter, text, lifted, passed
                )
                text = text[:start] + call + text[end:]
                position = start + call.index("(")
                continue
            closing = matching_close(text, opened.end() - 1)
            arguments = split_arguments(text[opened.end() : closing])
            call = self.call(lifted, arguments, text, found.start(), names)
            text = text[: found.start()] + call + text[closing + 1 :]
            position = found.start() + call.index("(")


def _enclosing_call(masked: str, position: int, first: int) -> _TemplateCall:
    """The call whose argument list holds ``position``, in a body that starts at ``first``."""
    depth = 0
    for index in range(position - 1, first - 1, -1):
        character = masked[index]
        if character in ")]}":
            depth += 1
        elif character in "([{":
            if depth:
                depth -= 1
                continue
            named = _CALLEE.search(masked[:index])
            if character != "(" or named is None:
                break
            before = masked[: named.start()].rstrip()
            if before.endswith((".", "->", "::")):
                break
            return _TemplateCall(
                named["name"],
                named.start(),
                index,
                split_arguments(named["arguments"] or ""),
            )
    raise _NotLifted


def _is_condition(expression: str) -> bool:
    """Whether ``expression`` is a comparison or a logical expression."""
    depth = 0
    outer = []
    for character in expression:
        if character in "([{":
            depth += 1
        elif character in ")]}":
            depth -= 1
        elif not depth:
            outer.append(character)
    text = "".join(outer)
    if "?" in text or "," in text:
        return False
    return text.lstrip().startswith("!") or bool(_COMPARISON.search(text))


def _capture_list(text: str) -> tuple[bool, dict[str, bool], dict[str, str]]:
    """``(by_value, explicit, copied)``: the default, the captures that name a variable, those with an initializer."""
    by_value = False
    explicit: dict[str, bool] = {}
    copied: dict[str, str] = {}
    for entry in split_arguments(text):
        entry = entry.strip()
        if entry in {"&", "="}:
            by_value = entry == "="
            continue
        name, _, value = entry.partition("=")
        name = name.strip()
        if value.strip() and not name.startswith("&"):
            copied[name] = value.strip()
        elif not value and _IDENTIFIER.fullmatch(name.lstrip("&").strip()):
            explicit[name.lstrip("&").strip()] = not name.startswith("&")
        else:
            raise _NotLifted
    return by_value, explicit, copied


def _parameter_declarations(parameters: str) -> list[ScopeDeclaration]:
    text = f"({parameters}) {{"
    return list(visible_declarations(text, len(text), len(text)).values())


def _without_storage(type_text: str) -> str:
    kept = [word for word in type_text.split() if word not in {"static", "constexpr"}]
    return " ".join(kept)


def _by_type(name: str, value_type: str, argument: str, changed: bool) -> _Capture:
    base, star, _ = value_type.partition("*")
    return _capture_parameter(
        ScopeDeclaration(name, base.strip(), star, "", 0, 0, 0), argument, changed
    )


def _capture_parameter(
    declaration: ScopeDeclaration, argument: str, changed: bool, aliased: bool = False
) -> _Capture:
    """The parameter that receives the variable ``declaration`` declares.

    It is a reference when the body may change the variable, or see a change made through an ``aliased`` parameter.
    """
    name = declaration.name
    base = _without_storage(declaration.type_text)
    pointer = "".join(declaration.pointer.split())
    if base.endswith("*"):
        base, pointer = base[:-1].strip(), "*"
    if pointer.startswith("*"):
        # A reference to a pointer is passed on as the pointer itself or as another reference.
        pointer = re.sub(r"(?:thread)?&\Z", "", pointer)
    if "[[" in base or pointer not in {"", "*", "&", "*const"}:
        raise _NotLifted
    spaced = base if _ADDRESS_SPACE.search(base) else f"thread {base}"
    if declaration.extents:
        if pointer == "&":
            return _Capture(name, f"{spaced} (&{name}){declaration.extents}", argument)
        if pointer:
            raise _NotLifted
        if declaration.extents.count("[") > 1:
            return _Capture(name, f"{spaced} (&{name}){declaration.extents}", argument)
        return _Capture(name, f"{spaced}* {name}", argument)
    if pointer.startswith("*"):
        reference = " thread&" if changed and pointer == "*" else ""
        return _Capture(name, f"{spaced}*{reference} {name}", argument)
    if pointer == "&":
        return _Capture(name, f"{spaced}& {name}", argument)
    plain = re.sub(r"\b(?:const|thread)\b", "", base).strip()
    if _HANDLE.match(plain) or (
        not changed and not aliased and _VALUE_TYPE.fullmatch(plain)
    ):
        if not _ADDRESS_SPACE.search(base.replace("thread ", "")):
            return _Capture(name, f"{plain} {name}", argument)
    if not changed and "const" not in spaced.split():
        spaced = f"const {spaced}"
    return _Capture(name, f"{spaced}& {name}", argument)


def _bound_parameter(parameter: str, bound: str) -> str:
    """``parameter`` with the type ``bound`` deduced for its ``auto`` ([temp.deduct.call])."""
    pattern = re.search(r"\bauto\b(?P<rest>[^=]*)", parameter)
    rest = pattern["rest"].strip()
    if rest.startswith("*"):
        if not bound.rstrip().endswith("*"):
            raise _NotLifted
        bound = bound.rstrip()[:-1].strip()
    outer = set(parameter[: pattern.start()].split())
    if rest.startswith(("*", "&")) and outer:
        # `device auto* p` deduces `float` from a `device float*`: the qualifiers are the parameter's own.
        kept = [
            word
            for word in bound.split()
            if word not in outer and not _ADDRESS_SPACE.fullmatch(word)
        ]
        bound = " ".join(kept) if not bound.endswith("*") else bound
    elif rest.startswith("&") and not _ADDRESS_SPACE.search(parameter):
        bound = f"thread {bound}"
        rest = rest.replace("&&", "&")
    return f"{parameter[: pattern.start()]}{bound} {rest}"


def _without_aliases(text: str, prelude: str) -> str:
    """``text`` with the aliases ``prelude`` declares replaced by the types they name."""
    aliases = re.findall(r"\busing\s+([A-Za-z_]\w*)\s*=\s*([^;]+);", prelude)
    aliases += [
        (name, named)
        for named, name in re.findall(
            r"\btypedef\s+([^;]*?[\w>*])\s*\b([A-Za-z_]\w*)\s*;", prelude
        )
    ]
    for name, named in reversed(aliases):
        text = re.sub(rf"\b{name}\b", named.strip(), text)
    return text


def _require_file_scope_types(signature: str, prelude: str) -> None:
    """Refuse a signature that names a declaration only the function's body repeats."""
    declared = {
        match.group(1)
        for match in re.finditer(
            r"\b(?:using|struct|enum(?:\s+class)?)\s+([A-Za-z_]\w*)|\btypedef\b[^;]*?([A-Za-z_]\w*)\s*;",
            prelude,
        )
    }
    if declared & set(_IDENTIFIER.findall(signature)):
        raise _NotLifted
