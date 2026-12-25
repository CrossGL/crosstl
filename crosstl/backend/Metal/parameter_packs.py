"""Function templates with a parameter pack.

::

    template <typename T> T sum(T x) { return x; }
    template <typename T, typename... Us> T sum(T x, Us... us) { return x + sum(us...); }

    y = sum(a, b, c);

A pack stands for as many parameters as a call passes ([temp.variadic]). ``expand_parameter_packs`` writes such a template once
for each number of arguments that the calls of the source need, here with two and with one, as an ordinary overload::

    template <typename T, typename Us_0> T sum(T x, Us_0 us_0) { return x + sum(us_0); }
    template <typename T, typename Us_0, typename Us_1> T sum(T x, Us_0 us_0, Us_1 us_1) { return x + sum(us_0, us_1); }

Calls are matched by name, which can only write more overloads than are used. With an empty pack the template competes with
one that has no pack, which is the more specialized of the two ([temp.func.order]), so it is written only when there is none.

A template stays as written when no call needs it, and when its pack is used in a way that is not read here (more than one
pack, a pack of values or templates, a default argument before the pack).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterator

__all__ = ["expand_parameter_packs"]

_PACK_PARAMETER_RE = re.compile(
    r"(?:typename|class)\s*\.\.\.\s*(?P<name>[A-Za-z_]\w*)\s*"
)
_FUNCTION_NAME_RE = re.compile(r"(?P<name>[A-Za-z_]\w*)\s*$")
_FOLD_OPERATOR = r"(?P<{}>&&|\|\||<<|>>|[-+*/%&|^,])"
_FOLD_LEFT_RE = re.compile(
    r"\s*(?:(?P<init>.+?)\s*"
    + _FOLD_OPERATOR.format("first")
    + r")?\s*\.\.\.\s*"
    + _FOLD_OPERATOR.format("op")
    + r"\s*(?P<pattern>.+?)\s*",
    re.DOTALL,
)
_FOLD_RIGHT_RE = re.compile(
    r"\s*(?P<pattern>.+?)\s*" + _FOLD_OPERATOR.format("op") + r"\s*\.\.\.\s*"
    r"(?:" + _FOLD_OPERATOR.format("last") + r"\s*(?P<init>.+?))?\s*",
    re.DOTALL,
)
_EMPTY_FOLDS = {"&&": "true", "||": "false"}
_OPENING = {")": "(", "]": "[", "}": "{", ">": "<"}
_LIMIT = 64


class _Unread(Exception):
    """The template uses its pack in a way this module does not read."""


@dataclass
class _PackTemplate:
    span: tuple[int, int]
    name: str
    type_pack: str
    value_pack: str
    # The template parameters and function parameters before the packs.
    head: list[str]
    fixed: list[str]
    # The declarator of one element, `Us us`.
    element: str
    before_parameters: str
    after_parameters: str
    sizes: set[int] = field(default_factory=set)


def expand_parameter_packs(preprocessor: Any, code: str) -> tuple[str, frozenset[str]]:
    """``code`` with an overload for each argument count in place of each function template with a parameter pack.

    The names of the templates written so come with it.
    """

    if "..." not in code or re.search(r"(?:typename|class)\s*\.\.\.", code) is None:
        return code, frozenset()
    masked = preprocessor._mask_comments_and_literals(code)
    templates = list(_pack_templates(preprocessor, code, masked))
    if not templates:
        return code, frozenset()
    by_name: dict[str, list[_PackTemplate]] = {}
    for template in templates:
        by_name.setdefault(template.name, []).append(template)
    # A pack that only the parameter list names is a call-site specialization like any other.
    unused = {
        name
        for name, group in by_name.items()
        if not any(_uses_pack(template) for template in group)
    }
    templates = [template for template in templates if template.name not in unused]
    if not templates:
        return code, frozenset()
    by_name = {name: by_name[name] for name in by_name if name not in unused}
    declared = _declared_counts(preprocessor, masked, templates)
    spans = sorted(template.span for template in templates)

    pending: list[tuple[str, int]] = []
    names = "|".join(re.escape(name) for name in sorted(by_name))
    call_re = re.compile(rf"\b(?P<name>{names})\b")

    def request(text: str) -> None:
        for name, count in _calls(preprocessor, text, call_re):
            pending.append((name, count))

    position = 0
    outside = []
    for start, end in spans:
        outside.append(code[position:start])
        position = end
    outside.append(code[position:])
    request("".join(outside))

    written: dict[tuple[int, int], dict[int, str]] = {}
    while pending:
        name, count = pending.pop()
        for template in by_name[name]:
            size = count - len(template.fixed)
            if size < 0 or size in template.sizes or size > _LIMIT:
                continue
            if size == 0 and count in declared.get(name, ()):
                continue
            template.sizes.add(size)
            try:
                text = _overload(preprocessor, template, size)
            except _Unread:
                continue
            written.setdefault(template.span, {})[size] = text
            request(
                text[preprocessor._mask_comments_and_literals(text).find("{") + 1 :]
            )
    replaced = preprocessor._apply_text_replacements(
        code,
        [
            (*span, "\n".join(texts[size] for size in sorted(texts)))
            for span, texts in written.items()
        ],
    )
    return replaced, frozenset(
        template.name for template in templates if template.span in written
    )


def _uses_pack(template: _PackTemplate) -> bool:
    """Whether the result or the body of the template names its pack."""

    return _names_pack(template.before_parameters, template) or _names_pack(
        template.after_parameters, template
    )


def _pack_templates(
    preprocessor: Any, code: str, masked: str
) -> Iterator[_PackTemplate]:
    for start, end in preprocessor._find_template_declaration_spans(code):
        opening = masked.find("<", start)
        close = preprocessor._find_matching_template_param_angle(masked, opening)
        if close is None or "..." not in masked[opening:close]:
            continue
        *head, last = preprocessor._split_top_level_commas(code[opening + 1 : close])
        pack = _PACK_PARAMETER_RE.fullmatch(last.strip())
        if pack is None or any("..." in parameter for parameter in head):
            continue
        stop = min(
            (
                index
                for index in (masked.find("{", close), masked.find(";", close))
                if index >= 0
            ),
            default=end,
        )
        parameters = preprocessor._function_parameter_list_span(code[close + 1 : stop])
        if parameters is None:
            continue
        left, right = (close + 1 + offset for offset in parameters)
        # The span may or may not include the parentheses.
        if masked[left : left + 1] == "(":
            left += 1
        if masked[right - 1 : right] == ")":
            right -= 1
        name = _FUNCTION_NAME_RE.search(masked[close + 1 : left].rstrip().rstrip("("))
        listed = [
            text
            for text in preprocessor._split_top_level_commas(code[left:right])
            if text.strip()
        ]
        if name is None or not listed or any("=" in text for text in listed):
            continue
        *fixed, element = listed
        if element.count("...") != 1 or any("..." in text for text in fixed):
            continue
        type_text, _dots, value = element.partition("...")
        value = value.strip()
        if (
            re.search(rf"\b{re.escape(pack.group('name'))}\b", type_text) is None
            or re.fullmatch(r"(?:[A-Za-z_]\w*)?", value) is None
        ):
            continue
        yield _PackTemplate(
            span=(start, end),
            name=name.group("name"),
            type_pack=pack.group("name"),
            value_pack=value,
            head=[text.strip() for text in head],
            fixed=[text.strip() for text in fixed],
            element=f"{type_text.strip()} {value}".strip(),
            before_parameters=code[close + 1 : left],
            after_parameters=code[right:end],
        )


def _declared_counts(
    preprocessor: Any, masked: str, templates: list[_PackTemplate]
) -> dict[str, set[int]]:
    """How many parameters the other functions with the name of a pack template take."""

    names = "|".join(sorted({re.escape(template.name) for template in templates}))
    spans = [template.span for template in templates]
    counts: dict[str, set[int]] = {}
    for match in re.finditer(rf"[\w>&*]\s+[&*]?(?P<name>{names})\s*\(", masked):
        if preprocessor._containing_span(match.start(), sorted(spans)) is not None:
            continue
        opening = match.end() - 1
        close = preprocessor._find_matching_delimiter(masked, opening, "(", ")")
        if (
            close is None
            or re.match(r"\s*(?:const\s*)?(?:\w+\s*)?[{;]", masked[close + 1 :]) is None
        ):
            continue
        if re.search(r"\b(?:return|else)\s*$", masked[: match.start("name")]):
            continue
        counts.setdefault(match.group("name"), set()).add(
            _argument_count(preprocessor, masked, opening + 1, close)
        )
    return counts


def _argument_count(preprocessor: Any, code: str, start: int, end: int) -> int:
    """How many arguments ``code[start:end]`` lists."""

    return sum(
        1
        for argument in preprocessor._split_top_level_commas(code[start:end])
        if argument.strip()
    )


def _calls(
    preprocessor: Any, code: str, call_re: re.Pattern
) -> Iterator[tuple[str, int]]:
    text = preprocessor._mask_comments_and_literals(code)
    for match in call_re.finditer(text):
        opening = match.end()
        opening += len(text[opening:]) - len(text[opening:].lstrip())
        if text[opening : opening + 1] == "<":
            close = preprocessor._find_matching_angle(text, opening)
            if close is None:
                continue
            opening = close + 1
            opening += len(text[opening:]) - len(text[opening:].lstrip())
        if text[opening : opening + 1] != "(":
            continue
        close = preprocessor._find_matching_delimiter(text, opening, "(", ")")
        if close is not None:
            yield (
                match.group("name"),
                _argument_count(preprocessor, code, opening + 1, close),
            )


def _element(text: str, template: _PackTemplate, index: int) -> str:
    for name in (template.type_pack, template.value_pack):
        if name:
            text = re.sub(rf"(?<![\w.]){re.escape(name)}\b", f"{name}_{index}", text)
    return text


def _names_pack(text: str, template: _PackTemplate) -> bool:
    return any(
        name and re.search(rf"(?<![\w.]){re.escape(name)}\b", text)
        for name in (template.type_pack, template.value_pack)
    )


def _overload(preprocessor: Any, template: _PackTemplate, size: int) -> str:
    """The template with ``size`` parameters in place of its pack."""

    parameters = template.head + [
        f"typename {template.type_pack}_{index}" for index in range(size)
    ]
    values = template.fixed + [
        _element(template.element, template, index) for index in range(size)
    ]
    before = template.before_parameters
    if _names_pack(before, template):
        raise _Unread
    if parameters:
        before = f"template <{', '.join(parameters)}>{before}"
    elif re.search(r"\b(?:inline|static)\b", before) is None:
        # Without template parameters it is an ordinary function, which a header can define once per file.
        before = f" inline {before.lstrip()}"
    body = _expanded_body(preprocessor, template, size)
    return f"{before}{', '.join(values)}{body}"


def _expanded_body(preprocessor: Any, template: _PackTemplate, size: int) -> str:
    text = re.sub(
        rf"\bsizeof\s*\.\.\.\s*\(\s*(?:{re.escape(template.type_pack)}"
        + (rf"|{re.escape(template.value_pack)}" if template.value_pack else "")
        + r")\s*\)",
        str(size),
        template.after_parameters,
    )
    while True:
        masked = preprocessor._mask_comments_and_literals(text)
        dots = masked.find("...")
        if dots < 0:
            break
        opening = _enclosing(masked, dots, "(")
        if opening is not None:
            close = preprocessor._find_matching_delimiter(masked, opening, "(", ")")
            fold = (
                None
                if close is None
                else _fold(preprocessor, text[opening + 1 : close], template, size)
            )
            if fold is not None:
                text = f"{text[: opening + 1]}{fold}{text[close:]}"
                continue
        start = _pattern_start(masked, dots)
        pattern = text[start:dots]
        if not _names_pack(pattern, template):
            raise _Unread
        elements = [_element(pattern.strip(), template, index) for index in range(size)]
        end = dots + 3
        if not elements:
            if masked[start - 1 : start] == ",":
                start -= 1
            elif (following := re.match(r"\s*,", masked[end:])) is not None:
                end += following.end()
        lead = pattern[: len(pattern) - len(pattern.lstrip())] if elements else ""
        text = f"{text[:start]}{lead}{', '.join(elements)}{text[end:]}"
    if _names_pack(preprocessor._mask_comments_and_literals(text), template):
        raise _Unread
    return text


def _enclosing(masked: str, position: int, bracket: str) -> int | None:
    """The innermost ``bracket`` open at ``position`` with nothing of another kind opened since."""

    depth = 0
    for index in range(position - 1, -1, -1):
        character = masked[index]
        if character in ")]}":
            depth += 1
        elif character in "([{":
            if depth == 0:
                return index if character == bracket else None
            depth -= 1
        elif character == ";" and depth == 0:
            return None
    return None


def _pattern_start(masked: str, end: int) -> int:
    """Where the pattern that the ``...`` at ``end`` expands begins."""

    nested: list[str] = []
    for index in range(end - 1, -1, -1):
        character = masked[index]
        if character in ")]}" or (character == ">" and masked[index - 1] != "-"):
            nested.append(_OPENING[character])
        elif nested and character == nested[-1]:
            nested.pop()
        elif not nested and character in "([{<,;":
            return index + 1
    raise _Unread


def _fold(
    preprocessor: Any, content: str, template: _PackTemplate, size: int
) -> str | None:
    """The value of the fold expression ``(content)`` ([expr.prim.fold]), or None when it is not one."""

    left = _FOLD_LEFT_RE.fullmatch(content)
    right = _FOLD_RIGHT_RE.fullmatch(content)
    for match, is_left in ((left, True), (right, False)):
        if match is None or not _names_pack(match.group("pattern"), template):
            continue
        operator = match.group("op")
        other = match.group("first" if is_left else "last")
        if other is not None and other != operator:
            continue
        if operator == "," and match.group("init") is None and size == 0:
            continue
        if match.group("init") is None and (
            len(preprocessor._split_top_level_commas(content)) > 1 and operator != ","
        ):
            continue
        operands = [
            _element(match.group("pattern"), template, index) for index in range(size)
        ]
        initial = match.group("init")
        if initial is not None:
            operands = [initial, *operands] if is_left else [*operands, initial]
        if not operands:
            if operator not in _EMPTY_FOLDS:
                raise _Unread
            return _EMPTY_FOLDS[operator]
        if is_left:
            value = operands[0]
            for operand in operands[1:]:
                value = f"({value}) {operator} ({operand})"
            return value
        value = operands[-1]
        for operand in reversed(operands[:-1]):
            value = f"({operand}) {operator} ({value})"
        return value
    return None
