"""Template parameters that a call deduces from an integral constant.

A function may take a flag as a type, so that the branch on it is decided at compile time::

    template <typename T, bool flip = false>
    void add(thread vec<T, 4>& to, const thread vec<T, 4>& a, metal::bool_constant<flip>);

    add(to, a, metal::true_type{});

``metal::true_type`` is ``bool_constant<true>``, which is ``integral_constant<bool, true>``, and an alias template
such as ``template <int n> using Int = metal::integral_constant<int, n>;`` names one too ([temp.alias]/2). So the call
deduces ``flip`` as true, and the default of the parameter does not count ([temp.deduct.call]/1). Deduction in the
importer compares spellings: without a match the parameter kept its default.

``spell_deduced_tags`` writes these types as the ``integral_constant`` they are, in a file with such a function. Base
clauses keep their spelling, which the trait readers know, and so does a name that the file declares itself.
``tag_deducing_template_names`` names the functions, which have to be instantiated for each call: a CrossGL generic
function has type parameters only.
"""

from __future__ import annotations

import re
from typing import Any, Iterator, Sequence

from .integral_constant_tags import library_tag_aliases, library_tag_spellings
from .trait_alias_templates import expand_trait_alias_templates

__all__ = [
    "leaves_tag_undeduced",
    "spell_deduced_tags",
    "tag_deducing_template_names",
]

_TAG = r"(?:(?:::\s*)?metal\s*::\s*)?(?:integral_constant|bool_constant)"
_TRAIT_RE = re.compile(
    r"(?<![\w:.])(?:::\s*)?metal\s*::\s*(?P<name>is_same|is_floating_point|is_integral|is_arithmetic"
    r"|is_signed|is_unsigned|is_scalar|is_vector|is_pointer|is_convertible)\s*<"
)
_VALUE_RE = re.compile(r"\s*(?:\{\s*\}|\(\s*\))")
_TEMPLATE_RE = re.compile(r"\btemplate\s*<")
_HEADER_END_RE = re.compile(r"[{;]")
_DECLARED_NAME_RE = re.compile(r"([A-Za-z_]\w*)\s*\Z")
_NAME_RE = re.compile(r"[A-Za-z_]\w*")


def _tag_deducing_functions(
    preprocessor: Any, masked: str, aliases: Sequence[str]
) -> Iterator[str]:
    """Names of the function templates in ``masked`` with a tag parameter that names one of their value parameters."""

    tag = re.compile(
        rf"(?<![\w.])(?:{_TAG}{''.join('|' + name for name in aliases)})\s*<([^<>]*)>"
    )
    for match in _TEMPLATE_RE.finditer(masked):
        close = preprocessor._find_matching_template_param_angle(
            masked, match.end() - 1
        )
        if close is None:
            continue
        values = {
            parameter.name
            for parameter in preprocessor._parse_template_parameter_list(
                masked[match.end() : close]
            )
            if parameter.name is not None and not parameter.is_type_parameter
        }
        end = _HEADER_END_RE.search(masked, close + 1)
        if not values or end is None:
            continue
        header = masked[close + 1 : end.start()]
        span = preprocessor._function_parameter_list_span(header)
        name = span and _DECLARED_NAME_RE.search(header, 0, span[0])
        if not name or "operator" in header[: span[0]]:
            continue
        if any(
            not values.isdisjoint(_NAME_RE.findall(found.group(1)))
            for found in tag.finditer(header, span[0], span[1])
        ):
            yield name.group(1)


def spell_deduced_tags(preprocessor: Any, code: str) -> str:
    """``code`` with each integral constant type written as ``metal::integral_constant``, if a call deduces one."""

    if "_constant" not in code or "template" not in code:
        return code
    aliases = library_tag_aliases(preprocessor, code)
    masked = preprocessor._mask_comments_and_literals(code)
    if not any(_tag_deducing_functions(preprocessor, masked, sorted(aliases))):
        return code
    code = expand_trait_alias_templates(preprocessor, code, aliases)
    return library_tag_spellings(preprocessor, _traits_as_tags(preprocessor, code))


def _traits_as_tags(preprocessor: Any, code: str) -> str:
    """``code`` with each object of a library trait, ``metal::is_same<T, float>{}``, as one of its base class."""

    replacements = []
    masked = preprocessor._mask_comments_and_literals(code)
    for match in _TRAIT_RE.finditer(masked):
        close = preprocessor._find_matching_angle(code, match.end() - 1)
        if close is None or not _VALUE_RE.match(masked, close + 1):
            continue
        value = f"metal::{match['name']}_v<{code[match.end() : close]}>"
        replacements.append(
            (match.start(), close + 1, f"metal::bool_constant<{value}>")
        )
    return preprocessor._apply_text_replacements(code, replacements)


def tag_deducing_template_names(
    preprocessor: Any, code: str, templates: Sequence[Any]
) -> set[str]:
    """Names of the templates in ``templates`` that deduce a value parameter from an integral constant."""

    if "integral_constant" not in code:
        return set()
    masked = preprocessor._mask_comments_and_literals(code)
    return set(_tag_deducing_functions(preprocessor, masked, ())).intersection(
        template.name for template in templates if template.template_parameter_types
    )


def leaves_tag_undeduced(declared_type: str, names: Any, bindings: Any) -> bool:
    """Whether ``declared_type`` is an integral constant of one of ``names`` that has no binding.

    Its default is not used then, since the argument decides the value.
    """

    match = re.fullmatch(rf"{_TAG}\s*<(.*)>", declared_type.strip(), re.DOTALL)
    return match is not None and any(
        name in names and name not in bindings
        for name in _NAME_RE.findall(match.group(1))
    )
