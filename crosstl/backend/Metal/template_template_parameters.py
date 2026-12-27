"""Template parameters that are templates themselves, ``template <template <typename> class Op, typename T>``.

An argument for such a parameter is the bare name of a template ([temp.arg.template]), and the body writes
``Op<T>::combine(a, b)``. Putting the argument's name in place of ``Op``, as for a type parameter, therefore gives
``Max<float>::combine(a, b)``, the code that C++ instantiates. :func:`flatten_template_template_parameters` declares
the parameter as ``typename Op``, so the passes that read template heads meet no template inside one.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

__all__ = ["flatten_template_template_parameters", "template_argument_user_names"]

_NESTED_HEAD = re.compile(r"(?<=[<,])(?P<space>\s*)template\s*<")
_KEYWORD = re.compile(r"\s*(?:class|typename)\b")


def flatten_template_template_parameters(preprocessor: Any, code: str) -> str:
    """``code`` with each template template parameter declared as a type parameter."""
    if _NESTED_HEAD.search(code) is None:
        return code
    masked = preprocessor._mask_comments_and_literals(code)
    edits = []
    position = 0
    for match in _NESTED_HEAD.finditer(masked):
        if match.start() < position:
            continue
        close = preprocessor._find_matching_angle(masked, match.end() - 1)
        keyword = _KEYWORD.match(masked, close + 1) if close is not None else None
        if keyword is not None:
            position = keyword.end()
            edits.append((match.end("space"), position, "typename"))
    return preprocessor._apply_text_replacements(code, edits) if edits else code


def template_argument_user_names(
    preprocessor: Any, code: str, templates: Sequence[Any]
) -> set[str]:
    """Names of the function templates that instantiate one of their parameters, as ``Op<T> op;``.

    No CrossGL generic function can, so the constrained call pass writes an instance for each reached call.
    """
    masked = preprocessor._mask_comments_and_literals(code)
    names = set()
    for template in templates:
        types = [
            re.escape(name)
            for name in template.template_parameters
            if name and name not in template.template_parameter_types
        ]
        if types and re.compile(
            rf"(?<![\w.:])(?:{'|'.join(types)})\s*<(?![<=])"
        ).search(masked, template.body_start, template.span[1]):
            names.add(template.name)
    return names
