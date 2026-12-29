"""The source of a Metal file for the kernels that were chosen from it.

candle's ``reduce.metal`` writes its 90 kernels with macros, so all of them are plain functions, each with a copy of
its body for eleven sizes of threadgroup memory. The steps that make templates concrete read the whole text many
times. A kernel cannot be called by another function, so the kernels that nobody chose leave the text before them.
"""

from __future__ import annotations

import re

from ..backend.Metal.preprocessor import _metal_entry_stage

__all__ = ["are_plain_functions", "without_other_kernels"]

_WORD = re.compile(r"[A-Za-z_]\w*")


def _plain_functions(preprocessor, source: str):
    templates = preprocessor._find_template_declaration_spans(source)
    return preprocessor._find_non_template_function_definitions(source, templates)


def _is_kernel(preprocessor, header: str) -> bool:
    end = preprocessor._function_parameter_start(header)
    return _metal_entry_stage(preprocessor, header[:end]) == "compute"


def are_plain_functions(preprocessor, source: str, names: set[str]) -> bool:
    """Whether ``names`` are functions of ``source`` outside of templates, which need no instantiation of a kernel."""
    if not names:
        return True
    return names <= {
        definition.name for definition in _plain_functions(preprocessor, source)
    }


def without_other_kernels(preprocessor, source: str, names: set[str]) -> str:
    """``source`` without the kernels outside of templates that are not in ``names``.

    A kernel whose name stands anywhere else stays, for example beside a function of the same name. So do vertex and
    fragment functions, which share their interfaces.
    """
    others = [
        definition
        for definition in _plain_functions(preprocessor, source)
        if definition.is_entry
        and definition.name not in names
        and _is_kernel(
            preprocessor, source[definition.span[0] : definition.body_span[0]]
        )
    ]
    if not others:
        return source
    wanted = {definition.name for definition in others}
    counts = dict.fromkeys(wanted, 0)
    for match in _WORD.finditer(source):
        if match[0] in wanted:
            counts[match[0]] += 1
    return preprocessor._apply_text_replacements(
        source,
        [
            (*definition.span, "")
            for definition in others
            if counts[definition.name] == 1
        ],
    )
