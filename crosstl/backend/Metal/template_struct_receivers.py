"""Field types of receivers declared with a concrete struct-template spelling.

The project materializer selects constrained free-function overloads, such as a
``min`` whose ``enable_if_t`` admits only integral arguments, before the struct
pass renames the concrete struct-template spellings of the source. A kernel
instantiated from ``template <typename I> kernel void k(constant P<I>& params)``
therefore still declares ``constant P<uint>& params`` when a call such as
``min(pos + 16u, params.nbytes)`` is resolved, and ``params.nbytes`` has no
type unless the receiver's struct is instantiated for the lookup.

This module records such receivers and types their fields from the primary
template with its arguments bound. Instantiation uses the static-aggregate
evaluator's conservative rule: exactly one primary template, no partial or
explicit specialization of it, and every non-type argument proven. A spelling
outside that rule records nothing, so the lookup stays as unresolved as before.
Declarations inside the skipped spans, which include template bodies whose
arguments may still name template parameters, are not recorded.
"""

from __future__ import annotations

import re
from typing import Sequence

_TEMPLATE_TYPE_HEAD = re.compile(
    r"(?<![\w:.>])(?P<type>(?:::)?[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*)\s*<"
)
_DECLARATOR = re.compile(
    r"(?:\s+(?:const|volatile)\b)*\s*"
    r"(?P<indirection>[*&]+)?\s*"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*"
    r"(?=[;,)=\[{(])"
)


def add_template_struct_receivers(
    preprocessor,
    code: str,
    skip_spans: list[tuple[int, int]],
    template_structs: Sequence,
    receiver_variable_types: dict[str, list[tuple[int, str]]],
    structs_by_name: dict[str, object],
) -> None:
    """Add each concretely spelled struct-template receiver to the two tables.

    ``receiver_variable_types`` gains ``name -> [(offset, "Name<args>&")]``
    entries and ``structs_by_name`` gains the instantiated definition under the
    normalized ``Name<args>`` spelling, the key the field lookup normalizes a
    receiver's type to. Existing entries are kept.
    """
    template_names = {template.name for template in template_structs}
    if not template_names or "<" not in code:
        return
    primaries = {}
    for template in template_structs:
        if preprocessor._template_struct_specialization_arguments(template) is None:
            primaries.setdefault(template.name, template)
    explicit_keys = preprocessor._find_explicit_struct_specialization_keys(
        code, primaries
    )
    masked = preprocessor._mask_comments_and_literals(code)
    instantiated: dict[str, object] = {}
    rejected: set[str] = set()
    for match in _TEMPLATE_TYPE_HEAD.finditer(masked):
        spelled = match.group("type")
        if spelled.rsplit("::", 1)[-1] not in template_names:
            continue
        if preprocessor._containing_span(match.start(), skip_spans) is not None:
            continue
        close = preprocessor._find_matching_angle(masked, match.end() - 1)
        if close is None:
            continue
        declarator = _DECLARATOR.match(masked, close + 1)
        if declarator is None:
            continue
        type_text = preprocessor._normalize_inferred_type(
            code[match.start("type") : close + 1]
        )
        if not type_text or type_text in rejected:
            continue
        if type_text not in structs_by_name and type_text not in instantiated:
            concrete = preprocessor._concrete_template_struct_for_static_evaluation(
                type_text,
                template_structs=template_structs,
                explicit_template_specializations=explicit_keys,
            )
            if concrete is None or not concrete[0].data_member_types:
                rejected.add(type_text)
                continue
            instantiated[type_text] = concrete[0]
        entries = receiver_variable_types.setdefault(declarator.group("name"), [])
        entry = (match.start(), f"{type_text}{declarator.group('indirection') or ''}")
        if entry not in entries:
            entries.append(entry)
            entries.sort(key=lambda item: item[0])
    for type_text in sorted(instantiated):
        structs_by_name.setdefault(type_text, instantiated[type_text])
