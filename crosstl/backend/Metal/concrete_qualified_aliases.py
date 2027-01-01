"""Resolve substituted dependent member types of materialized structs in concrete code.

A function template argument that names a dependent member type, for example
``twiddle<scalar_T>`` with a local ``using scalar_T = typename IOTraits<in_T,
out_T>::scalar_T;``, is substituted before ``IOTraits<float2, float2>`` is
materialized.  The materialized function body then still spells
``typename IOTraits_float2_float2::scalar_T`` although the struct is concrete
and its alias names a concrete type.  The Metal parser accepts that spelling
in a declaration but not as a functional cast such as
``typename IOTraits_float2_float2::scalar_T(0)``, and no later stage resolves
it.  The owner may also be a local alias of the concrete struct, as in
``using kernel_t = Kern_half; threadgroup typename kernel_t::acc_type buf[4];``,
whose member type the importer otherwise reports as undeclared.

:func:`resolve_concrete_qualified_type_aliases` rewrites such a name outside
template declarations to the alias target: once the owner is a concrete
specialization the member is no longer dependent ([temp.res]).  Only names
that keep the ``typename`` disambiguator are rewritten, since that keyword
marks a substituted dependent spelling; a plain ``Owner::alias`` is valid
concrete code and keeps its spelling.  A name is rewritten only when its owner,
directly or through the type aliases visible at the name, is a concrete struct
and the member alias resolves in that struct's scope; anything else is left for
the existing diagnostics.

:func:`resolve_instance_qualified_type_aliases` does the same while the owner is still written as an instance of its
template, ``typename Max<float>::pair_t``. A call such as ``scan(op, x)`` of an ``x`` of that type has to see that it
is a ``Pair<float, float>`` before it can choose the overload for pairs. A template with a specialization for these
arguments, or with a partial one, is left alone.

:func:`resolve_member_type_names` does both, reads the member types of explicit specializations, and writes the type
that ``conditional_t<true, uint, T>`` selects.
"""

from __future__ import annotations

import re
from typing import Any

from .alias_template_types import AliasTemplateTypes
from .conditional_types import fold_concrete_conditional_types
from .explicit_specialization_aliases import resolve_explicit_specialization_aliases

_TYPENAME_QUALIFIED_RE = re.compile(
    r"(?<![A-Za-z0-9_:])typename\s+(?P<owner>(?:::)?[A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)*)"
    r"\s*::\s*(?P<member>[A-Za-z_]\w*)(?![\w:<])"
)
_TYPENAME_INSTANCE_RE = re.compile(
    r"(?<![A-Za-z0-9_:])typename\s+(?:::)?(?P<owner>[A-Za-z_]\w*)\s*<"
)
_EXPLICIT_RE = re.compile(r"\btemplate\s*<\s*>\s*\Z")
_MEMBER_RE = re.compile(r"\s*::\s*(?P<member>[A-Za-z_]\w*)(?![\w<]|\s*::)")


def resolve_member_type_names(preprocessor: Any, code: str) -> str:
    """``code`` with ``typename Owner::alias`` as the type it names, of a structure or an instance of a template."""
    resolved = resolve_explicit_specialization_aliases(preprocessor, code)
    resolved = resolve_instance_qualified_type_aliases(preprocessor, resolved)
    resolved = resolve_concrete_qualified_type_aliases(preprocessor, resolved)
    if resolved == code:
        return code
    resolved = fold_concrete_conditional_types(preprocessor, resolved)
    return AliasTemplateTypes(preprocessor, resolved).expand(resolved)


def resolve_instance_qualified_type_aliases(preprocessor: Any, code: str) -> str:
    """``code`` with ``typename Owner<arguments>::alias`` replaced by the type outside template declarations."""
    if "typename" not in code:
        return code
    matches = list(_TYPENAME_INSTANCE_RE.finditer(code))
    if not matches:
        return code
    ignored = sorted(
        [
            *preprocessor._find_template_declaration_spans(code),
            *preprocessor._find_comment_and_literal_spans(code),
        ]
    )
    owners: dict[str, list] = {}
    for template in preprocessor._find_template_structs(code):
        if not template.is_forward_declaration:
            owners.setdefault(template.name, []).append(template)
    replacements: list[tuple[int, int, str]] = []
    # The spelling of an owner and its specializations belong to this source.
    specializations = {}
    key = preprocessor._struct_specialization_comparison_key
    for match in matches:
        owner = match.group("owner")
        templates = owners.get(owner, [])
        if (
            len(templates) != 1
            or preprocessor._containing_span(match.start(), ignored) is not None
        ):
            continue
        close = preprocessor._find_matching_angle(code, match.end() - 1)
        member = None if close is None else _MEMBER_RE.match(code, close + 1)
        if member is None:
            continue
        arguments = preprocessor._split_top_level_commas(code[match.end() : close])
        if owner not in specializations:
            specializations[owner] = _specialization_keys(preprocessor, code, owner)
        keys = specializations[owner]
        if keys is None or (keys and key(owner, arguments) in keys):
            continue
        target = _instance_alias_target(
            preprocessor, templates[0], arguments, member.group("member")
        )
        if target is not None:
            replacements.append((match.start(), member.end(), target))
    if not replacements:
        return code
    return preprocessor._apply_text_replacements(code, replacements)


def _specialization_keys(preprocessor, code, owner):
    """Explicit specializations in this source, or None if any arguments could match a partial declaration."""
    keys = set()
    for match in re.finditer(rf"\b(?:struct|class)\s+{owner}\s*<", code):
        close = preprocessor._find_matching_angle(code, match.end() - 1)
        declared = code[max(0, match.start() - 80) : match.start()]
        if close is None or not _EXPLICIT_RE.search(declared):
            return None
        arguments = preprocessor._split_top_level_commas(code[match.end() : close])
        keys.add(preprocessor._struct_specialization_comparison_key(owner, arguments))
    return keys


def _instance_alias_target(preprocessor, template, arguments, member):
    """The type that ``member`` names in the instance of ``template``, or ``None`` when it is not a plain alias."""
    if template.variadic_template_parameters:
        return None
    arguments = (
        preprocessor._template_arguments_with_resolved_defaults(template, arguments)
        or arguments
    )
    if len(arguments) != len(template.template_parameters):
        return None
    opening = template.source.find("{")
    closing = preprocessor._find_matching_brace(template.source, opening)
    if opening < 0 or closing is None:
        return None
    aliases = preprocessor._collect_struct_scope_type_aliases(
        template.source[opening + 1 : closing - 1]
    )
    if member not in aliases:
        return None
    names = dict(zip(template.template_parameters, arguments))
    target = member
    for _step in range(len(aliases) + 1):
        expanded = preprocessor._replace_identifiers(target, aliases)
        if expanded == target:
            break
        target = expanded
    else:
        return None
    target = preprocessor._replace_identifiers(target, names)
    return preprocessor._normalize_template_argument_text(target)


def resolve_concrete_qualified_type_aliases(preprocessor: Any, code: str) -> str:
    """Return ``code`` with ``typename Owner::alias`` resolved for concrete owners."""
    if "typename" not in code:
        return code
    matches = list(_TYPENAME_QUALIFIED_RE.finditer(code))
    if not matches:
        return code
    structs = [
        struct
        for struct in preprocessor._find_concrete_struct_definitions(code)
        if any(
            alias not in struct.type_alias_templates for alias in struct.type_aliases
        )
    ]
    if not structs:
        return code
    owner_names = {struct.name for struct in structs} | {
        struct.qualified_name for struct in structs if struct.qualified_name
    }
    template_spans = preprocessor._find_template_declaration_spans(code)
    ignored = sorted(
        [*template_spans, *preprocessor._find_comment_and_literal_spans(code)]
    )
    local_aliases: dict | None = None
    replacements: list[tuple[int, int, str]] = []
    for match in matches:
        if preprocessor._containing_span(match.start(), ignored) is not None:
            continue
        owner = re.sub(r"\s+", "", match.group("owner")).lstrip(":")
        if owner not in owner_names:
            if local_aliases is None:
                local_aliases = preprocessor._collect_local_type_alias_bindings(
                    code, [(0, len(code))], skip_spans=template_spans
                )
            owner = re.sub(
                r"^typename\s+",
                "",
                preprocessor._resolve_type_aliases_at(
                    owner, local_aliases, match.start()
                ),
            ).lstrip(":")
            if owner not in owner_names:
                continue
        qualified = f"typename {owner}::{match.group('member')}"
        resolved = preprocessor._canonicalize_qualified_struct_type_aliases(
            qualified, structs
        )
        resolved = preprocessor._normalize_template_argument_text(resolved)
        if resolved != qualified and not resolved.startswith("typename"):
            replacements.append((match.start(), match.end(), resolved))
    if not replacements:
        return code
    return preprocessor._apply_text_replacements(code, replacements)
