"""The built-in type a member of a struct template instance names.

::

    template <typename T> struct result { typedef float type; };
    template <> struct result<uchar> { typedef uchar type; };
    template <typename T> using result_t = typename result<T>::type;

    template <typename T> result_t<T> interpolate(T a, T b, float x);

An instantiation ``interpolate_half`` returns ``result_t<half>``, that is ``result<half>::type``. The explicit
specialization for the arguments decides the member when there is one, and the primary template otherwise
([temp.expl.spec]/1). A struct template with a partial specialization is left alone, because which one applies is
decided elsewhere (partial_struct_specializations.py).
"""

from __future__ import annotations

import re
from types import SimpleNamespace
from typing import Any

__all__ = ["StructMemberTypes"]

_MEMBER_OF_TEMPLATE_ID_RE = re.compile(
    r"(?:::\s*)?(?:[A-Za-z_]\w*\s*::\s*)*(?P<owner>[A-Za-z_]\w*)\s*<(?P<arguments>[^<>()]*(?:<[^<>()]*>[^<>()]*)*)>"
    r"\s*::\s*(?P<member>[A-Za-z_]\w*)"
)


class StructMemberTypes:
    """Member types of the struct templates that ``code`` declares, read on first use."""

    def __init__(self, preprocessor: Any, code: str):
        self._preprocessor = preprocessor
        self._code = code
        self._primaries: dict[str, Any] | None = None
        self._explicit: dict[tuple[str, tuple[str, ...]], Any] = {}

    def _index(self) -> dict[str, Any]:
        if self._primaries is not None:
            return self._primaries
        preprocessor = self._preprocessor
        # `template <> struct Wide<complex<half>>` specializes `Wide` for the `half2` its argument names.
        from .alias_template_types import expand_plain_alias_templates

        self._code = expand_plain_alias_templates(preprocessor, self._code)
        declared: dict[str, list[Any]] = {}
        for template in preprocessor._find_template_structs(self._code):
            if not template.is_forward_declaration:
                declared.setdefault(template.name, []).append(template)
        # One definition per name: a second one is a partial specialization or another namespace's template.
        self._primaries = {
            name: templates[0]
            for name, templates in declared.items()
            if len(templates) == 1
            and preprocessor._template_struct_specialization_arguments(templates[0])
            is None
        }
        definitions = preprocessor._explicit_struct_specialization_definitions(
            self._code, self._primaries
        )
        for key, (header, _keyword, _has_methods) in definitions.items():
            opening = self._code.index("{", header[1])
            closing = preprocessor._find_matching_delimiter(
                self._code, opening, "{", "}"
            )
            self._explicit[key] = SimpleNamespace(
                source=self._code[header[0] : closing + 1], template_parameters=[]
            )
        return self._primaries

    def resolve(self, type_text: str) -> str | None:
        """The built-in type that ``type_text``, ``Owner<arguments>::member``, names, or None."""

        match = _MEMBER_OF_TEMPLATE_ID_RE.fullmatch(type_text.strip())
        if match is None:
            return None
        preprocessor = self._preprocessor
        owner = match.group("owner")
        arguments = [
            argument.strip()
            for argument in preprocessor._split_top_level_commas(
                match.group("arguments")
            )
            if argument.strip()
        ]
        materialized = self._materialized_member(
            owner, arguments, match.group("member")
        )
        if materialized is not None:
            return materialized
        primary = self._index().get(owner)
        if primary is None or len(arguments) != len(primary.template_parameters):
            return None
        key = preprocessor._struct_specialization_comparison_key(owner, arguments)
        return preprocessor._concrete_template_struct_scalar_alias_target(
            self._explicit.get(key, primary),
            (
                {}
                if key in self._explicit
                else dict(zip(primary.template_parameters, arguments))
            ),
            match.group("member"),
        )

    def _materialized_member(
        self, owner: str, arguments: list[str], member: str
    ) -> str | None:
        """``typename Atomic_float::type`` for ``Atomic<float>::type`` once ``Atomic<float>`` has a name of its own.

        Struct materialization renames ``template <> struct Atomic<float>``, so the template-id finds the primary,
        which may not even declare the member.
        """

        preprocessor = self._preprocessor
        key = preprocessor._struct_specialization_comparison_key(owner, arguments)
        concrete = [
            name
            for name, (
                template,
                bound,
            ) in preprocessor._materialized_struct_specializations.items()
            if template == owner
            and preprocessor._struct_specialization_comparison_key(template, bound)
            == key
        ]
        return f"typename {concrete[0]}::{member}" if len(concrete) == 1 else None
