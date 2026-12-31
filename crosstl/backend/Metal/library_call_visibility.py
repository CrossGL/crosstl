"""Calls that mean a Metal library function although the program has a template of that name in a namespace.

::

    namespace lib { template <typename T> enable_if_t<is_floating_point_v<T>, T> min(T a, T b); }
    using namespace metal;
    kernel void k(...) { uint n = min(i, 7u); }

Unqualified lookup finds the names of the enclosing namespaces and of the ones that ``using`` brings in
([basic.lookup.unqual]), so ``lib::min`` is no candidate of this call and ``metal::min`` is. Argument-dependent lookup
adds the namespaces of class arguments ([basic.lookup.argdep]): a function that mentions a structure of ``lib`` may
reach ``lib::min`` that way, and its calls are left to deduction.

An instance of a template is written at the end of the program, where the template's namespace is closed. Its calls are
looked up where the template stands.
"""

from __future__ import annotations

import bisect
import re
from typing import Any, Sequence

from .call_result_types import is_library_name

__all__ = ["LibraryCallVisibility", "found_from_global"]

_IDENTIFIER = re.compile(r"(?:::\s*)?[A-Za-z_]\w*")
_USING_NAME = re.compile(r"\busing\s+(?:::\s*)?(?:\w+\s*::\s*)+(\w+)\s*;")


def found_from_global(preprocessor: Any, source: str, templates: Any) -> bool:
    """Whether ``::name(x)`` may call one of ``templates``, one or a list of that name.

    The global namespace has its own names and the ones that a ``using namespace`` in it brings in ([namespace.qual]).
    """
    found = {
        str(template.namespace or "")
        for template in (templates if isinstance(templates, list) else [templates])
    }
    if "" in found:
        return True
    visibility = preprocessor._metal_namespace_visibility(source)
    return any(
        not directive.declaration_namespace
        and directive.scope_start == 0
        and directive.target in found
        for directive in visibility.using_namespace_directives
    )


class LibraryCallVisibility:
    """Which unqualified calls of ``source`` can't mean the ``templates`` of the program."""

    def __init__(self, preprocessor: Any, source: str, templates: Sequence[Any]):
        self.preprocessor = preprocessor
        self.source = source
        namespaces: dict[str, set[str]] = {}
        for template in templates:
            if is_library_name(template.name):
                namespaces.setdefault(template.name, set()).add(
                    str(template.namespace or "")
                )
        self.namespaces = {
            name: found for name, found in namespaces.items() if "" not in found
        }
        self._functions: list[Any] | None = None

    def means_library(self, name: str, position: int) -> bool:
        """Whether the unqualified call of ``name`` at ``position`` finds no template of the program."""
        if name not in self.namespaces:
            return False
        self._prepare()
        function = self._function_at(position)
        if function is None:
            return False
        if function.span not in self._mentioned:
            text = self.source[slice(*function.span)]
            self._mentioned[function.span] = _mentioned_names(text)
        home = self.preprocessor._materialized_function_namespaces.get(
            function.name, ""
        )
        return self._is_hidden(name, home, position, self._mentioned[function.span])

    def means_library_in(self, name: str, template: Any) -> bool:
        """Whether an unqualified call of ``name`` in the body of ``template`` finds no template of the program."""
        if name not in self.namespaces:
            return False
        self._prepare()
        mentioned = _mentioned_names(template.source)
        return self._is_hidden(
            name, str(template.namespace or ""), len(self.source) - 1, mentioned
        )

    def _is_hidden(
        self, name: str, home: str, position: int, mentioned: set[str]
    ) -> bool:
        if name in self._used_names:
            return False
        enclosing = self.preprocessor._metal_enclosing_namespaces(home)
        return all(
            namespace not in enclosing
            and mentioned.isdisjoint(self._classes.get(namespace, ()))
            and not self.preprocessor._metal_namespace_declaration_visible(
                namespace, None, position, self._visibility
            )
            for namespace in self.namespaces[name]
        )

    def _prepare(self) -> None:
        if self._functions is not None:
            return
        pre, source = self.preprocessor, self.source
        self._used_names = set(_USING_NAME.findall(source))
        self._visibility = pre._metal_namespace_visibility(source)
        self._functions = sorted(
            pre._find_non_template_function_definitions(
                source, pre._find_template_declaration_spans(source)
            ),
            key=lambda function: function.span,
        )
        self._starts = [function.span[0] for function in self._functions]
        self._mentioned: dict[tuple[int, int], set[str]] = {}
        self._classes: dict[str, set[str]] = {}
        structures = [
            (pre._struct_namespace(struct), struct.name)
            for struct in pre._find_concrete_struct_definitions(source)
        ]
        structures += [
            (struct.namespace, struct.name)
            for struct in pre._find_template_structs(source)
        ]
        for namespace, name in structures:
            # The names of instances are written without the namespace, where the source needs ``lib::pair``.
            instance = name in pre._materialized_struct_specializations
            self._classes.setdefault(str(namespace or ""), set()).add(
                name if instance else f"::{name}"
            )

    def _function_at(self, position: int) -> Any | None:
        index = bisect.bisect_right(self._starts, position) - 1
        if index < 0 or position >= self._functions[index].span[1]:
            return None
        return self._functions[index]


def _mentioned_names(text: str) -> set[str]:
    """The identifiers in ``text``, those after a qualifier with the ``::`` in front."""
    return {"".join(name.split()) for name in _IDENTIFIER.findall(text)}
