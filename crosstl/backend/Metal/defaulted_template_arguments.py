"""Canonical argument lists for class-template specializations with defaulted parameters.

A template-id names the specialization of its argument list completed with the defaulted template arguments
([temp.arg.general]/9, [temp.type]/1), so ``Cell<float>`` and ``Cell<float, void>`` denote one type when the second
parameter defaults to ``void``. The importer names and materializes one record per argument list, so it must reduce
every spelling of a specialization to one canonical list first. Otherwise the two spellings become two records and
pointers that the source treats as one type no longer convert.

The canonical list is the shortest prefix of the written list whose completion equals the completion of the written
list. A spelling that omits its defaults is already canonical, so ordinary uses keep their names.

Partial specializations are selected on the completed list and already use it as their key, so this module covers
only the primary template.
"""

from __future__ import annotations

from functools import cached_property
from typing import Any


def primary_template_structs_by_name(preprocessor: Any, source: str) -> dict[str, Any]:
    """The primary struct templates of ``source`` by qualified and, where unique, unqualified name.

    Template argument deduction reads a template's defaults from this table when an argument type spells a
    defaulted argument that the parameter type omits: ``Tile<T, M, N>`` deduces from
    ``Tile<float, 1, 1, Frag<float, 8, 8>>`` when the fourth argument equals the default ``Frag<T, 8, 8>`` completed
    with the deduced ``T`` ([temp.deduct.type]/9, [temp.arg.general]/9). Of two declarations of one name, the one
    that declares more defaults wins, as in the explicit-call deduction table.
    """
    by_name: dict[str, Any] = {}
    for declaration in preprocessor._find_template_structs(source):
        if (
            preprocessor._template_struct_specialization_arguments(declaration)
            is not None
        ):
            continue
        name = (
            f"{declaration.namespace}::{declaration.name}"
            if declaration.namespace
            else declaration.name
        )
        current = by_name.get(name)
        if current is None or (
            len(declaration.template_parameter_defaults),
            len(declaration.template_parameters),
        ) > (
            len(current.template_parameter_defaults),
            len(current.template_parameters),
        ):
            by_name[name] = declaration
    unqualified: dict[str, list[Any]] = {}
    for declaration in by_name.values():
        unqualified.setdefault(declaration.name, []).append(declaration)
    for name, declarations in sorted(unqualified.items()):
        if len(declarations) == 1:
            by_name.setdefault(name, declarations[0])
    return by_name


def canonical_struct_template_arguments(
    spellings: StructArgumentSpellings,
    template: Any,
    template_arguments: list[str],
    discovered_structs: Any = None,
    alias_types: Any = None,
) -> list[str]:
    """The canonical argument list of the primary-template specialization ``template<template_arguments>``.

    Returns ``template_arguments`` unchanged when its completion cannot be resolved, so an unresolvable default never
    merges two lists. ``discovered_structs`` are the specializations the caller's scan has named but not materialized.
    ``alias_types`` spells references to alias templates as the types they denote, so that ``Pair<half>``,
    ``Pair<half, accum_t<half>>`` and ``Pair<half, float>`` are one type when ``accum_t<half>`` is ``float``.
    """
    preprocessor = spellings.preprocessor

    def complete(arguments: list[str]) -> list[str] | None:
        completed = preprocessor._template_arguments_with_resolved_defaults(
            template, arguments
        )
        if completed is None:
            return None
        if alias_types is not None:
            completed = [alias_types.expand(argument) for argument in completed]
        if discovered_structs:
            completed = [
                preprocessor._replace_discovered_struct_template_references(
                    argument, discovered_structs
                )
                for argument in completed
            ]
        return preprocessor._canonical_materialized_struct_arguments(
            completed, spellings.materialized_names
        )

    if alias_types is not None:
        template_arguments = [alias_types.expand(part) for part in template_arguments]
    completed = complete(list(template_arguments))
    if completed is None:
        return list(template_arguments)
    canonical = list(template_arguments)
    while canonical:
        shorter = canonical[:-1]
        if complete(shorter) != completed:
            break
        canonical = shorter
    return canonical


class StructArgumentSpellings:
    """Keep one concrete name for a primary template reached through a scalar typedef.

    A later pass can expose a helper taking Box<half>* after the kernel already
    materialized Box<Alias>*. Keep the first spelling and use only unambiguous
    file-scope aliases. Local aliases are resolved at their own use sites.
    """

    def __init__(self, preprocessor, aliases, concrete_structs):
        self.preprocessor = preprocessor
        self.aliases = {
            name: bindings[0]
            for name, bindings in aliases.items()
            if len(bindings) == 1
            and bindings[0].scope_start == 0
            and bindings[0].target in preprocessor._METAL_SCALAR_VECTOR_TYPES
        }
        self.spellings = {}
        if self.aliases:
            for name, (
                source,
                arguments,
            ) in preprocessor._materialized_struct_specializations.items():
                if name in concrete_structs:
                    key = self._key(source, arguments)
                    self.spellings.setdefault(key, arguments)

    @cached_property
    def materialized_names(self):
        # The outer materialization loop adds concrete names between scans.
        # Only this index is fixed within a scan. Newly discovered references
        # and aliases are still resolved at each use.
        return {
            self.preprocessor._template_specialization_key(
                source, list(arguments)
            ): name
            for name, (
                source,
                arguments,
            ) in self.preprocessor._materialized_struct_specializations.items()
        }

    def _key(self, name, arguments):
        return name, tuple(
            self.aliases[arg].target if arg in self.aliases else arg
            for arg in arguments
        )

    def preferred(self, template, arguments, position):
        if not self.aliases or template.template_parameter_types:
            return arguments
        if any(
            arg in self.aliases and self.aliases[arg].declaration_position > position
            for arg in arguments
        ):
            return arguments
        key = self._key(template.name, arguments)
        return list(self.spellings.setdefault(key, tuple(arguments)))
