"""Functions that a program reaches through a member function inside a structure.

``get_strided_index`` is called by ``indexer::operator()`` alone here, and a kernel names only the structure::

    struct indexer { constant uint *dims; uint operator()(uint i) const { return get_strided_index(i, dims); } };
    kernel void k(...) { indexer index {dims}; out[i] = in[index(i)]; }

Lowering moves the member function out of the structure, but looks for call sites to rewrite before that, and only in
functions that an entry point reaches. A function reached through the structure would keep its own functor calls.

The body can also call an object whose ``operator()`` an earlier round has lowered already, so a structure that a member
function names counts as calling that function, ``indexer__operator_call``.
"""

from __future__ import annotations

from typing import Any, Mapping

__all__ = ["functions_called_by_structures", "structures_that_call"]


def structures_that_call(
    preprocessor: Any, code: str, function_names: set[str]
) -> dict[str, tuple[set[str], set[str]]]:
    """For each concrete structure with member functions, the functions and the other such structures it names."""

    concrete = preprocessor._find_concrete_struct_definitions(code)
    structs = [
        struct for struct in concrete if struct.methods or struct.template_methods
    ]
    if not structs:
        return {}
    names = {struct.name for struct in structs}
    lowered_calls = {
        struct.name: operator
        for struct in concrete
        if (operator := f"{struct.name}__operator_call") in function_names
    }
    bodies: dict[str, tuple[set[str], set[str]]] = {}
    for struct in structs:
        body = code[struct.body_span[0] : struct.body_span[1]]
        called, named = bodies.setdefault(struct.name, (set(), set()))
        called.update(
            preprocessor._find_function_references(body, function_names, set())
        )
        named.update(preprocessor._find_identifier_references(body, names))
        called.update(
            lowered_calls[name]
            for name in preprocessor._find_identifier_references(
                body, set(lowered_calls)
            )
        )
    return bodies


def functions_called_by_structures(
    preprocessor: Any,
    source: str,
    structures: Mapping[str, tuple[set[str], set[str]]],
    visited: set[str],
) -> set[str]:
    """The functions that the structures ``source`` names call, also through one another; each is visited once."""

    if not structures:
        return set()
    called: set[str] = set()
    pending = list(
        preprocessor._find_identifier_references(source, set(structures) - visited)
    )
    while pending:
        name = pending.pop()
        if name in visited:
            continue
        visited.add(name)
        functions, structs = structures[name]
        called |= functions
        pending.extend(structs - visited)
    return called
