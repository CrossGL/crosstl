"""Views of the variable, buffer element and struct field types visible at a source position."""

import re
from bisect import bisect_right
from typing import Dict, List, Optional, Tuple

from .lazy_type_views import LazyTypeView
from .support import (
    _declaration_position,
    _DeclaredTypeT,
    _MetalAddressableValueType,
    _MetalPositionedBufferTypes,
    _MetalStructDefinition,
)

_DECLARATION_BOUNDARY = re.compile(r"[;{}]")
# The text before the brace of a scope whose names code outside it can see through a directive or a member lookup.
_OPEN_SCOPE_HEAD = re.compile(r"\b(?:namespace|struct|class|union|enum)\b[^;{}()]*\Z")


def _same_declaration(code: str, first: int, second: int) -> bool:
    """Whether the positions ``first < second`` both belong to one declaration of ``code``.

    The scanners record ``threadgroup T sums[32]`` at its qualifier or at its type, and a parameter at its type or at
    the start of the function body, just after the ``{``.
    """
    return (
        code[second - 1] not in ";}"
        and _DECLARATION_BOUNDARY.search(code, first, second - 1) is None
    )


class MetalVariableTypeViewMixin:
    """Members of ``MetalPreprocessor``: views of declared types at a source position."""

    def _resolve_declared_type_at(
        self,
        declarations: Dict[str, List[Tuple[int, _DeclaredTypeT]]],
        name: str,
        position: int,
    ) -> Optional[_DeclaredTypeT]:
        binding = self._resolve_binding_at(declarations, name, position)
        return None if binding is None else binding[1]

    def _resolve_binding_at(
        self,
        declarations: Dict[str, List[Tuple[int, _DeclaredTypeT]]],
        name: str,
        position: int,
    ) -> Optional[Tuple[int, _DeclaredTypeT]]:
        # Resolve the nearest preceding binding whose recorded scope is active.
        # A later declaration cannot type an earlier use;
        # accepting it can leak a same-named parameter from another function
        # into template deduction. Deterministic regardless of hash seed.
        entries = declarations.get(name)
        if not entries:
            return None
        # Every declaration list is position-ordered, so the candidates are the
        # prefix up to ``position``; scanning it backwards stops at the nearest
        # active binding instead of visiting every earlier declaration of a
        # name that recurs in each function of a large translation unit.
        for index in range(
            bisect_right(entries, position, key=_declaration_position) - 1, -1, -1
        ):
            declared_type = entries[index][1]
            if (
                isinstance(declared_type, _MetalAddressableValueType)
                and declared_type.scope is not None
                and not declared_type.scope[0] <= position < declared_type.scope[1]
            ):
                continue
            return entries[index]
        return None

    def _flatten_types_at(
        self,
        declarations: Dict[str, List[Tuple[int, _DeclaredTypeT]]],
        position: int,
    ) -> Dict[str, _DeclaredTypeT]:
        # Flatten a position-ordered declaration map to a name -> type view valid
        # at `position` (nearest preceding declaration wins per name).
        flattened: Dict[str, _DeclaredTypeT] = {}
        for name in declarations:
            resolved = self._flatten_type_at(declarations, name, position)
            if resolved is not None:
                flattened[name] = resolved
        return flattened

    def _flatten_type_at(
        self,
        declarations: Dict[str, List[Tuple[int, _DeclaredTypeT]]],
        name: str,
        position: int,
    ) -> Optional[_DeclaredTypeT]:
        # The value `_flatten_types_at` records for `name`, or None when it records none.
        resolved = self._resolve_declared_type_at(declarations, name, position)
        if isinstance(resolved, _MetalAddressableValueType) and (
            resolved.scope is None
            or not resolved.scope[0] <= position < resolved.scope[1]
        ):
            resolved = str(resolved)
        return resolved

    def _lazy_flattened_types_at(
        self,
        declarations: Dict[str, List[Tuple[int, _DeclaredTypeT]]],
        position: int,
        rival: Optional[Dict[str, List[Tuple[int, _DeclaredTypeT]]]] = None,
        code: str = "",
    ) -> Dict[str, _DeclaredTypeT]:
        # `_flatten_types_at(declarations, position)`, resolving each name when it is
        # looked up. `declarations` must not change while the view is in use. A name that
        # `rival` declares nearer to `position` in `code` is another variable and has no
        # entry: `float v` of one function hides the parameter `device ulong* v` of one
        # before it.
        def entry(name):
            if rival is not None and name in rival:
                nearer = self._resolve_binding_at(rival, name, position)
                own = self._resolve_binding_at(declarations, name, position)
                if (
                    nearer is not None
                    and own is not None
                    and nearer[0] > own[0]
                    and not _same_declaration(code, own[0], nearer[0])
                ):
                    return None
            resolved = self._flatten_type_at(declarations, name, position)
            if resolved is None or self._declared_in_another_body(
                declarations, name, position, code
            ):
                return None
            return name, resolved

        return LazyTypeView(declarations, entry)

    def _declared_in_another_body(
        self,
        declarations: Dict[str, List[Tuple[int, _DeclaredTypeT]]],
        name: str,
        position: int,
        code: str,
    ) -> bool:
        # Whether the nearest declaration of `name` is in a function body or block that ended before `position`. A
        # parameter whose own type no scanner could read has no entry, and must not take the type of that one.
        binding = self._resolve_binding_at(declarations, name, position)
        if not code or binding is None:
            return False
        scopes = self._find_lexical_brace_scopes(code)
        start, end = self._innermost_lexical_scope(scopes, binding[0], len(code))
        if start == 0 or start <= position <= end:
            return False
        head = _DECLARATION_BOUNDARY.split(code[max(0, start - 400) : start - 1])[-1]
        return _OPEN_SCOPE_HEAD.search(head) is None

    def _lazy_variable_type_views_at(
        self,
        code: str,
        buffer_element_types: _MetalPositionedBufferTypes,
        local_variable_types: Dict[str, List[Tuple[int, str]]],
        position: int,
    ) -> Tuple[Dict[str, object], Dict[str, str]]:
        # The views of the subscriptable names and of the plain variables visible at `position`.
        return (
            self._lazy_flattened_types_at(
                buffer_element_types, position, local_variable_types, code
            ),
            self._lazy_flattened_types_at(
                local_variable_types, position, buffer_element_types, code
            ),
        )

    def _struct_field_types_at(
        self,
        variable_types: Optional[Dict[str, List[Tuple[int, str]]]],
        structs_by_name: Optional[Dict[str, _MetalStructDefinition]],
        position: int,
    ) -> Dict[str, Dict[str, str]]:
        # Build a call-site view of each struct carrier's field types. Pointer
        # carriers use an `obj->` key; objects and references use `obj`, allowing
        # member inference to require the matching access operator. Multi-level
        # indirection is intentionally excluded.
        if not variable_types or not structs_by_name:
            return {}
        field_types: Dict[str, Dict[str, str]] = {}
        for name in variable_types:
            found = self._struct_field_type_entry_at(
                variable_types, structs_by_name, name, position
            )
            if found is not None:
                field_types[found[0]] = found[1]
        return field_types

    def _struct_field_type_entry_at(
        self,
        variable_types: Dict[str, List[Tuple[int, str]]],
        structs_by_name: Dict[str, _MetalStructDefinition],
        name: str,
        position: int,
    ) -> Optional[Tuple[str, Dict[str, str]]]:
        # The `(access key, field types)` entry `_struct_field_types_at` records for
        # `name`, or None when it records none.
        struct_type = self._resolve_declared_type_at(variable_types, name, position)
        if struct_type is None:
            return None
        indirection_match = re.search(r"(?P<indirection>[*&]+)\s*$", struct_type)
        indirection = (
            indirection_match.group("indirection")
            if indirection_match is not None
            else ""
        )
        if indirection not in {"", "*", "&"}:
            return None
        base_type = (
            struct_type[: indirection_match.start()].strip()
            if indirection_match is not None
            else struct_type
        )
        struct = structs_by_name.get(self._normalize_inferred_type(base_type))
        if struct is None or not struct.data_member_types:
            return None
        access_key = f"{name}->" if indirection == "*" else name
        return access_key, {
            member: self._canonicalize_struct_scoped_type(
                declared_type, struct, structs_by_name
            )
            for member, declared_type in struct.data_member_types.items()
        }

    def _lazy_struct_field_types_at(
        self,
        variable_types: Optional[Dict[str, List[Tuple[int, str]]]],
        structs_by_name: Optional[Dict[str, _MetalStructDefinition]],
        position: int,
    ) -> Dict[str, Dict[str, str]]:
        # `_struct_field_types_at(variable_types, structs_by_name, position)`, resolving
        # each access key when it is looked up. `variable_types` must not change while
        # the view is in use.
        if not variable_types or not structs_by_name:
            return {}

        def entry(name):
            return self._struct_field_type_entry_at(
                variable_types, structs_by_name, name, position
            )

        def name_of(key):
            if isinstance(key, str) and key.endswith("->"):
                return key[:-2]
            return key

        return LazyTypeView(variable_types, entry, name_of)

    # ------------------------------------------------------------------ #
    # Conservative call-argument type inference (template member methods). #
    # ------------------------------------------------------------------ #
    # The rules below NEVER guess: each returns None for any expression shape it
    # does not recognize, and the caller turns a single un-inferable argument
    # into a clean translation failure rather than emitting a dangling call.
