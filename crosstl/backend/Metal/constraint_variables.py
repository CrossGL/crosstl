"""Variable templates that the constraints of member templates name.

``enable_if_t<is_complex_v<T>, bool> = true`` can name a ``constexpr constant bool`` variable template of the source.
Selecting the enabled overload of a member function template needs its definition, and the namespaces visible where
the overload is declared. Both are read from the source once, when a constrained overload is first selected.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator

__all__ = [
    "ConstraintVariables",
    "constraint_variables",
    "variable_template_condition",
]


@dataclass
class ConstraintVariables:
    """The boolean variable templates and the namespace visibility of ``source``."""

    source: str
    found: tuple[Any, Any] | None = None

    def at(self, preprocessor: Any) -> tuple[Any, Any]:
        if self.found is None:
            self.found = (
                preprocessor._find_boolean_variable_templates(self.source),
                preprocessor._metal_namespace_visibility(self.source),
            )
        return self.found


@contextmanager
def constraint_variables(
    preprocessor: Any, source: str | ConstraintVariables
) -> Iterator[None]:
    """Let constrained member overloads name the variable templates of ``source``."""
    previous = preprocessor._constraint_variables
    preprocessor._constraint_variables = (
        ConstraintVariables(source) if isinstance(source, str) else source
    )
    try:
        yield
    finally:
        preprocessor._constraint_variables = previous


def variable_template_condition(
    preprocessor: Any, variables: ConstraintVariables, condition: str, position: int
) -> bool | None:
    """The value of a condition over the source's variable templates (``is_scalar_floating_point_v<half>``)."""
    templates, visibility = variables.at(preprocessor)
    if not templates:
        return None
    try:
        return preprocessor._evaluate_template_constraint(
            condition,
            {},
            boolean_templates=templates,
            namespace_visibility=visibility,
            lookup_position=position,
        )
    except preprocessor._UnrecognizedConstraint:
        return None
