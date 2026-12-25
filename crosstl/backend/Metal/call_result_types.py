"""Type calls to source functions whose every declaration states one return type.

Constrained overload resolution needs the type of each call argument. A call
``helper(i, v)`` to a function declared in the translation unit has the return
type of the overload that overload resolution selects ([over.match]). When every
declaration of that name, template or not and in every namespace, states the same
concrete, non-dependent return type, that type is the call's type whichever
overload is selected, so it is known without resolving the call.

When every declaration of the name is a template that returns its template
parameter at the same position, as in ``template <typename T> T load(device const
void* p)``, a call that spells that argument, ``load<float>(p)``, has it as its
type ([temp.arg.explicit]).

A name with one declaration, a template, has the return type its call deduces
(deduced_call_results.py).

Other names are refused, and the call stays untyped, when any declaration has an
otherwise dependent (after substituting explicit template arguments), deduced
(``auto``/``decltype``), reference, pointer or ``void`` return type; when two
declarations disagree; when a declaration the definition scan does not account
for exists (a prototype or an explicit instantiation); and when the
name is also a Metal standard library function, whose overloads are not in the
source. Member functions are not candidates: calls are typed only in free
function bodies, where unqualified lookup does not find members, and a qualified
callee must be qualified by source namespaces only.
"""

from __future__ import annotations

import functools
import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Callable, Iterator, Mapping, Sequence

from .alias_template_types import (
    expand_alias_template_types,
    find_alias_templates,
    fold_expression_decltypes,
)
from .deduced_call_results import (
    deduced_call_result,
    known_value_type,
    returns_dependent_value,
)
from .first_argument_results import returns_first_argument_type
from .library_call_result_types import (
    LIBRARY_TYPED_FUNCTIONS,
    library_call_result_type,
)
from .struct_member_types import StructMemberTypes

if TYPE_CHECKING:
    from .preprocessing.support import _MetalTemplateFunction

__all__ = [
    "CallResultScope",
    "CallResultTypes",
    "collect_call_result_types",
    "infer_call_result_type",
    "metal_library_function_names",
]

_IDENTIFIER_RE = re.compile(r"[A-Za-z_]\w*")
_CALLEE_RE = re.compile(
    r"(?P<callee>(?:::\s*)?[A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)*)\s*(?=[<(])"
)

# Metal Shading Language Specification functions that the importer's intrinsic
# tables do not list (integer functions, section 6.4; synchronization, 6.9;
# geometric, 6.6; reinterpretation, 2.19) and families named by prefix.
_EXTRA_LIBRARY_FUNCTIONS = frozenset(
    {
        "abs_diff",
        "addsat",
        "as_type",
        "hadd",
        "mad24",
        "madhi",
        "madsat",
        "mul24",
        "mulhi",
        "refract",
        "rhadd",
        "rotate",
        "simdgroup_barrier",
        "subsat",
        "threadgroup_barrier",
    }
)
_LIBRARY_PREFIXES = ("atomic_", "pack_", "quad_", "simd_", "unpack_")


@functools.lru_cache(maxsize=1)
def metal_library_function_names() -> frozenset[str]:
    """Unqualified names of Metal standard library functions."""
    # Imported lazily: the converter module imports the preprocessor.
    from .MetalCrossGLCodeGen import MetalToCrossGLConverter
    from .namespaced_functions import METAL_LIBRARY_MATH_FUNCTIONS

    names = set(METAL_LIBRARY_MATH_FUNCTIONS) | _EXTRA_LIBRARY_FUNCTIONS
    for table in (
        MetalToCrossGLConverter.metal_math_intrinsics,
        MetalToCrossGLConverter.metal_bit_intrinsics,
        MetalToCrossGLConverter.metal_wave_intrinsics,
        MetalToCrossGLConverter.metal_atomic_intrinsics,
    ):
        names.update(table)
    return frozenset(names)


def _is_library_name(name: str) -> bool:
    return name in metal_library_function_names() or name.startswith(_LIBRARY_PREFIXES)


@dataclass(frozen=True)
class CallResultTypes:
    """Return types by unqualified function name, the source namespaces, and the library names the source declares."""

    types: Mapping[str, str]
    namespaces: frozenset[str]
    # Names of LIBRARY_TYPED_FUNCTIONS that a free function, template or prototype of the source also declares.
    declared_library_names: frozenset[str] = frozenset()
    # Complete free-template overload sets whose return types can be bound by explicit arguments.
    templates: Mapping[str, tuple[_MetalTemplateFunction, ...]] = field(
        default_factory=dict
    )
    # Position of the template parameter that every declaration of the name returns.
    result_parameters: Mapping[str, int] = field(default_factory=dict)
    # Names whose every declaration returns the type of its first argument (first_argument_results.py).
    first_argument_names: frozenset[str] = frozenset()
    # The only declaration of a name, a template whose result its call deduces (deduced_call_results.py).
    sole_templates: Mapping[str, object] = field(default_factory=dict)
    # Writes the source's alias templates in a type as the types they name.
    expand_aliases: Callable[[str], str] = str


EMPTY_CALL_RESULT_TYPES = CallResultTypes(types={}, namespaces=frozenset())


def _declared_return_type(
    preprocessor, name: str, source: str, template_parameters: Sequence[str]
) -> str | None:
    # The materialized-helper rule already extracts one concrete, non-dependent
    # value return type from a declaration header; an empty substitution keeps
    # every template parameter unbound, so a dependent spelling is refused.
    declaration = SimpleNamespace(
        name=name, source=source, template_parameters=list(template_parameters)
    )
    declared = preprocessor._materialized_template_function_return_type(declaration, {})
    if declared is None and not template_parameters and "enable_if" in source:
        # A materialized instantiation keeps its return-type enabler until the end of preprocessing; once its
        # traits fold it names one type (return_type_enablers.py). An enabler that does not fold stays untyped.
        from .return_type_enablers import fold_concrete_enablers

        try:
            folded = fold_concrete_enablers(
                preprocessor, preprocessor._fold_concrete_type_trait_values(source)
            )
        except ValueError:
            return None
        if folded != source:
            declaration.source = folded
            declared = preprocessor._materialized_template_function_return_type(
                declaration, {}
            )
    if declared is None and not template_parameters and "decltype" in source:
        # A dependent result type leaves a decltype of built-in operands in each instantiation
        # (dependent_result_templates.py) until preprocessing folds it.
        folded = fold_expression_decltypes(preprocessor, source)
        if folded != source:
            declaration.source = folded
            declared = preprocessor._materialized_template_function_return_type(
                declaration, {}
            )
    return declared


def _returned_template_parameter(preprocessor, template) -> int | None:
    """The position of the template parameter that ``template`` returns by value, or None."""
    probe = "CrossTLResultArgument"
    for position, parameter in enumerate(template.template_parameters):
        if not parameter or parameter in template.variadic_template_parameters:
            return None
        result = preprocessor._materialized_template_function_return_type(
            template, {parameter: probe}
        )
        if result == probe:
            return position
    return None


def _definition_header_start(definition, namespace_spans) -> int:
    # A declaration scan stops at the previous `;` or `}`, so the first
    # definition in a namespace starts after the namespace's opening brace.
    start = definition.span[0]
    for namespace_start, namespace_end, _name in namespace_spans:
        if namespace_start <= definition.body_span[0] < namespace_end:
            start = max(start, namespace_start)
    return start


def collect_call_result_types(preprocessor, code: str) -> CallResultTypes:
    """Index the agreed return type of every free function declared in ``code``."""
    templates = preprocessor._find_template_functions(code)
    aggregate_spans = sorted(
        [struct.span for struct in preprocessor._find_concrete_struct_definitions(code)]
        + [struct.span for struct in preprocessor._find_template_structs(code)]
    )
    template_spans = preprocessor._find_template_declaration_spans(code)
    definitions = preprocessor._find_non_template_function_definitions(
        code, template_spans
    )
    namespace_visibility = preprocessor._metal_namespace_visibility(code)
    namespace_spans = list(namespace_visibility.namespace_spans)

    # An int is the position of the template parameter the declaration returns.
    declared: dict[str, list[str | int | None]] = {}
    first_argument_results: dict[str, bool] = {}
    dependent_templates: dict[str, object] = {}
    template_bodies: list[tuple[int, int]] = []
    template_groups: dict[str, list[_MetalTemplateFunction]] = {}
    member_template_names = set()

    @functools.lru_cache(maxsize=None)
    def expand_aliases(text: str) -> str:
        return expand_alias_template_types(
            preprocessor, text, alias_templates(), member_types=member_types
        )

    @functools.lru_cache(maxsize=None)
    def alias_templates():
        return find_alias_templates(preprocessor, code)

    member_types = StructMemberTypes(preprocessor, code)
    for template in templates:
        template_bodies.append((template.body_start, template.span[1]))
        if preprocessor._containing_span(template.span[0], aggregate_spans):
            member_template_names.add(template.name)
            continue
        template_groups.setdefault(template.name, []).append(template)
        template_result: str | int | None = _declared_return_type(
            preprocessor,
            template.name,
            template.source,
            template.template_parameters,
        )
        if template_result is None:
            template_result = _returned_template_parameter(preprocessor, template)
            if returns_dependent_value(preprocessor, template):
                dependent_templates[template.name] = template
        declared.setdefault(template.name, []).append(template_result)
        first_argument_results[template.name] = first_argument_results.get(
            template.name, True
        ) and returns_first_argument_type(preprocessor, template)
    for definition in definitions:
        start = _definition_header_start(definition, namespace_spans)
        header = code[start : definition.body_span[0] - 1]
        return_type = _declared_return_type(
            preprocessor, definition.name, header + "{}", ()
        )
        if return_type is None and "<" in header:
            # A materialized instantiation can name its type through an alias template (alias_template_types.py).
            expanded = expand_aliases(header)
            if expanded != header:
                return_type = _declared_return_type(
                    preprocessor, definition.name, expanded + "{}", ()
                )
        declared.setdefault(definition.name, []).append(return_type)
        first_argument_results[definition.name] = False

    names = sorted(
        name
        for name, return_types in declared.items()
        if None not in return_types
        and len(set(return_types)) == 1
        and (
            not _is_library_name(name)
            # `simd_scan_float` instantiates a template of the source.
            or name in preprocessor._materialized_function_names
        )
    )
    template_names = {
        name
        for name, group in template_groups.items()
        if len(group) == len(declared[name])
        and name not in member_template_names
        and not _is_library_name(name)
    }
    # Library names the source may declare too: a source overload competes with the library's.
    library_names = set(LIBRARY_TYPED_FUNCTIONS) & set(
        _IDENTIFIER_RE.findall(preprocessor._mask_comments_and_literals(code))
    )
    first_argument_names = {
        name for name, holds in first_argument_results.items() if holds
    }
    sole_templates = {
        name: template
        for name, template in dependent_templates.items()
        if len(declared[name]) == 1 and not _is_library_name(name)
    }
    if not (
        names
        or library_names
        or first_argument_names
        or sole_templates
        or template_names
    ):
        return CallResultTypes(types={}, namespaces=_namespace_names(namespace_spans))

    # Every declaration of a name, prototypes included, must be one counted
    # above; otherwise an overload whose return type was not read could exist.
    # An explicit specialization declares a specialization of its primary
    # template, return type included ([temp.expl.spec]/1), so it adds none.
    explicit_spans = [
        specialization["span"]
        for specialization in (
            preprocessor._find_explicit_template_function_specializations(
                code, include_namespaced=True
            ).values()
        )
    ]
    references = preprocessor._find_static_constexpr_calls(
        code,
        set(names)
        | library_names
        | first_argument_names
        | set(sole_templates)
        | template_names,
    )
    declarations = preprocessor._find_free_function_overload_declarations(
        code,
        references,
        excluded_spans=sorted(
            aggregate_spans
            + [definition.body_span for definition in definitions]
            + template_bodies
            + explicit_spans
        ),
        template_spans=template_spans,
        namespace_visibility=namespace_visibility,
    )
    results = {
        name: declared[name][0]
        for name in names
        if len(declarations.get(name, [])) == len(declared[name])
    }
    return CallResultTypes(
        templates={
            name: tuple(template_groups[name])
            for name in template_names
            if len(declarations.get(name, [])) == len(declared[name])
        },
        types={
            name: value for name, value in results.items() if isinstance(value, str)
        },
        result_parameters={
            name: value for name, value in results.items() if isinstance(value, int)
        },
        namespaces=_namespace_names(namespace_spans),
        declared_library_names=_declared_library_names(
            preprocessor, code, library_names, declared, declarations
        ),
        first_argument_names=frozenset(
            name
            for name in first_argument_names
            if len(declarations.get(name, [])) == len(declared[name])
        ),
        sole_templates={
            name: template
            for name, template in sole_templates.items()
            if len(declarations.get(name, [])) == 1
        },
        expand_aliases=expand_aliases,
    )


def _declared_library_names(
    preprocessor, code: str, library_names, declared, declarations
) -> frozenset[str]:
    # A definition, template, prototype or explicit specialization of the name, in any namespace.
    if not library_names:
        return frozenset()
    specialized = {
        key[0].split("::")[-1].strip()
        for key in preprocessor._find_explicit_template_function_specializations(
            code, include_namespaced=True
        )
    }
    return frozenset(
        name
        for name in library_names
        if name in declared or declarations.get(name) or name in specialized
    )


def _namespace_names(namespace_spans) -> frozenset[str]:
    names = set()
    for _start, _end, name in namespace_spans:
        names.update(part for part in str(name or "").split("::") if part)
    return frozenset(names)


@dataclass
class CallResultScope:
    """The source whose function calls argument inference may type.

    The index is built on first use, so a pass that never meets an untyped call
    argument does not scan the source's declarations. A dataclass, so that state
    memoization can compare preprocessors that hold one.
    """

    source: str | None = None
    indexed: CallResultTypes | None = None
    # Member lowering opts into explicit free-template results without broadening ordinary call inference.
    explicit_templates_only: bool = False

    @contextmanager
    def active(
        self, source: str, *, explicit_templates_only: bool = False
    ) -> Iterator[None]:
        previous = (self.source, self.indexed, self.explicit_templates_only)
        self.source, self.indexed = source, None
        self.explicit_templates_only = explicit_templates_only
        try:
            yield
        finally:
            self.source, self.indexed, self.explicit_templates_only = previous

    def types(self, preprocessor) -> CallResultTypes:
        if self.source is None:
            return EMPTY_CALL_RESULT_TYPES
        if self.indexed is None:
            self.indexed = collect_call_result_types(preprocessor, self.source)
        return self.indexed


def _call_shape(preprocessor, expr: str) -> list[str] | None:
    """The callee's ``::`` components when ``expr`` is exactly one call."""
    match = _CALLEE_RE.match(expr)
    if match is None:
        return None
    position = match.end()
    if expr[position] == "<":
        angle_end = preprocessor._find_matching_template_param_angle(expr, position)
        if angle_end is None:
            return None
        position = angle_end + 1
        while position < len(expr) and expr[position].isspace():
            position += 1
        if position >= len(expr) or expr[position] != "(":
            return None
    paren_end = preprocessor._find_matching_delimiter(expr, position, "(", ")")
    if paren_end != len(expr) - 1:
        return None
    parts = [part.strip() for part in match.group("callee").split("::")]
    return [part for part in parts if part]


def _spelled_result_argument(
    preprocessor, expr: str, position: int, structs_by_name
) -> str | None:
    """The explicit template argument at ``position`` of the call ``expr``, when it is a known value type."""
    angle = expr.find("<")
    if angle < 0 or angle > expr.index("("):
        return None
    angle_end = preprocessor._find_matching_template_param_angle(expr, angle)
    if angle_end is None:
        return None
    arguments = preprocessor._split_top_level_commas(expr[angle + 1 : angle_end])
    if position >= len(arguments):
        return None
    argument = preprocessor._normalize_inferred_expression_type(arguments[position])
    return known_value_type(preprocessor, argument, structs_by_name)


def _first_argument_type(
    preprocessor, parts, expr: str, structs_by_name, infer_operand
) -> str | None:
    """The type of the first argument of ``expr``, a call to a name in ``first_argument_names``."""
    name = parts[-1]
    open_paren = expr.index("(")
    if "<" in expr[:open_paren]:
        return None
    arguments = preprocessor._split_top_level_commas(expr[open_paren + 1 : -1])
    if _is_library_name(name):
        # The library's overloads are candidates too, and they agree where every argument has one type.
        return library_call_result_type((), name, arguments, infer_operand)
    inferred = preprocessor._normalize_inferred_expression_type(
        infer_operand(arguments[0]) or ""
    )
    return known_value_type(preprocessor, inferred, structs_by_name)


def infer_call_result_type(
    preprocessor,
    expr: str,
    scope: CallResultScope,
    local_variable_types: Mapping[str, str],
    structs_by_name: Mapping[str, object] | None = None,
    infer_operand: Callable[[str], str | None] | None = None,
) -> str | None:
    """The type of ``expr`` when it is one call to an indexed source function.

    With ``infer_operand``, which types an argument expression, a call to a Metal library function that the source
    does not declare is typed too (library_call_result_types.py).
    """
    parts = _call_shape(preprocessor, expr)
    if not parts:
        return None
    if scope.explicit_templates_only and expr[_CALLEE_RE.match(expr).end()] != "<":
        return None
    name = parts[-1]
    if len(parts) == 1 and name in local_variable_types:
        return None
    if structs_by_name and name in structs_by_name:
        return None
    call_result_types = scope.types(preprocessor)
    return_type = (
        None if scope.explicit_templates_only else call_result_types.types.get(name)
    )
    # Outside the restricted scope, retain call-site deduction and its conflict checks where available.
    if (
        return_type is None
        and name in call_result_types.templates
        and (
            scope.explicit_templates_only
            or (
                name not in call_result_types.result_parameters
                and name not in call_result_types.sole_templates
            )
        )
    ):
        match = _CALLEE_RE.match(expr)
        angle_start = match.end()
        if expr[angle_start] == "<":
            angle_end = preprocessor._find_matching_template_param_angle(
                expr, angle_start
            )
            arguments = preprocessor._split_top_level_commas(
                expr[angle_start + 1 : angle_end]
            )
            results = set()
            for template in call_result_types.templates[name]:
                if template.variadic_template_parameters or len(arguments) > len(
                    template.template_parameters
                ):
                    return None
                substitutions = dict(zip(template.template_parameters, arguments))
                results.add(
                    preprocessor._materialized_template_function_return_type(
                        template, substitutions
                    )
                )
            if None not in results and len(results) == 1:
                return_type = results.pop()
    if scope.explicit_templates_only and return_type is None:
        return None
    if (
        return_type is None
        and name in call_result_types.result_parameters
        and (infer_operand is None or name not in call_result_types.sole_templates)
    ):
        return_type = _spelled_result_argument(
            preprocessor,
            expr,
            call_result_types.result_parameters[name],
            structs_by_name,
        )
        if return_type is None:
            return None
    if (
        return_type is None
        and infer_operand is not None
        and name in call_result_types.sole_templates
    ):
        return_type = deduced_call_result(
            preprocessor,
            call_result_types.sole_templates[name],
            expr,
            structs_by_name,
            infer_operand,
            call_result_types.expand_aliases,
        )
        if return_type is None:
            return None
    if (
        return_type is None
        and infer_operand is not None
        and name in call_result_types.first_argument_names
    ):
        return_type = _first_argument_type(
            preprocessor, parts, expr, structs_by_name, infer_operand
        )
        if return_type is None:
            return None
    if return_type is None:
        if (
            infer_operand is None
            or scope.source is None
            or name not in LIBRARY_TYPED_FUNCTIONS
            or name in call_result_types.declared_library_names
        ):
            return None
        open_paren = expr.index("(")
        if "<" in expr[:open_paren]:
            # Explicit template arguments name no `T f(T, ...)` overload.
            return None
        arguments = preprocessor._split_top_level_commas(expr[open_paren + 1 : -1])
        return library_call_result_type(parts[:-1], name, arguments, infer_operand)
    if any(qualifier not in call_result_types.namespaces for qualifier in parts[:-1]):
        return None
    return preprocessor._normalize_inferred_expression_type(return_type)
