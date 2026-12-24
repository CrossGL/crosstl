"""Alias templates of an instantiation, among them those that name the result of calling a function object.

::

    template <typename F, typename... Args>
    using result_of = decltype(::metal::declval<F>()(::metal::declval<Args>()...));

    struct less { template <typename T> bool operator()(const T a, const T b) { return a < b; } };

    template <typename T, typename F>
    kernel void compare(device result_of<F, T, T>* output [[buffer(0)]], ...);

``result_of<less, float, float>`` is the declared result of the ``operator()`` that overload resolution selects for
two ``float`` arguments ([dcl.type.decltype]/1, [over.call.object]): ``bool``. ``InstantiatedAliasTypes.expand`` writes it so
as soon as an instantiation makes the function object and its arguments concrete, because the type decides buffer
elements, locals and further template arguments.

The same holds for an alias of a trait's member (``opmath_t<T>`` for ``typename OpMathType<T>::type``) that names one
built-in type (alias_template_types.py). An instantiation has no position in the source to look a name up from, so an
alias is expanded only when the source declares one alias template of that name.

The function object must be a structure of the source. A call operator that is not a template is selected only when its
parameters have exactly the argument types; otherwise the templates are deduced and their enablers decided as for any
call of a function object. A result that is neither a built-in scalar or vector nor a structure of the source, one the body deduces (``auto``), and a
call that no single overload accepts leave the reference as written, so that it is refused where it is used.
"""

from __future__ import annotations

import re
from typing import Any

from .alias_template_types import (
    expand_alias_template_types,
    find_alias_templates,
    member_alias_template_names,
)
from .constraint_variables import ConstraintVariables, constraint_variables
from .signedness_traits import expand_signedness_traits
from .struct_member_types import StructMemberTypes

__all__ = ["InstantiatedAliasTypes", "without_self_aliases"]

_SELF_ALIAS_RE = re.compile(
    r"\btypedef\s+(?P<name>[A-Za-z_]\w*)\s+(?P=name)\s*;"
    r"|\busing\s+(?P<alias>[A-Za-z_]\w*)\s*=\s*(?P=alias)\s*;"
)

_CALLABLE_ALIAS_RE = re.compile(
    r"\btemplate\s*<\s*(?:typename|class)\s+(?P<callee>[A-Za-z_]\w*)\s*,"
    r"\s*(?:typename|class)\s*\.\.\.\s*(?P<pack>[A-Za-z_]\w*)\s*>\s*"
    r"using\s+(?P<name>[A-Za-z_]\w*)\s*=\s*decltype\s*\(\s*"
    r"(?:(?:::\s*)?metal\s*::\s*)?declval\s*<\s*(?P=callee)\s*&?\s*>\s*\(\s*\)\s*\(\s*"
    r"(?:(?:::\s*)?metal\s*::\s*)?declval\s*<\s*(?P=pack)\s*>\s*\(\s*\)\s*\.\.\.\s*\)\s*\)\s*;"
)
_STRUCTURE_RE = re.compile(
    r"(?:::)?(?:\w+::)*(?P<name>[A-Za-z_]\w*)(?:<(?P<arguments>[^<>]*)>)?"
)
_QUALIFIER = (
    r"(?<![\w.:])(?!(?:constant|const|device|thread|threadgroup|volatile|return)\b)"
    r"(?:typename\s+)?(?:::\s*)?(?:[A-Za-z_]\w*\s*::\s*)*"
)


def without_self_aliases(preprocessor: Any, code: str) -> str:
    """Drop aliases that name themselves.

    ``typedef Params<long> Params_long;`` becomes one when the specialization is given the name ``Params_long``; it
    declares nothing then ([dcl.typedef]/3).
    """

    masked = preprocessor._mask_comments_and_literals(code)
    return preprocessor._apply_text_replacements(
        code,
        [(*match.span(), "") for match in _SELF_ALIAS_RE.finditer(masked)],
    )


class InstantiatedAliasTypes:
    """The alias templates of ``code``, and the function objects a callable result can be asked about."""

    def __init__(self, preprocessor: Any, code: str):
        self._preprocessor = preprocessor
        self._code = code
        masked = (
            preprocessor._mask_comments_and_literals(code) if "declval" in code else ""
        )
        names = [match.group("name") for match in _CALLABLE_ALIAS_RE.finditer(masked)]
        # A name another `using` declares too may mean either.
        self._names = {
            name
            for name in names
            if len(re.findall(rf"\busing\s+{re.escape(name)}\s*=", masked)) == 1
        }
        self._reference_re = (
            re.compile(
                _QUALIFIER
                + rf"(?:{'|'.join(re.escape(name) for name in sorted(self._names))})\s*<"
            )
            if self._names
            else None
        )
        self._structs: dict[str, Any] | None = None
        self._templates: set[str] = set()
        self._typedefs: dict[str, Any] = {}
        self._aliases: dict[str, Any] = {}
        self._unique_aliases: dict[str, Any] | None = None
        self._members = StructMemberTypes(preprocessor, code)
        self._variables = ConstraintVariables(code)
        self._results: dict[tuple[str, ...], str | None] = {}

    def expand(self, text: str) -> str:
        """``text`` with each reference whose function object and arguments are concrete written as its type."""

        text = expand_signedness_traits(self._expand_type_aliases(text), self._code)
        if self._reference_re is None:
            return text
        pieces: list[str] = []
        position = search = 0
        while match := self._reference_re.search(text, search):
            search = match.end()
            close = self._preprocessor._find_matching_template_param_angle(
                text, match.end() - 1
            )
            if close is None:
                break
            arguments = [
                # An argument can be such a reference itself.
                self._preprocessor._normalize_template_argument_text(
                    self.expand(argument.strip())
                )
                for argument in self._preprocessor._split_top_level_commas(
                    text[match.end() : close]
                )
            ]
            result = self._result(tuple(arguments))
            if result is None:
                continue
            pieces += [text[position : match.start()], result]
            position = search = close + 1
        pieces.append(text[position:])
        return "".join(pieces)

    def _expand_type_aliases(self, text: str) -> str:
        if self._unique_aliases is None:
            aliases = find_alias_templates(self._preprocessor, self._code)
            hidden = (
                member_alias_template_names(self._preprocessor, self._code)
                if aliases
                else set()
            )
            self._unique_aliases = {
                name: declared
                for name, declared in aliases.items()
                if len(declared) == 1 and name not in hidden
            }
        return expand_alias_template_types(
            self._preprocessor, text, self._unique_aliases, member_types=self._members
        )

    def _result(self, arguments: tuple[str, ...]) -> str | None:
        if arguments not in self._results:
            self._results[arguments] = self._resolve(arguments[0], arguments[1:])
        return self._results[arguments]

    def _functors(self) -> dict[str, Any]:
        if self._structs is None:
            found: dict[str, list[Any]] = {}
            for struct in self._preprocessor._find_concrete_struct_definitions(
                self._code
            ):
                found.setdefault(struct.name, []).append(struct)
            self._structs = {
                name: structs[0] for name, structs in found.items() if len(structs) == 1
            }
            self._templates = {
                template.name
                for template in self._preprocessor._find_template_structs(self._code)
            }
            self._typedefs = self._preprocessor._collect_local_type_alias_bindings(
                self._code,
                [(0, len(self._code))],
                skip_spans=self._preprocessor._find_template_declaration_spans(
                    self._code
                ),
            )
            self._aliases = find_alias_templates(self._preprocessor, self._code)
        return self._structs

    def _resolve(self, functor: str, arguments: tuple[str, ...]) -> str | None:
        structs = self._functors()
        struct = structs.get(functor.rpartition("::")[2].strip())
        if struct is None:
            return None
        types = [self._argument_type(argument) for argument in arguments]
        if not all(types):
            return None
        for method in struct.methods:
            if method.is_operator_call and self._parameter_types(method) == list(types):
                return self._result_type(method.return_type)
        preprocessor = self._preprocessor
        candidates = []
        for method in struct.template_methods:
            if not method.is_operator_call:
                continue
            failures: list[str] = []
            bindings = preprocessor._bind_template_method_parameters(
                method,
                list(types),
                owner_struct=struct,
                structs_by_name=structs,
                deduction_failures=failures,
            )
            if bindings is not None and not failures:
                candidates.append((method, bindings))
        if not candidates:
            return None
        with constraint_variables(preprocessor, self._variables):
            selected = preprocessor._select_constrained_overload(
                candidates,
                structs=list(structs.values()),
                type_aliases=preprocessor._source_type_alias_bindings,
                position=struct.span[0],
                lookup_position=struct.span[0],
            )
        if selected is None:
            return None
        method, bindings = selected
        result = preprocessor._canonicalize_struct_scoped_type(
            preprocessor._replace_identifiers(method.return_type, bindings),
            struct,
            structs,
        )
        return self._result_type(result)

    def _result_type(self, text: str) -> str | None:
        """A built-in value type, or a structure of the source."""

        concrete = self._value_type(text)
        if concrete is None and text.strip() in self._functors():
            return text.strip()
        return concrete

    def _argument_type(self, text: str) -> str | None:
        """An argument's type: a built-in value, or a structure or ``Params<long>`` a parameter can be deduced from."""

        concrete = self._value_type(text)
        if concrete is not None:
            return concrete
        # `typedef Params<long> Params_long;` names a structure too.
        text = (
            self._preprocessor._canonicalize_type_aliases_at(
                text, self._typedefs, len(self._code) - 1
            )
            or text
        )
        structure = _STRUCTURE_RE.fullmatch(text)
        if structure is None:
            return None
        if structure.group("arguments") is None:
            return text if structure.group("name") in self._functors() else None
        if structure.group("name") not in self._templates:
            return None
        spelled = self._preprocessor._split_top_level_commas(
            structure.group("arguments")
        )
        return text if all(self._value_type(part) for part in spelled) else None

    def _parameter_types(self, method: Any) -> list[str | None]:
        return [
            self._value_type(
                self._preprocessor._function_parameter_value_type(parameter) or ""
            )
            for parameter in self._preprocessor._split_top_level_commas(
                method.parameters
            )
            if parameter.strip()
        ]

    def _value_type(self, text: str) -> str | None:
        """``text`` as a built-in scalar or vector type, through the alias templates of the source."""

        preprocessor = self._preprocessor
        expanded = expand_alias_template_types(
            preprocessor, text, self._aliases, member_types=self._members
        )
        concrete = preprocessor._normalize_inferred_type(expanded)
        if concrete and preprocessor._is_metal_scalar_or_vector_type(concrete):
            return concrete
        return None
