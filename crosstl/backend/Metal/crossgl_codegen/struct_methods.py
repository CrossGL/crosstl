"""Out-of-line call operators and lowered struct methods."""

import re

from ..MetalAst import (
    ArrayAccessNode,
    FunctionCallNode,
    FunctionNode,
    MemberAccessNode,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
)
from ..unused_generic_definitions import STAGE_QUALIFIERS
from ..value_receiver_forms import value_receiver_form
from .support import (
    MetalIndexedComponentTypeResolutionError,
    MetalOutOfLineCallOperatorLoweringError,
    MetalStructMethodCallResolutionError,
)


def undominated_matches(ranked):
    """The entries of ``ranked`` whose first item, a rank for each argument, no other entry betters."""

    def dominates(left, right):
        return left != right and all(a >= b for a, b in zip(left, right))

    return [
        entry
        for entry in ranked
        if not any(dominates(other[0], entry[0]) for other in ranked)
    ]


class MetalStructMethodMixin:
    """Members of ``MetalToCrossGLConverter``: out-of-line call operators and lowered struct methods."""

    def prepare_out_of_line_call_operator_bindings(self, functions):
        """Bind preserved qualified bodies to existing lowered receiver helpers."""
        replacements = {}
        suppressed = set()
        for definition in functions or []:
            declaration = getattr(
                definition, "out_of_line_call_operator_declaration", None
            )
            owner = getattr(definition, "out_of_line_call_operator_owner", None)
            if not declaration or not owner:
                continue

            candidates = [
                function
                for function in functions or []
                if function is not definition
                and self.out_of_line_call_operator_helper_matches(
                    definition, function, owner
                )
            ]
            if not candidates:
                continue
            if len(candidates) != 1:
                raise MetalOutOfLineCallOperatorLoweringError(
                    owner,
                    declaration.get("signature", "operator()"),
                    tuple(
                        self.metal_source_overload_candidate_signature(candidate)
                        for candidate in candidates
                    ),
                    "multiple lowered helpers match the declaration contract",
                    declaration_location=declaration.get("source_location"),
                    definition_location=getattr(
                        definition, "declaration_source_location", None
                    ),
                    candidate_locations=tuple(
                        getattr(candidate, "declaration_source_location", None)
                        for candidate in candidates
                    ),
                )

            helper = candidates[0]
            existing = replacements.get(id(helper))
            if existing is not None:
                raise MetalOutOfLineCallOperatorLoweringError(
                    owner,
                    declaration.get("signature", "operator()"),
                    (self.metal_source_overload_candidate_signature(helper),),
                    "multiple qualified definitions target the same lowered helper",
                    declaration_location=declaration.get("source_location"),
                    definition_location=getattr(
                        definition, "declaration_source_location", None
                    ),
                    candidate_locations=(
                        getattr(helper, "declaration_source_location", None),
                    ),
                )

            helper_parameters = list(getattr(helper, "params", []) or [])
            transport_count = len(self.lowered_method_transport_parameters(helper))
            explicit_parameters = helper_parameters[1 + transport_count :]
            parameter_aliases = tuple(
                (definition_parameter.name, helper_parameter.name)
                for definition_parameter, helper_parameter in zip(
                    getattr(definition, "params", []) or [], explicit_parameters
                )
                if getattr(definition_parameter, "name", None)
                and getattr(helper_parameter, "name", None)
            )
            replacements[id(helper)] = {
                "definition": definition,
                "parameter_aliases": parameter_aliases,
            }
            suppressed.add(id(definition))

        self.out_of_line_call_operator_replacements = replacements
        self.suppressed_out_of_line_call_operator_ids = suppressed

    def out_of_line_call_operator_helper_matches(self, definition, helper, owner):
        if (
            not isinstance(helper, FunctionNode)
            or getattr(helper, "body", None) is None
        ):
            return False
        params = list(getattr(helper, "params", []) or [])
        if not params:
            return False
        receiver = params[0]
        if getattr(receiver, "name", None) != "self" or not self.reference_parameter(
            receiver
        ):
            return False

        receiver_owner = self.normalized_metal_type(
            self.resolve_type_alias(getattr(receiver, "vtype", None))
        )
        owner_name = self.normalized_metal_type(self.resolve_type_alias(owner))
        unqualified_owner = owner_name.rsplit("::", 1)[-1]
        if receiver_owner not in {owner_name, unqualified_owner}:
            return False

        helper_name = str(getattr(helper, "name", ""))
        helper_prefixes = {
            f"{owner_name}__operator_call",
            f"{unqualified_owner}__operator_call",
            f"{self.sanitize_identifier(owner_name)}__operator_call",
        }
        if not any(
            helper_name == prefix or helper_name.startswith(f"{prefix}__")
            for prefix in helper_prefixes
        ):
            return False

        definition_const = "const" in {
            str(qualifier).lower()
            for qualifier in getattr(definition, "method_qualifiers", []) or []
        }
        receiver_const = self.readonly_parameter(
            receiver, self.effective_declaration_qualifiers(receiver)
        )
        if definition_const != receiver_const:
            return False

        transport_count = len(self.lowered_method_transport_parameters(helper))
        explicit_parameters = params[1 + transport_count :]
        definition_parameters = list(getattr(definition, "params", []) or [])
        if len(explicit_parameters) != len(definition_parameters):
            return False
        if tuple(
            self.normalized_metal_parameter_type(parameter)
            for parameter in explicit_parameters
        ) != tuple(
            self.normalized_metal_parameter_type(parameter)
            for parameter in definition_parameters
        ):
            return False

        helper_return = self.normalized_metal_type(
            self.resolve_type_alias(getattr(helper, "return_type", None))
        )
        definition_return = self.normalized_metal_type(
            self.resolve_type_alias(getattr(definition, "return_type", None))
        )
        return helper_return == definition_return

    def lowered_struct_method_context(self, function):
        """Return the concrete receiver contract for a lowered instance helper."""
        if not isinstance(function, FunctionNode):
            return None
        if getattr(function, "is_metal_constructor_factory", False):
            owner = self.normalized_metal_type(
                self.resolve_type_alias(getattr(function, "constructor_owner", None))
            )
            if not owner:
                return None
            return {
                "owner": owner,
                "helper_prefix": self.map_struct_name(owner),
                "receiver": None,
                "constructor_factory": True,
            }
        params = list(getattr(function, "params", []) or [])
        if not params:
            return None
        receiver = params[0]
        if getattr(receiver, "name", None) != "self" or not self.reference_parameter(
            receiver
        ):
            return None

        owner = self.normalized_metal_type(
            self.resolve_type_alias(getattr(receiver, "vtype", None))
        )
        if not owner or (
            owner not in self.struct_declarations
            and owner not in self.struct_name_map
            and owner not in self.struct_name_map.values()
        ):
            return None

        helper_name = str(getattr(function, "name", ""))
        prefixes = list(
            dict.fromkeys(
                (owner, self.map_struct_name(owner), self.sanitize_identifier(owner))
            )
        )
        helper_prefix = next(
            (prefix for prefix in prefixes if helper_name.startswith(f"{prefix}__")),
            None,
        )
        if helper_prefix is None:
            shortened_prefixes = [
                helper_name[: match.start()]
                for match in re.finditer(r"__", helper_name)
                if match.start()
            ]
            helper_prefix = next(
                (
                    candidate
                    for candidate in reversed(shortened_prefixes)
                    if any(
                        concrete.startswith(f"{candidate}_") for concrete in prefixes
                    )
                ),
                None,
            )
        if helper_prefix is None:
            return None
        return {
            "owner": owner,
            "helper_prefix": helper_prefix,
            "receiver": receiver,
            "constructor_factory": False,
        }

    @staticmethod
    def lowered_method_transport_parameters(function):
        transported = []
        for param in list(getattr(function, "params", []) or [])[1:]:
            if not str(getattr(param, "name", "")).startswith("crosstl_ptr_"):
                break
            transported.append(param)
        return transported

    def lowered_method_parameter_contract(self, parameter):
        metal_type = self.resolve_type_alias(
            self.metal_declaration_expression_type(parameter)
        )
        qualifiers = tuple(self.effective_declaration_qualifiers(parameter))
        return re.sub(r"\s+", " ", str(metal_type).strip()), qualifiers

    def lowered_method_explicit_parameter_types(self, function, transport_count):
        params = list(getattr(function, "params", []) or [])
        explicit = params[1 + transport_count :]
        mapped = tuple(
            self.map_type(
                self.resolve_type_alias(self.metal_declaration_expression_type(param))
            )
            for param in explicit
        )
        source = tuple(
            self.normalized_metal_parameter_type(param) for param in explicit
        )
        return mapped, source

    def normalized_metal_parameter_type(self, parameter):
        return re.sub(
            r"\s+",
            " ",
            str(
                self.resolve_type_alias(
                    self.metal_declaration_expression_type(parameter)
                )
            ).strip(),
        )

    def lowered_method_candidate_signature(self, function, transport_count):
        _mapped, source = self.lowered_method_explicit_parameter_types(
            function, transport_count
        )
        return f"{function.name}({', '.join(source)})"

    def lowered_static_struct_method_owner(self, function):
        """Return the concrete owner encoded by one lowered static helper."""
        if not isinstance(function, FunctionNode):
            return None
        if getattr(function, "is_metal_constructor_factory", False):
            owner = self.normalized_metal_type(
                self.resolve_type_alias(getattr(function, "constructor_owner", None))
            )
            return owner or None

        instance_context = self.lowered_struct_method_context(function)
        if instance_context is not None:
            return instance_context["owner"]

        return self.member_function_owners.lowered(getattr(function, "name", ""))

    def resolve_lowered_static_struct_owner(self, owner_name, lexical_owner):
        """Resolve a scoped static-call owner, including owner-local aliases."""
        candidate = self.normalize_qualified_type_name(owner_name).lstrip(":")
        if lexical_owner:
            resolved_alias = self.resolve_dependent_alias_type(
                lexical_owner,
                candidate,
                required=False,
            )
            if resolved_alias is not None:
                candidate = resolved_alias
        candidate = self.normalized_metal_type(
            self.resolve_type_alias(
                self.materialize_alias_template_type(candidate, required=False)
            )
        )
        if candidate in self.struct_name_map:
            return candidate
        reverse_names = {
            mapped: owner for owner, mapped in self.struct_name_map.items()
        }
        # A renamed structure resolves to its source name; any other owner keeps the spelling resolved above.
        if candidate in reverse_names:
            return reverse_names[candidate]
        return candidate

    def lowered_static_method_candidate_signature(self, function):
        parameters = ", ".join(
            self.normalized_metal_parameter_type(parameter)
            for parameter in getattr(function, "params", []) or []
        )
        return f"{function.name}({parameters})"

    def resolve_lowered_static_struct_method_call(self, expression):
        """Bind a retained static struct call to its concrete free helper."""
        raw_name = self.normalize_qualified_type_name(getattr(expression, "name", ""))
        lexical_owner = self.lowered_static_struct_method_owner(self.current_function)
        if not raw_name or lexical_owner is None:
            return None

        if "::" in raw_name:
            owner_name, method_name = raw_name.rsplit("::", 1)
            if not self.crossgl_identifier_pattern.fullmatch(method_name):
                return None
            # A real qualified free function remains authoritative.
            if self.metal_user_function_overloads(raw_name) or (
                self.metal_source_overload_groups_for_name(raw_name)
            ):
                return None
            owner = self.resolve_lowered_static_struct_owner(
                owner_name,
                lexical_owner,
            )
        else:
            method_name = raw_name
            if not self.crossgl_identifier_pattern.fullmatch(method_name):
                return None
            # Preserve lexical values/callables and ordinary free functions.
            if (
                method_name in self.current_variable_types
                or method_name in self.global_variable_types
                or method_name in self.user_function_overloads_by_name
                or self.metal_source_overload_groups_for_name(method_name)
            ):
                return None
            owner = lexical_owner

        helper_name = f"{self.map_struct_name(owner)}__{method_name}"
        all_candidates = [
            candidate
            for candidate in self.user_function_overloads_by_name.get(helper_name, [])
            if not self.lowered_static_method_is_instance_helper(candidate)
        ]
        if not all_candidates:
            return None

        arity_candidates = [
            candidate
            for candidate in all_candidates
            if len(getattr(candidate, "params", []) or []) == len(expression.args)
        ]
        argument_types = tuple(
            self.metal_source_overload_value_type(self.expression_metal_type(argument))
            for argument in expression.args
        )
        diagnostic_argument_types = tuple(
            argument_type or "<unknown>" for argument_type in argument_types
        )
        candidate_signatures = tuple(
            self.lowered_static_method_candidate_signature(candidate)
            for candidate in all_candidates
        )
        if not arity_candidates:
            raise MetalStructMethodCallResolutionError(
                owner,
                method_name,
                diagnostic_argument_types,
                candidate_signatures,
                "no static helper has the required argument count",
                getattr(expression, "source_location", None),
            )
        if any(argument_type is None for argument_type in argument_types):
            raise MetalStructMethodCallResolutionError(
                owner,
                method_name,
                diagnostic_argument_types,
                candidate_signatures,
                "one or more static-helper argument types could not be inferred",
                getattr(expression, "source_location", None),
            )

        source_groups = {}
        for candidate in arity_candidates:
            source_groups.setdefault(
                tuple(
                    self.normalized_metal_parameter_type(parameter)
                    for parameter in getattr(candidate, "params", []) or []
                ),
                [],
            ).append(candidate)

        ranked = []
        for declarations in source_groups.values():
            parameters = list(getattr(declarations[0], "params", []) or [])
            ranks = self.member_argument_match_ranks(
                expression.args, argument_types, parameters
            )
            if ranks is not None:
                ranked.append((ranks, declarations))

        if not ranked:
            raise MetalStructMethodCallResolutionError(
                owner,
                method_name,
                diagnostic_argument_types,
                candidate_signatures,
                "no source-compatible static-helper overload matches",
                getattr(expression, "source_location", None),
            )

        winners = undominated_matches(ranked)
        if len(winners) != 1:
            raise MetalStructMethodCallResolutionError(
                owner,
                method_name,
                diagnostic_argument_types,
                tuple(
                    self.lowered_static_method_candidate_signature(declarations[0])
                    for _ranks, declarations in winners
                ),
                "multiple source-compatible static-helper overloads remain",
                getattr(expression, "source_location", None),
            )

        declarations = winners[0][1]
        selected = next(
            (
                candidate
                for candidate in declarations
                if getattr(candidate, "body", None)
            ),
            declarations[0],
        )
        if self.reference_element_type(getattr(selected, "return_type", None)):
            raise MetalStructMethodCallResolutionError(
                owner,
                method_name,
                diagnostic_argument_types,
                (self.lowered_static_method_candidate_signature(selected),),
                "reference-returning static helpers require lvalue-preserving lowering",
                getattr(expression, "source_location", None),
            )
        return selected

    def generate_lowered_static_struct_method_call(self, expression, is_main=False):
        selected = self.resolve_lowered_static_struct_method_call(expression)
        if selected is None:
            return None
        function_name = self.sanitize_identifier(self.function_output_name(selected))
        arguments = ", ".join(
            self.generate_metal_value_argument(argument, parameter, is_main)
            for argument, parameter in zip(expression.args, selected.params)
        )
        return f"{function_name}({arguments})"

    def resolve_lowered_struct_method_call(self, expression):
        """Bind one retained implicit-this call to a concrete lowered helper."""
        context = self.lowered_struct_method_context(self.current_function)
        if context is None:
            return None

        method_name = str(getattr(expression, "name", ""))
        if not self.crossgl_identifier_pattern.fullmatch(method_name):
            return None
        # A value/callable or an ordinary free function with this name wins over
        # the structural lowered-helper inference.
        if (
            method_name in self.current_variable_types
            or method_name in self.global_variable_types
            or method_name in self.user_function_overloads_by_name
        ):
            return None

        helper_name = f"{context['helper_prefix']}__{method_name}"
        all_candidates = list(self.user_function_overloads_by_name.get(helper_name, []))
        if not all_candidates:
            return None

        current_transport = (
            []
            if context["constructor_factory"]
            else self.lowered_method_transport_parameters(self.current_function)
        )
        current_transport_names = [param.name for param in current_transport]
        current_transport_contracts = {
            param.name: self.lowered_method_parameter_contract(param)
            for param in current_transport
        }
        current_receiver_readonly = (
            False
            if context["constructor_factory"]
            else self.readonly_parameter(
                context["receiver"],
                self.effective_declaration_qualifiers(context["receiver"]),
            )
        )
        argument_types = tuple(
            self.expression_mapped_type(argument) for argument in expression.args
        )
        diagnostic_argument_types = tuple(
            argument_type or "<unknown>" for argument_type in argument_types
        )

        viable = []
        rejected_receiver = False
        for candidate in all_candidates:
            candidate_context = self.lowered_struct_method_context(candidate)
            params = list(getattr(candidate, "params", []) or [])
            if (
                candidate_context is None
                or candidate_context["owner"] != context["owner"]
                or len(params) != 1 + len(current_transport) + len(expression.args)
            ):
                continue
            candidate_transport = params[1 : 1 + len(current_transport)]
            candidate_transport_names = [param.name for param in candidate_transport]
            if candidate_transport_names != current_transport_names:
                continue
            if any(
                self.lowered_method_parameter_contract(param)
                != current_transport_contracts.get(param.name)
                for param in candidate_transport
            ):
                continue
            if context["constructor_factory"]:
                receiver_qualifiers = set(
                    self.metal_declaration_type_qualifiers(
                        candidate_context["receiver"]
                    )
                )
                candidate_spaces = (
                    receiver_qualifiers & self.metal_source_overload_address_spaces
                )
                candidate_space = next(iter(candidate_spaces), "thread")
                if candidate_space != self.current_constructor_receiver_address_space():
                    continue
            candidate_readonly = self.readonly_parameter(
                candidate_context["receiver"],
                self.effective_declaration_qualifiers(candidate_context["receiver"]),
            )
            if current_receiver_readonly and not candidate_readonly:
                rejected_receiver = True
                continue
            mapped_types, source_types = self.lowered_method_explicit_parameter_types(
                candidate, len(current_transport)
            )
            viable.append((candidate, mapped_types, source_types, candidate_readonly))

        candidate_signatures = tuple(
            self.lowered_method_candidate_signature(candidate, len(current_transport))
            for candidate in all_candidates
        )
        if not viable:
            reason = (
                "a read-only receiver cannot call a mutating sibling helper"
                if rejected_receiver
                else "no helper preserves the receiver and transported-resource contract"
            )
            raise MetalStructMethodCallResolutionError(
                context["owner"],
                method_name,
                diagnostic_argument_types,
                candidate_signatures,
                reason,
                getattr(expression, "source_location", None),
            )

        if any(argument_type is None for argument_type in argument_types):
            matches = viable
        else:
            matches = [
                candidate for candidate in viable if candidate[1] == argument_types
            ] or self.converted_sibling_matches(
                expression.args, viable, len(current_transport)
            )
            if not matches:
                raise MetalStructMethodCallResolutionError(
                    context["owner"],
                    method_name,
                    diagnostic_argument_types,
                    tuple(
                        self.lowered_method_candidate_signature(
                            candidate, len(current_transport)
                        )
                        for candidate, _mapped, _source, _readonly in viable
                    ),
                    "no overload takes the available argument types best",
                    getattr(expression, "source_location", None),
                )

        source_groups = {}
        for candidate in matches:
            source_groups.setdefault((candidate[2], candidate[3]), []).append(candidate)
        if len(source_groups) != 1:
            raise MetalStructMethodCallResolutionError(
                context["owner"],
                method_name,
                diagnostic_argument_types,
                tuple(
                    self.lowered_method_candidate_signature(
                        candidates[0][0], len(current_transport)
                    )
                    for candidates in source_groups.values()
                ),
                "multiple exact overloads remain after type matching",
                getattr(expression, "source_location", None),
            )

        declarations = next(iter(source_groups.values()))
        selected = next(
            (
                candidate
                for candidate, _mapped, _source, _readonly in declarations
                if getattr(candidate, "body", None)
            ),
            declarations[0][0],
        )
        if self.reference_element_type(getattr(selected, "return_type", None)):
            raise MetalStructMethodCallResolutionError(
                context["owner"],
                method_name,
                diagnostic_argument_types,
                (
                    self.lowered_method_candidate_signature(
                        selected, len(current_transport)
                    ),
                ),
                "reference-returning sibling helpers require lvalue-preserving lowering",
                getattr(expression, "source_location", None),
            )
        return selected, current_transport

    def member_argument_match_ranks(self, arguments, argument_types, parameters):
        """How well each argument of a member call fits its parameter, or ``None`` if one has no conversion to it."""
        ranks = tuple(
            self.metal_source_overload_argument_match_rank(argument, kind, parameter)
            for argument, kind, parameter in zip(arguments, argument_types, parameters)
        )
        return None if None in ranks else ranks

    def converted_sibling_matches(self, arguments, viable, transported):
        """The entries of ``viable`` for the one overload that converts the arguments best, or none."""
        argument_types = [
            self.metal_source_overload_value_type(self.expression_metal_type(argument))
            for argument in arguments
        ]
        ranked = []
        for entry in viable:
            ranks = self.member_argument_match_ranks(
                arguments, argument_types, entry[0].params[1 + transported :]
            )
            if ranks is not None:
                ranked.append((ranks, entry))
        best = [entry for _ranks, entry in undominated_matches(ranked)]
        return best if len({entry[2] for entry in best}) == 1 else []

    def generate_lowered_struct_method_call(self, expression, is_main=False):
        resolved = self.resolve_lowered_struct_method_call(expression)
        if resolved is None:
            return None
        selected, transported = resolved
        if getattr(self.current_function, "is_metal_constructor_factory", False):
            receiver = self.render_identifier(
                self.current_function.constructor_result_name
            )
        else:
            receiver = self.render_identifier("self")
        arguments = [receiver]
        arguments.extend(self.render_identifier(param.name) for param in transported)
        arguments.extend(
            self.generate_metal_value_argument(argument, parameter, is_main)
            for argument, parameter in zip(
                expression.args, selected.params[1 + len(transported) :]
            )
        )
        function_name = self.sanitize_identifier(self.function_output_name(selected))
        return f"{function_name}({', '.join(arguments)})"

    def function_is_reachable(self, function):
        """Whether an entry point can call ``function``; ``True`` in a source without entry points."""
        functions = [
            candidate
            for overloads in self.user_function_overloads_by_name.values()
            for candidate in overloads
        ]
        pending = [
            candidate
            for candidate in functions
            if getattr(candidate, "qualifier", None) in STAGE_QUALIFIERS
        ]
        if not pending or function is None:
            return True
        reached = set()
        while pending:
            candidate = pending.pop()
            if id(candidate) in reached:
                continue
            reached.add(id(candidate))
            if candidate is function:
                return True
            for name in self.runtime_names_in(candidate):
                pending.extend(self.user_function_overloads_by_name.get(name, ()))
        return False

    def runtime_names_in(self, function):
        """The names in ``function``, computed once: every method call on a computed object asks for them."""
        remembered = self.runtime_names_by_function.get(id(function))
        if remembered is None or remembered[0] is not function:
            names = {
                name
                for node in self.iter_runtime_ast_nodes(function)
                if isinstance(name := getattr(node, "name", None), str)
            }
            remembered = self.runtime_names_by_function[id(function)] = function, names
        return remembered[1]

    def generate_value_receiver_method_call(self, expression, is_main=False):
        """Render a struct method called on a computed object, as in ``make(x).weight()``.

        Import lowers a method to a free function with the object as its first argument and rewrites the calls whose
        receiver starts with a name. The remaining receivers are values such as a call result, and names in a function
        that no entry point calls. ``None`` when the receiver is not a struct of the program, or when an uncalled
        function has no lowered method to call.
        """
        call, owner, candidates, reason = self.value_receiver_method_call(expression)
        if call is not None:
            return self.generate_expression(call, is_main)
        if owner is None or not self.function_is_reachable(self.current_function):
            return None
        raise MetalStructMethodCallResolutionError(
            owner,
            str(expression.method),
            tuple(
                self.expression_mapped_type(argument) or "<unknown>"
                for argument in expression.args
            ),
            tuple(
                self.lowered_method_candidate_signature(candidate, 0)
                for candidate in candidates
            ),
            reason,
            getattr(expression, "source_location", None),
        )

    def designates_an_object(self, expression):
        """Whether ``expression`` is a variable, a part of one, or a conditional between two such."""
        if isinstance(expression, TernaryOpNode):
            return all(
                map(
                    self.designates_an_object,
                    (expression.true_expr, expression.false_expr),
                )
            )
        return isinstance(expression, (ArrayAccessNode, MemberAccessNode, VariableNode))

    def value_receiver_method_call(self, expression):
        """``(call, structure, candidates, reason)`` of a method called on a computed object.

        ``call`` is the call of the lowered method, or ``None`` for the ``reason``; the structure is ``None`` when the
        receiver has another type.
        """
        receiver_value = expression.object
        is_lvalue = self.designates_an_object(receiver_value)
        if getattr(expression, "is_pointer", False):
            is_lvalue = True
            receiver_value = UnaryOpNode("*", receiver_value)
        try:
            owner = self.expression_metal_type(receiver_value)
        except MetalIndexedComponentTypeResolutionError:
            # An element of an array of library objects, which no struct of the program is.
            return None, None, [], ""
        owner = self.normalized_metal_type(self.resolve_type_alias(owner))
        if not owner or owner not in self.struct_declarations:
            return None, None, [], ""
        method_name = str(expression.method)
        candidates = [
            candidate
            for candidate in self.user_function_overloads_by_name.get(
                f"{owner}__{method_name}", []
            )
            if (context := self.lowered_struct_method_context(candidate)) is not None
            and context["owner"] == owner
            and len(candidate.params) == 1 + len(expression.args)
        ]
        contracts = [
            tuple(self.lowered_method_parameter_contract(p) for p in candidate.params)
            for candidate in candidates
        ]
        if len(set(contracts)) > 1:
            viable = [
                (candidate, None, contract)
                for candidate, contract in zip(candidates, contracts)
            ]
            best = self.converted_sibling_matches(expression.args, viable, 0)
            contracts = [entry[2] for entry in best] or contracts
            candidates = [entry[0] for entry in best] or candidates
        if len(set(contracts)) != 1:
            reason = (
                "several overloads take this number of arguments"
                if contracts
                else "no lowered method takes this receiver and number of arguments"
            )
        else:
            receiver = candidates[0].params[0]
            qualifiers = self.effective_declaration_qualifiers(receiver)
            if is_lvalue or (
                self.readonly_parameter(receiver, qualifiers)
                and not {"device", "constant", "threadgroup"} & set(qualifiers)
            ):
                call = FunctionCallNode(
                    candidates[0].name, [receiver_value, *expression.args]
                )
                return call, owner, candidates, ""
            form = value_receiver_form(candidates[0])
            if form is not None:
                call = FunctionCallNode(form, [receiver_value, *expression.args])
                return call, owner, candidates, ""
            reason = "a value can only be the receiver of a const thread method"
        return None, owner, candidates, reason
