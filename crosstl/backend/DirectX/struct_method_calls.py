"""CrossGL emission of HLSL struct member functions.

CrossGL has no member functions, so each HLSL struct method becomes a free
function that takes its receiver as an explicit parameter. These members find
the method for a function, resolve the receiver and the fields and static
members visible inside the method body, rewrite member calls into calls of the
lowered function, and report which call arguments a callee writes.
"""

from crosstl.translator.refusals import DirectXSourceRefusal

from ..common_ast import FunctionNode, MemberAccessNode, VariableNode
from .struct_member_lowering import is_static_member, operator_function_name
from .struct_methods import RECEIVER_PARAMETER, struct_method_overloads
from .struct_templates import struct_template_owner, struct_template_receiver_type


def _accepts_count(function, count):
    params = getattr(function, "params", []) or []
    required = sum(getattr(param, "value", None) is None for param in params)
    return required <= count <= len(params)


class HLSLStructMethodCallMixin:
    """HLSL struct-method lowering members of ``HLSLToCrossGLConverter``."""

    # Intrinsics that write through argument positions, for receiver analysis.
    HLSL_WRITING_INTRINSIC_ARGUMENTS = {
        "InterlockedAdd": {0, 2},
        "InterlockedAnd": {0, 2},
        "InterlockedOr": {0, 2},
        "InterlockedXor": {0, 2},
        "InterlockedMin": {0, 2},
        "InterlockedMax": {0, 2},
        "InterlockedExchange": {0, 2},
        "InterlockedCompareExchange": {0, 3},
        "InterlockedCompareStore": {0},
        "sincos": {1, 2},
        "modf": {1},
        "frexp": {1},
    }

    def struct_method_functions(self, table):
        """Free-function copies of member functions defined in struct bodies."""
        functions = []
        for method in struct_method_overloads(table):
            if not method.inline or method.definition is None:
                continue
            definition = method.definition
            function = FunctionNode(
                definition.return_type,
                method.qualified_name,
                list(getattr(definition, "params", []) or []),
                definition.body,
                qualifiers=list(getattr(definition, "qualifiers", []) or []),
                attributes=list(getattr(definition, "attributes", []) or []),
            )
            function.qualifier = getattr(definition, "qualifier", None)
            function.semantic = getattr(definition, "semantic", None)
            function.array_sizes = list(getattr(definition, "array_sizes", []) or [])
            function.is_prototype = False
            # A member function of a struct template is generic over the struct's parameters.
            function.template_parameters = getattr(self, "struct_templates", {}).get(
                method.owner
            )
            functions.append(function)
            method.definition = function
        return functions

    def call_writes_argument(self, call, index, functions):
        """Whether a call may write through its argument at ``index``."""
        name = getattr(call, "name", None)
        if not isinstance(name, str):
            return False
        written = self.HLSL_WRITING_INTRINSIC_ARGUMENTS.get(name)
        if written is not None and name not in self.source_function_names:
            return index in written
        for function in functions or []:
            if getattr(function, "name", None) != name:
                continue
            params = getattr(function, "params", []) or []
            if index < len(params) and {
                str(qualifier).lower()
                for qualifier in getattr(params[index], "qualifiers", []) or []
            } & {"out", "inout"}:
                return True
        return False

    def struct_method_for_function(self, func):
        name = getattr(func, "name", None)
        if not isinstance(name, str) or "::" not in name:
            return None
        owner, member = name.rsplit("::", 1)
        method = getattr(self, "struct_methods", {}).get(owner, {}).get(member)
        if method is None:
            return None
        return next(
            (item for item in method.overloads if item.definition is func), None
        )

    def struct_method_overload(self, method, args):
        """The overload of ``method`` that a call with ``args`` runs: the best match on the known types."""
        if method is None or len(method.overloads) < 2:
            return method
        candidates = [
            overload
            for overload in method.overloads
            if overload.definition is not None
            and _accepts_count(overload.definition, len(args))
        ]
        if len(candidates) < 2:
            return candidates[0] if candidates else method
        types = [self._argument_raw_type(arg) for arg in args]

        def score(overload):
            return sum(
                actual is not None
                and self.resolve_integer_alias(parameter.vtype) == actual
                for parameter, actual in zip(overload.definition.params, types)
            )

        return max(candidates, key=score)

    def _argument_raw_type(self, arg):
        try:
            raw_type = self.expression_value_raw_type(arg)
        except ValueError:
            return None
        return self.resolve_integer_alias(raw_type) if raw_type else None

    def struct_operator_method(self, operator, operand, args):
        """The member operator that ``operand operator args`` runs, or ``None`` for a built-in one."""
        table = getattr(self, "struct_methods", None)
        name = operator_function_name(operator)
        if not table or name is None:
            return None
        if not any(name in methods for methods in table.values()):
            return None
        receiver_type = self.struct_method_receiver_type(operand)
        owner = struct_template_owner(self, receiver_type) or self.raw_type_base(
            receiver_type
        )
        return self.struct_method_overload(table.get(owner, {}).get(name), args)

    def struct_operator_expression(self, operator, operand, args, is_main):
        """The call that an overloaded operator becomes, or ``None`` for a built-in operator."""
        method = self.struct_operator_method(operator, operand, args)
        if method is None:
            return None
        rendered = [
            self.generate_expression(value, is_main) for value in (operand, *args)
        ]
        callee = self.render_function_identifier(method.qualified_name)
        return f"{callee}({', '.join(rendered)})"

    def struct_method_receiver_parameter(self, method):
        qualifier = "inout" if method.mutates_receiver else "in"
        return VariableNode(
            struct_template_receiver_type(self, method.owner),
            RECEIVER_PARAMETER,
            qualifiers=[qualifier],
        )

    def current_struct_method_fields(self):
        method = getattr(self, "current_struct_method", None)
        if method is None or method.static:
            return set()
        return set(self.struct_member_types.get(method.owner, {})) - (
            set(self.struct_static_member_names(method.owner))
        )

    def struct_static_member_names(self, owner):
        """The static members of ``owner`` and its bases: name to ``(file-scope name, type)``."""
        struct = getattr(self, "structs_by_name", {}).get(owner)
        declared = getattr(struct, "static_members", None)
        if declared is not None:
            return declared
        return {
            member.name: (f"{owner}::{member.name}", member.vtype)
            for member in getattr(struct, "members", []) or []
            if is_static_member(member)
        }

    def struct_method_context_identifier(self, name):
        """Render ``this`` and unshadowed members inside a member function."""
        method = getattr(self, "current_struct_method", None)
        if isinstance(name, str) and "::" in name:
            # ``Derived::NAME`` names the constant of the base that declares it.
            owner, member = name.rsplit("::", 1)
            static = self.struct_static_member_names(owner).get(member)
            return None if static is None else self.render_identifier(static[0])
        if method is None or not isinstance(name, str):
            return None
        if name in self.current_struct_method_locals:
            return None
        static = self.struct_static_member_names(method.owner).get(name)
        if static is not None:
            return self.render_identifier(static[0])
        if method.static:
            return None
        if name == "this":
            return RECEIVER_PARAMETER
        if name in self.current_struct_method_fields():
            return f"{RECEIVER_PARAMETER}.{self.render_identifier(name)}"
        return None

    def struct_static_member_access(self, expr):
        """The file-scope constant that ``value.NAME`` reads when ``NAME`` is a static member."""
        structs = getattr(self, "structs_by_name", {})
        if not any(getattr(item, "static_members", None) for item in structs.values()):
            return None
        owner = self.raw_type_base(self.struct_method_receiver_type(expr.object))
        static = self.struct_static_member_names(owner).get(expr.member)
        return None if static is None else self.render_identifier(static[0])

    def struct_method_context_name_type(self, name):
        method = getattr(self, "current_struct_method", None)
        if method is None or method.static or not isinstance(name, str):
            return None
        if name == "this":
            return method.owner
        if name in self.current_struct_method_locals:
            return None
        static = self.struct_static_member_names(method.owner).get(name)
        if static is not None:
            return static[1]
        return self.struct_member_types.get(method.owner, {}).get(name)

    def struct_method_context_array_dims(self, name):
        """How many array dimensions a member named without ``this`` has, ``None`` for any other name."""
        if self.struct_method_context_name_type(name) is None or name == "this":
            return None
        owner = self.current_struct_method.owner
        static = self.struct_static_member_names(owner).get(name)
        if static is not None:
            return self.global_resource_array_dims.get(static[0], 0)
        return self.struct_member_array_dims.get(owner, {}).get(name, 0)

    def own_method_call(self, expr):
        """The method that ``get()`` calls inside another method of the structure, or a static ``S::get()``."""
        owner, _, member = expr.name.rpartition("::")
        current = getattr(self, "current_struct_method", None)
        if not owner:
            if current is None or member in self.current_struct_method_locals:
                return None
            owner = current.owner
        table = getattr(self, "struct_methods", None) or {}
        return self.struct_method_overload(table.get(owner, {}).get(member), expr.args)

    def struct_method_call_expression(self, expr, is_main):
        """Lower calls of struct member functions to free-function calls."""
        table = getattr(self, "struct_methods", None)
        if not table:
            return None
        name = expr.name
        receiver = None
        if isinstance(name, MemberAccessNode):
            member = name.member
            if not isinstance(member, str) or "<" in member:
                return None
            receiver_type = self.struct_method_receiver_type(name.object)
            owner = struct_template_owner(self, receiver_type) or self.raw_type_base(
                receiver_type
            )
            method = table.get(owner, {}).get(member)
            if method is None:
                return None
            method = self.struct_method_overload(method, expr.args)
            if not method.static:
                receiver = self.generate_expression(name.object, is_main)
        elif isinstance(name, str):
            current = getattr(self, "current_struct_method", None)
            if "::" in name:
                owner, member = name.rsplit("::", 1)
                method = self.struct_method_overload(
                    table.get(owner, {}).get(member), expr.args
                )
                if method is None or not method.static:
                    return None
            elif self.struct_operator_method("()", name, expr.args) is not None:
                return self.struct_operator_expression("()", name, expr.args, is_main)
            elif current is not None and name not in self.current_struct_method_locals:
                method = table.get(current.owner, {}).get(name)
                if method is None:
                    return None
                method = self.struct_method_overload(method, expr.args)
                if not method.static:
                    if current.static:
                        raise DirectXSourceRefusal(
                            f"Static member function {current.qualified_name} "
                            f"calls instance member function {method.qualified_name}"
                        )
                    receiver = RECEIVER_PARAMETER
            else:
                return None
        else:
            return None
        parameters = getattr(method.definition, "params", None) or []
        defaults = [
            parameter.value
            for parameter in parameters[len(expr.args) :]
            if getattr(parameter, "value", None) is not None
        ]
        args = [
            self.generate_expression(arg, is_main) for arg in [*expr.args, *defaults]
        ]
        args = self.truncated_to_types(
            [*expr.args, *defaults],
            args,
            [None if p.array_sizes else p.vtype for p in parameters],
        )
        if receiver is not None:
            args.insert(0, receiver)
        callee = self.render_function_identifier(method.qualified_name)
        return f"{callee}({', '.join(args)})"

    def struct_ancestors(self, raw_type):
        """The names of the structs that ``raw_type`` derives from, nearest first."""
        struct = getattr(self, "structs_by_name", {}).get(self.raw_type_base(raw_type))
        return getattr(struct, "ancestors", None) or []

    def base_struct_value(self, target_type, value, is_main):
        """``value`` converted to its base struct ``target_type``, or ``None`` when it is no derived struct."""
        target = self.raw_type_base(target_type)
        structs = getattr(self, "structs_by_name", {})
        if target not in structs or isinstance(value, (int, float)):
            return None
        source_type = self._argument_raw_type(value) or (
            self.struct_method_context_name_type(value)
            if isinstance(value, str)
            else None
        )
        if source_type is None or target not in self.struct_ancestors(source_type):
            return None
        rendered = self.generate_expression(value, is_main)
        if not self.matrix_operand_is_pure(value):
            return self.refuse_import(
                f"HLSL conversion of an expression with side effects to its base struct '{target}'",
                rendered,
            )
        fields = ", ".join(
            f"{rendered}.{self.render_identifier(member.name)}"
            for member in structs[target].members
        )
        return f"{self.map_type(target)}({fields})"

    def struct_method_receiver_type(self, expr):
        context_type = (
            self.struct_method_context_name_type(expr)
            if isinstance(expr, str)
            else None
        )
        if context_type is not None:
            return self.unaliased_struct_type(context_type)
        return self.unaliased_struct_type(self.expression_value_raw_type(expr))

    def unaliased_struct_type(self, raw_type):
        """The structure that a ``typedef`` or ``using`` name stands for; any other type unchanged."""
        if str(raw_type or "").strip() in getattr(self, "source_type_aliases", {}):
            return self.resolve_type_alias(raw_type)
        return raw_type
