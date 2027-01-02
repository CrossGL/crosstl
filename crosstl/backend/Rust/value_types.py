"""Type inference for Rust values, calls, generic substitutions and Option payloads."""

import re
from contextlib import contextmanager

from .import_tables import RUST_NUMERIC_LITERAL_RE
from .RustAst import (
    ArrayAccessNode,
    ArrayNode,
    AssignmentNode,
    ASTNode,
    BinaryOpNode,
    BreakNode,
    CastNode,
    ClosureNode,
    ContinueNode,
    DereferenceNode,
    ForNode,
    FunctionCallNode,
    IfNode,
    LabeledBlockNode,
    LetNode,
    LoopNode,
    MatchesMacroNode,
    MatchNode,
    MemberAccessNode,
    ReferenceNode,
    ReturnNode,
    StructInitializationNode,
    StructNode,
    TernaryOpNode,
    TupleNode,
    UnaryOpNode,
    VariableNode,
    WhileNode,
)

# The element type of the structured buffer a storage-buffer slice parameter imports as.
STRUCTURED_BUFFER_ELEMENT_RE = re.compile(r"^(?:RW)?StructuredBuffer<(.+)>$")

# The CrossGL scalar, vector and matrix types that a ``let`` is declared with.
_VALUE_TYPE_RE = re.compile(
    r"u?int(?:8|16|64)_t|float|double|int|uint|bool|[biud]?vec[234]|d?mat[234](?:x[234])?"
)

_BOOLEAN_OPERATORS = frozenset({"==", "!=", "<", ">", "<=", ">=", "&&", "||"})


def inner_dimensions(array_suffix):
    """The dimensions of an element of an array whose dimensions are ``array_suffix``: ``[3]`` for ``[2][3]``."""
    return re.sub(r"^\[[^\[\]]*\]", "", array_suffix.strip())


def walk_nodes(value, inside_loop=False):
    """``(node, inside_loop)`` of every node below ``value``, in source order; the flag tells of an inner loop."""
    if isinstance(value, (list, tuple)):
        for element in value:
            yield from walk_nodes(element, inside_loop)
        return
    if not isinstance(value, ASTNode):
        return
    yield value, inside_loop
    inside_loop = inside_loop or isinstance(value, (LoopNode, WhileNode, ForNode))
    for child in vars(value).values():
        yield from walk_nodes(child, inside_loop)


class RustValueTypeMixin:
    """Value, call-result and member types of ``RustToCrossGLConverter``."""

    # The types of the operators in the expression whose type is asked for: ``{id(node): type}``.
    _operator_types = None

    def collect_function_type_signatures(self, ast):
        signatures = {}
        for func in getattr(ast, "functions", []):
            name = getattr(func, "name", None)
            return_type = getattr(func, "return_type", None)
            if not name or not return_type:
                continue

            params = []
            for param in getattr(func, "params", []):
                param_type = getattr(param, "vtype", None)
                if param_type:
                    params.append((getattr(param, "name", None), param_type))

            signatures[name] = {
                "return_type": return_type,
                "params": params,
                "generic_names": [
                    self.generic_parameter_name(generic)
                    for generic in getattr(func, "generics", []) or []
                ],
            }
        return signatures

    def collect_impl_method_signatures(self, ast):
        signatures_by_type = {}
        for impl_block in getattr(ast, "impl_blocks", []):
            struct_name = getattr(impl_block, "struct_name", None)
            if not struct_name:
                continue

            signature = signatures_by_type.setdefault(
                struct_name,
                {
                    "struct_name": struct_name,
                    "call_prefix": self.impl_function_prefix(struct_name),
                    "generic_names": [
                        self.generic_parameter_name(generic)
                        for generic in getattr(impl_block, "generics", []) or []
                    ],
                    "methods": {},
                },
            )

            for func in getattr(impl_block, "functions", []):
                method_name = self.default_method_names.get(
                    id(func), getattr(func, "name", None)
                )
                return_type = getattr(func, "return_type", None)
                params = []
                for param in getattr(func, "params", []):
                    param_type = getattr(param, "vtype", None)
                    if param_type:
                        params.append((getattr(param, "name", None), param_type))

                if method_name and return_type:
                    signature["methods"][method_name] = {
                        "return_type": return_type,
                        "params": params,
                        "generic_names": [
                            self.generic_parameter_name(generic)
                            for generic in getattr(func, "generics", []) or []
                        ],
                    }
        return signatures_by_type

    def collect_impl_method_name_sets(self):
        receiver_methods = set()
        associated_functions = set()

        for signature in self.impl_method_signatures.values():
            for method_name, method in signature["methods"].items():
                if self.method_has_self_parameter(method):
                    receiver_methods.add(method_name)
                else:
                    associated_functions.add(method_name)

        return receiver_methods, associated_functions

    def collect_struct_member_types(self, ast):
        member_types = {}
        for struct in getattr(ast, "structs", []):
            if not isinstance(struct, StructNode):
                continue

            members = {}
            for member in getattr(struct, "members", []):
                name = getattr(member, "name", None)
                type_name = getattr(member, "vtype", None)
                if name and type_name:
                    members[name] = type_name
            member_types[struct.name] = members

        return member_types

    def collect_struct_generics(self, ast):
        generics = {}
        for struct in getattr(ast, "structs", []):
            if not isinstance(struct, StructNode):
                continue
            generics[struct.name] = [
                self.generic_parameter_name(generic)
                for generic in getattr(struct, "generics", []) or []
            ]
        return generics

    def is_user_defined_function(self, func_name):
        return isinstance(func_name, str) and func_name in self.user_function_names

    def push_value_type_scope(self, entries=None):
        scope = {}
        if entries:
            for name, type_name in entries:
                if name and type_name:
                    scope[name] = type_name
        self.value_type_scopes.append(scope)

    def pop_value_type_scope(self):
        if self.value_type_scopes:
            self.value_type_scopes.pop()

    def add_value_type(self, name, type_name, struct_name=None):
        normalized_type = self.normalize_receiver_type(type_name, struct_name)
        if name and normalized_type and self.value_type_scopes:
            self.value_type_scopes[-1][name] = normalized_type

    def learn_receiver_type(self, text, expression):
        """Record the type of ``text``, which is ``expression``, where no name gives it."""
        if self.lookup_value_type(text) is None:
            self.add_value_type(text, self.infer_value_type(expression))

    def lookup_value_type(self, name):
        direct_type = self.lookup_direct_value_type(name)
        if direct_type:
            return direct_type

        if isinstance(name, str):
            return self.lookup_expression_value_type(name)

        return None

    def lookup_direct_value_type(self, name):
        for scope in reversed(self.value_type_scopes):
            type_name = scope.get(name)
            if type_name:
                return type_name
        return None

    def normalize_receiver_type(self, type_name, struct_name=None):
        if not type_name:
            return None

        type_name = self.strip_reference_type(type_name)
        if type_name in self.current_impl_aliases:
            type_name = self.current_impl_aliases[type_name]
        if type_name == "Self" and struct_name:
            if struct_name == "()":
                return "Unit"
            return struct_name
        return type_name

    def normalize_parameter_type(self, type_name, struct_name=None, attributes=None):
        typed_buffer_type = self.map_typed_buffer_parameter_type(type_name)
        if typed_buffer_type is not None:
            return typed_buffer_type
        byte_addressable_type = self.map_byte_addressable_buffer_parameter_type(
            type_name
        )
        if byte_addressable_type is not None:
            return byte_addressable_type
        storage_buffer_type = self.map_rust_gpu_storage_buffer_parameter_type(
            type_name,
            attributes,
        )
        if storage_buffer_type is not None:
            return storage_buffer_type
        tuple_type = self.map_tuple_type(type_name)
        if tuple_type is not None:
            return tuple_type
        return self.normalize_receiver_type(type_name, struct_name)

    def infer_value_type(self, expression):
        """The type of ``expression``, or ``None``.

        An operator with implementations asks for the types of its operands several times, so the types of the
        operators inside the expression are kept until the outermost question is answered.
        """
        if not isinstance(expression, BinaryOpNode):
            return self._infer_value_type(expression)
        outermost = self._operator_types is None
        if outermost:
            self._operator_types = {}
        try:
            known = self._operator_types
            if id(expression) not in known:
                known[id(expression)] = self._infer_value_type(expression)
            return known[id(expression)]
        finally:
            if outermost:
                self._operator_types = None

    def _infer_value_type(self, expression):
        glam_type = self.infer_glam_value_type(expression)
        if glam_type is not None:
            return glam_type
        variant_type = self.infer_variant_value_type(expression)
        if variant_type is not None:
            return variant_type
        ray_query_type = self.infer_ray_query_value_type(expression)
        if ray_query_type is not None:
            return ray_query_type
        if isinstance(expression, StructInitializationNode):
            if expression.struct_name == "Self" and self.current_impl_type:
                return self.normalize_receiver_type("Self", self.current_impl_type)
            return expression.struct_name
        if isinstance(expression, LabeledBlockNode):
            return self.infer_block_expression_value_type(expression.body)
        if isinstance(expression, ArrayNode):
            return self.infer_array_value_type(expression)
        if isinstance(expression, TupleNode):
            return self.infer_tuple_type(expression)
        if isinstance(expression, BinaryOpNode):
            return self.infer_binary_expression_value_type(expression)
        if isinstance(expression, UnaryOpNode):
            return self.infer_unary_operator_impl_type(
                expression
            ) or self.infer_value_type(expression.operand)
        if isinstance(expression, (ReferenceNode, DereferenceNode)):
            # A reference is imported as the value it refers to.
            return self.infer_value_type(expression.expression)
        if isinstance(expression, CastNode):
            target_type = getattr(expression, "target_type", None)
            return target_type if isinstance(target_type, str) else None
        if isinstance(expression, FunctionCallNode):
            return self.byte_load_type(
                expression
            ) or self.infer_function_call_return_type(expression)
        if isinstance(expression, TernaryOpNode):
            return self.common_branch_value_type(
                [expression.true_expr, expression.false_expr]
            )
        if isinstance(expression, IfNode):
            return self.common_branch_value_type(
                [expression.if_body, expression.else_body],
                self.condition_patterns(expression),
            )
        if isinstance(expression, MatchNode):
            known = getattr(expression, "value_type", None)
            if known is not None:
                return known
            arms = getattr(expression, "arms", [])
            return self.common_branch_value_type(
                [arm.body for arm in arms],
                [[(arm.pattern, expression.expression)] for arm in arms],
            )
        if isinstance(expression, MatchesMacroNode):
            return "bool"
        if isinstance(expression, LoopNode):
            return self.common_branch_value_type(self.loop_break_values(expression))
        if self.is_block_expression_node(expression):
            return self.infer_block_expression_value_type(expression)
        if isinstance(expression, str):
            if expression.strip() in {"true", "false"}:
                return "bool"
            literal_type = self.infer_numeric_literal_type(expression)
            if literal_type is not None:
                return literal_type
            constant = self.core_constant(expression)
            if constant is not None:
                return constant[0]
            path_type = self.infer_path_value_type(expression)
            if path_type is not None:
                return path_type
        if isinstance(
            expression, (str, VariableNode, MemberAccessNode, ArrayAccessNode)
        ):
            known = self.lookup_value_type(self.generate_expression(expression))
            if known is None and isinstance(expression, MemberAccessNode):
                return self.lookup_struct_member_type(
                    self.infer_value_type(expression.object), expression.member
                )
            return known
        return None

    def infer_array_value_type(self, expression):
        array_size = self.infer_array_literal_size(expression)
        if array_size is None:
            return None

        element_types = [
            self.infer_value_type(element)
            for element in getattr(expression, "elements", []) or []
        ]
        element_type = self.common_array_element_type(element_types)
        if element_type is None:
            return None
        return self.outer_array_type(element_type, array_size)

    def outer_array_type(self, element_type, array_size):
        """The type of an array of ``array_size`` ``element_type`` values, the outer dimension first.

        ``[[f32; 3]; 2]`` is two arrays of three floats, which CrossGL, like C, writes ``float[2][3]``.
        """
        array_parts = self.split_array_type(element_type)
        if array_parts is not None:
            base_type, inner_suffix = array_parts
            return f"{base_type}[{array_size}]{inner_suffix}"
        return f"{element_type}[{array_size}]"

    def infer_array_literal_size(self, expression):
        if getattr(expression, "size", None) is not None:
            size = self.generate_expression(expression.size)
            if size:
                return str(size).strip()
            return None

        elements = getattr(expression, "elements", []) or []
        if elements:
            return str(len(elements))
        return None

    def infer_numeric_literal_type(self, expression):
        if not isinstance(expression, str):
            return None

        match = RUST_NUMERIC_LITERAL_RE.match(expression.strip())
        if match is None:
            return None

        body = match.group("body") or ""
        suffix = (match.group("suffix") or "").lstrip("_").lower()
        if suffix in {"f32"}:
            return "float"
        if suffix in {"f64"}:
            return "double"
        if suffix in {"i8", "u8", "i16", "u16", "i64", "u64"}:
            return suffix
        if suffix.startswith("u"):
            return "uint"
        if suffix.startswith("i"):
            return "int"
        if "." in body or "e" in body.lower():
            return "float"
        return "int"

    def common_array_element_type(self, element_types):
        if not element_types or any(not element_type for element_type in element_types):
            return None

        mapped_types = [self.map_type(element_type) for element_type in element_types]
        if any(element_type == "double" for element_type in mapped_types):
            return "double"
        if any(element_type == "float" for element_type in mapped_types):
            return "float"
        if all(element_type == "uint" for element_type in mapped_types):
            return "uint"
        if all(element_type in {"int", "uint"} for element_type in mapped_types):
            return "int"
        first_type = mapped_types[0]
        if all(element_type == first_type for element_type in mapped_types):
            return first_type
        return None

    def inferred_array_declarator(self, type_name, target_name, value=None):
        """A typed declarator for a ``let`` whose inferred type is an array, a non-generic struct, or the scalar,
        vector or matrix type of ``value``.

        CrossGL's untyped ``let`` leaves the type to each generator, which cannot see through an initializer list or
        every built-in function, and the shared aggregate passes (equality, copies) need a struct operand's type.
        A ``value`` whose type only its unsuffixed literals tell takes it from later uses, so it keeps the ``let``.
        """
        if not type_name:
            return None

        mapped = self.map_type(type_name)
        if (
            (_VALUE_TYPE_RE.fullmatch(mapped) is not None or mapped in self.unit_enums)
            and value is not None
            and not self.is_typed_by_literals(value)
        ):
            return self.format_typed_declarator(type_name, target_name)
        if self.split_array_type(mapped) is None and mapped not in self.tuple_structs:
            resolved = self.resolve_struct_type(self.normalize_receiver_type(type_name))
            if resolved is None or resolved[1]:
                return None
        return self.format_typed_declarator(type_name, target_name)

    def is_typed_by_literals(self, value):
        """Whether unsuffixed literals are all that tells the type of the arithmetic ``value``."""
        if isinstance(value, BinaryOpNode) and value.op not in _BOOLEAN_OPERATORS:
            operands = (
                [value.left] if value.op in {"<<", ">>"} else [value.left, value.right]
            )
            return all(
                self.is_typed_by_literals(operand)
                or self.infer_value_type(operand) is None
                for operand in operands
            )
        if isinstance(value, UnaryOpNode):
            return self.is_typed_by_literals(value.operand)
        return _is_unsuffixed_numeric_literal(value)

    def infer_binary_expression_value_type(self, expression):
        if expression.op in _BOOLEAN_OPERATORS:
            return "bool"

        implemented_type = self.infer_operator_impl_type(expression)
        if implemented_type is not None:
            return implemented_type
        quaternion_type = self.infer_quaternion_binary_type(expression)
        if quaternion_type is not None:
            return quaternion_type
        left_type = self.infer_value_type(expression.left)
        # A shift has its left operand's type, whatever the shift amount's (core::ops::Shl, Shr).
        if expression.op in {"<<", ">>"} and left_type:
            return left_type
        right_type = self.infer_value_type(expression.right)
        # An unsuffixed literal takes the type of the other operand (The Rust Reference, "Literal expressions").
        if left_type and _is_unsuffixed_numeric_literal(expression.right):
            return left_type
        if right_type and _is_unsuffixed_numeric_literal(expression.left):
            return right_type
        if left_type and right_type:
            glam_type = self.infer_glam_binary_type(left_type, right_type)
            if glam_type is not None:
                return glam_type
            return self.common_inferred_value_type([left_type, right_type])
        return left_type or right_type

    def infer_path_value_type(self, expression):
        if not isinstance(expression, str) or "::" not in expression:
            return None

        path = self.resolve_imported_module_path(expression)
        type_name, constant_name = path.rsplit("::", 1)
        if type_name == "Self" and self.current_impl_type:
            path = f"{self.current_impl_type}::{constant_name}"
        if path in self.associated_const_types:
            return self.associated_const_types[path]
        if self.ray_flag_constant(type_name, constant_name) is not None:
            return "RayFlags"
        quaternion = self.quaternion_type(type_name)
        if quaternion is not None:
            return quaternion
        if type_name in self.unit_enums:
            return type_name
        mapped_type = self.map_type(type_name)
        if mapped_type == type_name:
            return None
        return mapped_type

    def infer_branch_body_value_type(self, body):
        if body is None:
            return None
        if isinstance(body, ReturnNode):
            return self.infer_value_type(body.value)
        if isinstance(body, list):
            if not body:
                return None
            return self.infer_branch_body_value_type(body[-1])
        return self.infer_value_type(body)

    def common_branch_value_type(self, bodies, patterns=None):
        """The type the values of ``bodies`` share, else ``None``. ``patterns``: what each body binds, and from what.

        A body that leaves the function or the loop has the type ``!``, which is any type, and an unsuffixed literal
        takes the type of the other bodies (The Rust Reference, "Never type" and "Literal expressions").
        """
        literal_types, value_types = [], []
        for body, bound in zip(bodies, patterns or [()] * len(bodies)):
            with self.pattern_types(bound):
                value, type_name = self.infer_branch_value(body)
            if isinstance(value, (ReturnNode, BreakNode, ContinueNode)):
                continue
            if self.is_untyped_variant(value):
                continue
            literal = _is_unsuffixed_numeric_literal(value)
            (literal_types if literal else value_types).append(type_name)
        return self.common_inferred_value_type(value_types or literal_types)

    @contextmanager
    def inference_scope(self):
        """A scope for the types of locals whose declarations are not written yet."""
        self.push_value_type_scope()
        self.push_name_alias_scope()
        try:
            yield
        finally:
            self.pop_name_alias_scope()
            self.pop_value_type_scope()

    def infer_let_type(self, node):
        """Record the type of the local ``node`` declares in the inference scope."""
        type_name = node.vtype or self.infer_value_type(node.value)
        # A local of an unknown type still hides the one its name had.
        self.current_name_alias_scope()[node.name] = f"{node.name} (inferred)"
        self.add_value_type(f"{node.name} (inferred)", type_name)

    def infer_branch_value(self, body):
        """``(node, type)`` of the value the branch ``body`` has, after the locals it declares."""
        with self.inference_scope():
            while True:
                block = (
                    self.get_block_expression_node(body)
                    if self.is_block_expression_node(body)
                    else None
                )
                if block is None and not (isinstance(body, list) and body):
                    return body, self.infer_branch_body_value_type(body)
                if block is None:
                    statements, value = body[:-1], body[-1]
                else:
                    statements = list(getattr(block, "statements", None) or [])
                    value = self.get_block_expression(block)
                    if value is None:
                        if not statements:
                            return body, None
                        value = statements.pop()
                self.infer_block_locals(statements, value)
                body = value

    def loop_break_values(self, loop):
        """The values the ``break`` statements of ``loop`` give it."""
        return [
            node.value
            for node, inside_loop in walk_nodes(loop.body)
            if isinstance(node, BreakNode)
            and node.value is not None
            and (node.label == loop.label if node.label else not inside_loop)
        ]

    def infer_deferred_local_type(self, name, statements):
        """The type of the first value ``statements`` assign to the local ``name``, declared without one."""
        literal_type = None
        with self.inference_scope():
            for node, _inside_loop in walk_nodes(statements):
                if isinstance(node, LetNode) and isinstance(node.name, str):
                    if node.name == name:
                        break
                    self.infer_let_type(node)
                elif isinstance(node, ForNode):
                    self.infer_loop_variable_type(node)
                if not isinstance(node, AssignmentNode) or node.left != name:
                    continue
                value_type = self.infer_value_type(node.right)
                if _is_unsuffixed_numeric_literal(node.right):
                    literal_type = literal_type or value_type
                elif value_type:
                    return value_type
        return literal_type

    def infer_block_expression_value_type(self, expression):
        return self.infer_branch_value(expression)[1]

    def common_inferred_value_type(self, type_names):
        if not type_names or any(not type_name for type_name in type_names):
            return None

        first_type = self.normalize_receiver_type(type_names[0])
        if all(
            self.map_type(self.normalize_receiver_type(type_name))
            == self.map_type(first_type)
            for type_name in type_names
        ):
            return first_type

        first_resource_type = self.map_resource_receiver_type(first_type)
        if not isinstance(
            first_resource_type, str
        ) or not first_resource_type.startswith(self.RESOURCE_TYPE_PREFIXES):
            return None

        for type_name in type_names[1:]:
            resource_type = self.map_resource_receiver_type(type_name)
            if resource_type != first_resource_type:
                return None
        return first_type

    def infer_function_call_return_type(self, expression):
        if isinstance(expression.name, MemberAccessNode):
            return self.infer_impl_method_call_return_type(expression)

        raw_function_name = self.function_call_name(expression.name)
        if raw_function_name is None:
            return None
        arch_return_type = self.infer_spirv_arch_return_type(
            raw_function_name, expression.args
        )
        if arch_return_type is not None:
            return arch_return_type
        builtin_return_type = self.infer_builtin_function_return_type(
            raw_function_name,
            expression.args,
        )
        if builtin_return_type is not None:
            return builtin_return_type
        associated_return_type = self.infer_impl_associated_function_call_return_type(
            raw_function_name,
            expression.args,
        )
        if associated_return_type is not None:
            return associated_return_type
        default_value_type = self.default_value_type(raw_function_name, expression.args)
        if default_value_type is not None:
            return default_value_type

        function_name, explicit_type_args = self.split_function_type_arguments(
            raw_function_name
        )
        signature = self.lookup_user_function_signature(function_name)
        if signature is not None:
            return self.infer_user_function_call_return_type(
                signature,
                expression.args,
                explicit_type_args,
            )
        return self.lookup_user_function_return_type(
            function_name
        ) or self.tuple_struct_type(function_name)

    def tuple_struct_type(self, name):
        """``name`` where a call of it constructs a structure without field names."""
        struct = self.resolve_struct_type(name)
        members = self.struct_member_types.get(struct[0], {}) if struct else {}
        return name if "field0" in members else None

    def infer_impl_associated_function_call_return_type(self, function_name, args):
        match = self.lookup_impl_associated_function_match(function_name)
        if match is None:
            return None

        return self.infer_impl_associated_function_return_type(match, args)

    def infer_impl_method_call_return_type(self, expression):
        member_access = expression.name
        method_name = getattr(member_access, "member", None)
        element = self.indexed_element(expression)
        if element is not None:
            return self.infer_value_type(element)
        receiver_type = self.infer_value_type(member_access.object)
        builtin_return_type = self.image_method_value_type(
            receiver_type, method_name
        ) or self.infer_builtin_method_return_type(
            method_name, receiver_type, expression.args
        )
        if builtin_return_type is not None:
            return builtin_return_type

        # An external method cannot match a local impl. Formatting its untyped
        # receiver here recursively generates every prefix of a builder chain.
        # Closures can allocate names while formatting their parameters.
        receiver = member_access.object
        if (
            receiver_type is None
            and isinstance(receiver, FunctionCallNode)
            and isinstance(receiver.name, MemberAccessNode)
            and not any(isinstance(arg, ClosureNode) for arg in receiver.args)
            and not self.method_call_may_need_special_format(
                method_name, expression.args
            )
        ):
            return None
        obj = self.generate_expression(member_access.object)
        self.learn_receiver_type(obj, member_access.object)
        match = self.lookup_impl_method_receiver_match(obj, method_name)
        if match is None:
            return None

        return self.infer_impl_method_return_type(match, expression.args)

    def infer_builtin_function_return_type(self, function_name, args=None):
        if not isinstance(function_name, str):
            return None

        function_name = self.resolve_imported_module_path(function_name)
        primitive_bitcast_return_type = (
            self.infer_primitive_float_bitcast_associated_return_type(
                function_name,
                args,
            )
        )
        if primitive_bitcast_return_type is not None:
            return primitive_bitcast_return_type
        packing = self.packing_function(function_name)
        if packing is not None:
            return packing[1]

        if "::" in function_name:
            if self.acceleration_address_type(function_name) is not None:
                return "accelerationStructureEXT"
            library_type = self.infer_glam_library_associated_type(function_name, args)
            if library_type is not None:
                return library_type
            type_name, method_name = function_name.rsplit("::", 1)
            if method_name in {"new", "splat", "from"}:
                mapped_type = self.map_type(type_name)
                if mapped_type != type_name:
                    return mapped_type
            glam_type = self.infer_glam_associated_return_type(
                self.map_type(type_name), method_name, args
            )
            if glam_type is not None:
                return glam_type

        return self.VECTOR_CONSTRUCTOR_RETURN_TYPES.get(
            function_name.rsplit("::", 1)[-1]
        )

    def infer_builtin_method_return_type(self, method_name, receiver_type, args):
        library_type = self.infer_glam_library_method_type(
            method_name, receiver_type, args
        )
        if library_type is not None:
            return library_type
        glam_type = self.infer_glam_method_return_type(method_name, receiver_type, args)
        if glam_type is not None:
            return glam_type
        scalar_type = self.infer_scalar_method_type(method_name, receiver_type, args)
        if scalar_type is not None:
            return scalar_type
        if method_name == "extend" and len(args) == 1:
            return self.extended_vector_constructor(receiver_type)
        if not args and self.is_swizzle_member(method_name):
            return self.swizzled_type(receiver_type, method_name)
        if method_name == "truncate" and not args:
            return self.truncated_vector_constructor(receiver_type)
        if method_name in {"max_element", "min_element"} and not args:
            return self.vector_element_scalar_type(receiver_type)
        if method_name == "to_bits" and not args:
            bitcast_info = self.primitive_float_bitcast_info(receiver_type)
            if bitcast_info is not None:
                return bitcast_info["bits_type"]
        return None

    def infer_impl_method_return_type(self, match, arg_values):
        method = match["method"]
        return_type = match["method"].get("return_type")
        return_type = self.normalize_receiver_type(return_type, match["receiver_type"])
        substitutions = dict(match.get("substitutions") or {})
        generic_names = list(match.get("generic_names") or [])
        for generic_name in method.get("generic_names") or []:
            if generic_name not in generic_names:
                generic_names.append(generic_name)

        conflicts = set()
        for (_, param_type), arg in zip(
            self.method_value_params(method),
            arg_values,
        ):
            arg_type = self.infer_call_argument_type(arg)
            if arg_type is None:
                continue
            param_type = self.normalize_receiver_type(
                param_type,
                match["receiver_type"],
            )
            self.match_generic_type_parameters(
                param_type,
                arg_type,
                generic_names,
                substitutions,
                conflicts,
            )

        for generic_name in conflicts:
            substitutions.pop(generic_name, None)
        if substitutions:
            return_type = self.apply_type_substitutions(return_type, substitutions)
        return return_type

    def method_value_params(self, method):
        return [
            (name, param_type)
            for name, param_type in method.get("params", [])
            if not self.is_self_parameter(name, param_type)
        ]

    def method_has_self_parameter(self, method):
        return any(
            self.is_self_parameter(name, param_type)
            for name, param_type in method.get("params", [])
        )

    def is_self_parameter(self, name, param_type):
        return name == "self"

    def infer_impl_associated_function_return_type(self, match, arg_values):
        method = match["method"]
        return_type = method.get("return_type")
        return_type = self.normalize_receiver_type(return_type, match["receiver_type"])
        substitutions = dict(match.get("substitutions") or {})
        generic_names = list(match.get("generic_names") or [])
        method_generic_names = method.get("generic_names") or []
        for generic_name in method.get("generic_names") or []:
            if generic_name not in generic_names:
                generic_names.append(generic_name)

        conflicts = set()
        for generic_name, type_arg in zip(
            method_generic_names,
            match.get("method_type_args") or [],
        ):
            self.bind_generic_type_substitution(
                generic_name,
                type_arg,
                substitutions,
                conflicts,
            )

        for (_, param_type), arg in zip(
            self.method_value_params(method),
            arg_values,
        ):
            arg_type = self.infer_call_argument_type(arg)
            if arg_type is None:
                continue
            self.match_generic_type_parameters(
                param_type,
                arg_type,
                generic_names,
                substitutions,
                conflicts,
            )

        for generic_name in conflicts:
            substitutions.pop(generic_name, None)
        if substitutions:
            return_type = self.apply_type_substitutions(return_type, substitutions)
        return return_type

    def function_call_name(self, name):
        if isinstance(name, str):
            return name
        if isinstance(name, VariableNode):
            return name.name
        return None

    def split_function_type_arguments(self, function_name):
        if not isinstance(function_name, str):
            return function_name, []

        function_name = self.normalize_associated_type_path(function_name)
        generic = self.parse_generic_type(function_name)
        if generic is None:
            return function_name, []
        return generic

    def format_function_type_arguments(self, function_name, type_args):
        if not type_args:
            return function_name

        normalized_args = [
            self.normalize_unmapped_function_generic_argument(arg) for arg in type_args
        ]
        normalized_args = [arg for arg in normalized_args if arg]
        if not normalized_args:
            return function_name
        return f"{function_name}<{', '.join(normalized_args)}>"

    def normalize_unmapped_function_generic_argument(self, arg):
        normalized = self.normalize_lifetime_generic_argument(arg)
        function_pointer_type = self.map_function_pointer_type(normalized)
        if function_pointer_type is not None:
            return function_pointer_type

        raw_pointer_type = self.strip_raw_pointer_type(normalized)
        if raw_pointer_type != normalized:
            return f"ptr<{self.map_type(raw_pointer_type)}>"
        return normalized

    def lookup_user_function_signature(self, function_name):
        if not isinstance(function_name, str):
            return None

        function_name = self.resolve_imported_module_path(function_name)
        signature = self.function_type_signatures.get(function_name)
        if signature is not None:
            return signature

        current_module_function = self.current_module_user_function_name(function_name)
        if current_module_function is None:
            return None
        return self.function_type_signatures.get(current_module_function)

    def infer_user_function_call_return_type(
        self,
        signature,
        args,
        explicit_type_args=None,
    ):
        return_type = signature.get("return_type")
        if not return_type:
            return None

        generic_names = signature.get("generic_names") or []
        if not generic_names:
            return return_type

        substitutions = self.generic_call_substitutions(
            signature, args, explicit_type_args
        )
        if substitutions:
            return self.apply_type_substitutions(return_type, substitutions)
        return return_type

    def generic_call_substitutions(self, signature, args, explicit_type_args=None):
        """The type or constant that each generic parameter of ``signature`` has in a call with ``args``."""
        generic_names = signature.get("generic_names") or []
        # A call may leave out the lifetimes, which come first.
        named = [name for name in generic_names if not str(name).startswith("'")]
        substitutions = {}
        conflicts = set()
        for generic_name, type_arg in zip(named, explicit_type_args or []):
            self.bind_generic_type_substitution(
                generic_name,
                type_arg,
                substitutions,
                conflicts,
            )

        for (_, param_type), arg in zip(signature.get("params", []), args):
            arg_type = self.infer_call_argument_type(arg)
            if arg_type is None:
                continue
            self.match_generic_type_parameters(
                param_type,
                arg_type,
                generic_names,
                substitutions,
                conflicts,
            )

        for generic_name in conflicts:
            substitutions.pop(generic_name, None)
        return substitutions

    def infer_call_argument_type(self, arg):
        inferred_type = self.infer_value_type(arg)
        if inferred_type is not None:
            return inferred_type
        return self.lookup_value_type(self.generate_expression(arg))

    def match_generic_type_parameters(
        self,
        pattern_type,
        actual_type,
        generic_names,
        substitutions,
        conflicts,
    ):
        pattern_type = self.normalize_receiver_type(pattern_type)
        actual_type = self.normalize_receiver_type(actual_type)
        if not pattern_type or not actual_type:
            return

        if pattern_type in generic_names:
            self.bind_generic_type_substitution(
                pattern_type,
                actual_type,
                substitutions,
                conflicts,
            )
            return

        pattern_array = self.split_array_type(pattern_type)
        actual_array = self.split_array_type(actual_type)
        if pattern_array and actual_array:
            self.match_generic_type_parameters(
                pattern_array[0],
                actual_array[0],
                generic_names,
                substitutions,
                conflicts,
            )
            for size, actual_size in zip(
                re.findall(r"\[([^\]]*)\]", pattern_array[1]),
                re.findall(r"\[([^\]]*)\]", actual_array[1]),
            ):
                if size.strip() in generic_names and actual_size.strip():
                    self.bind_generic_type_substitution(
                        size.strip(), actual_size.strip(), substitutions, conflicts
                    )
            return

        for pattern_candidate in self.generic_type_match_candidates(pattern_type):
            pattern_generic = self.parse_generic_type(pattern_candidate)
            if pattern_generic is None:
                continue
            pattern_base, pattern_args = pattern_generic

            for actual_candidate in self.generic_type_match_candidates(actual_type):
                actual_generic = self.parse_generic_type(actual_candidate)
                if actual_generic is None:
                    continue
                actual_base, actual_args = actual_generic
                if not self.generic_type_bases_match(pattern_base, actual_base):
                    continue
                if len(pattern_args) != len(actual_args):
                    continue

                for pattern_arg, actual_arg in zip(pattern_args, actual_args):
                    self.match_generic_type_parameters(
                        pattern_arg,
                        actual_arg,
                        generic_names,
                        substitutions,
                        conflicts,
                    )
                return

    def bind_generic_type_substitution(
        self,
        generic_name,
        replacement,
        substitutions,
        conflicts,
    ):
        replacement = self.normalize_receiver_type(replacement)
        if not generic_name or not replacement or generic_name in conflicts:
            return

        existing = substitutions.get(generic_name)
        if existing is None or self.inferred_types_equivalent(existing, replacement):
            substitutions[generic_name] = replacement
            return

        conflicts.add(generic_name)
        substitutions.pop(generic_name, None)

    def generic_type_match_candidates(self, type_name):
        candidates = []

        def add_candidate(candidate):
            if candidate and candidate not in candidates:
                candidates.append(candidate)

        add_candidate(type_name)
        resolved = self.resolve_imported_module_path(type_name)
        add_candidate(resolved)
        alias_target = self.resolve_type_alias_target(type_name)
        add_candidate(alias_target)
        if alias_target is not None:
            add_candidate(self.resolve_imported_module_path(alias_target))
        return candidates

    def generic_type_bases_match(self, left, right):
        return any(
            left_name == right_name
            for left_name in self.type_lookup_names(left)
            for right_name in self.type_lookup_names(right)
        )

    def inferred_types_equivalent(self, left, right):
        if left == right:
            return True
        left_resource = self.map_resource_receiver_type(left)
        right_resource = self.map_resource_receiver_type(right)
        if left_resource == right_resource:
            return True
        return self.map_type(left) == self.map_type(right)

    def lookup_user_function_return_type(self, function_name):
        if not isinstance(function_name, str):
            return None

        function_name = self.resolve_imported_module_path(function_name)
        return_type = self.function_return_types.get(function_name)
        if return_type is not None:
            return return_type

        current_module_function = self.current_module_user_function_name(function_name)
        if current_module_function is None:
            return None
        return self.function_return_types.get(current_module_function)

    def lookup_expression_value_type(self, expression):
        parts = self.split_member_expression(expression)
        if not parts:
            return None

        current_type = self.lookup_indexed_expression_part_type(parts[0])
        for member_part in parts[1:]:
            if current_type is None:
                return None

            member_name, index_count = self.split_indexed_expression_part(member_part)
            if not member_name:
                return None

            current_type = self.lookup_struct_member_type(current_type, member_name)
            for _ in range(index_count):
                current_type = self.array_element_type(current_type)
                if current_type is None:
                    return None

        return current_type

    def lookup_indexed_expression_part_type(self, expression):
        root, index_count = self.split_indexed_expression_part(expression)
        if not root:
            return None

        if len(self.split_member_expression(root)) > 1:
            current_type = self.lookup_expression_value_type(root)
        else:
            current_type = self.lookup_direct_value_type(root)
            if current_type is None:
                current_type = self.infer_generated_call_return_type(root)

        for _ in range(index_count):
            current_type = self.array_element_type(current_type)
            if current_type is None:
                return None

        return current_type

    def infer_generated_call_return_type(self, expression):
        parsed = self.parse_generated_call_expression(expression)
        if parsed is None:
            return None

        function_name, args = parsed
        return_type = self.infer_generated_impl_method_return_type(
            function_name,
            args,
        )
        if return_type is not None:
            return return_type

        return_type = self.infer_generated_impl_associated_function_return_type(
            function_name,
            args,
        )
        if return_type is not None:
            return return_type

        function_name, explicit_type_args = self.split_function_type_arguments(
            function_name
        )
        signature = self.lookup_user_function_signature(function_name)
        if signature is not None:
            return self.infer_user_function_call_return_type(
                signature,
                args,
                explicit_type_args,
            )
        return self.lookup_user_function_return_type(function_name)

    def parse_generated_call_expression(self, expression):
        if not isinstance(expression, str) or not expression.endswith(")"):
            return None

        open_index = self.find_matching_call_open(expression)
        if open_index is None or open_index == 0:
            return None

        function_name = expression[:open_index].strip()
        if not function_name:
            return None

        args_text = expression[open_index + 1 : -1]
        args = self.split_generic_arguments(args_text)
        return function_name, args

    def find_matching_call_open(self, expression):
        depth = 0
        for index in range(len(expression) - 1, -1, -1):
            char = expression[index]
            if char == ")":
                depth += 1
            elif char == "(":
                depth -= 1
                if depth == 0:
                    return index
        return None

    def infer_generated_impl_method_return_type(self, function_name, args):
        if not args:
            return None

        for signature in self.impl_method_signatures.values():
            for method_name, method in signature["methods"].items():
                if function_name != f"{signature['call_prefix']}_{method_name}":
                    continue

                match = self.lookup_impl_method_receiver_match(args[0], method_name)
                if match is None:
                    return None
                return self.infer_impl_method_return_type(match, args[1:])

        return None

    def infer_generated_impl_associated_function_return_type(self, function_name, args):
        for signature in self.impl_method_signatures.values():
            for method_name, method in signature["methods"].items():
                if function_name != f"{signature['call_prefix']}_{method_name}":
                    continue
                if self.method_has_self_parameter(method):
                    continue

                match = {
                    "receiver_type": signature["struct_name"],
                    "call_prefix": signature["call_prefix"],
                    "method_name": method_name,
                    "generic_names": signature["generic_names"],
                    "method": method,
                    "substitutions": {},
                }
                return self.infer_impl_associated_function_return_type(match, args)

        return None

    def split_member_expression(self, expression):
        if not isinstance(expression, str):
            return []

        parts = []
        current = []
        depth = 0
        for char in expression:
            if char == "." and depth == 0:
                part = "".join(current).strip()
                if not part:
                    return []
                parts.append(part)
                current = []
                continue

            if char in "[({":
                depth += 1
            elif char in "])}":
                depth = max(0, depth - 1)
            current.append(char)

        part = "".join(current).strip()
        if part:
            parts.append(part)
        return parts

    def split_indexed_expression_part(self, expression):
        if not isinstance(expression, str):
            return "", 0

        root = expression.strip()
        index_count = 0
        while root.endswith("]"):
            open_index = self.find_matching_index_open(root)
            if open_index is None or open_index == 0:
                break
            root = root[:open_index].strip()
            index_count += 1

        return root, index_count

    def find_matching_index_open(self, expression):
        depth = 0
        for index in range(len(expression) - 1, -1, -1):
            char = expression[index]
            if char == "]":
                depth += 1
            elif char == "[":
                depth -= 1
                if depth == 0:
                    return index
        return None

    def array_element_type(self, type_name):
        if not type_name:
            return None

        normalized = self.normalize_receiver_type(type_name)
        array_parts = self.split_array_type(normalized)
        if array_parts:
            return array_parts[0] + inner_dimensions(array_parts[1])

        mapped = self.map_type(normalized)
        array_parts = self.split_array_type(mapped)
        if array_parts:
            return array_parts[0] + inner_dimensions(array_parts[1])

        # A storage-buffer slice parameter, which the importer types as a structured buffer.
        for candidate in (normalized, mapped):
            if isinstance(candidate, str):
                match = STRUCTURED_BUFFER_ELEMENT_RE.match(candidate.strip())
                if match is not None:
                    return match.group(1).strip()
        return None

    def lookup_struct_member_type(self, struct_type, member_name):
        if not struct_type or not member_name:
            return None

        struct_type = self.normalize_receiver_type(struct_type)
        array_parts = self.split_array_type(struct_type)
        if array_parts:
            struct_type = array_parts[0]

        elements = self.tuple_type_elements(struct_type)
        if elements is not None:
            index = str(member_name).removeprefix("field")
            if index.isdigit() and int(index) < len(elements):
                return self.normalize_receiver_type(elements[int(index)])
            return None

        resolved = self.resolve_struct_type(struct_type)
        if resolved is None:
            return None

        struct_name, substitutions = resolved
        members = self.struct_member_types.get(struct_name, {})
        member_type = members.get(member_name)
        if member_type is None and self.is_tuple_field_member(member_name):
            member_type = members.get(self.tuple_field_member_name(member_name))
        if member_type is None:
            return None

        if substitutions:
            member_type = self.apply_type_substitutions(member_type, substitutions)
        return self.normalize_receiver_type(member_type)

    def resolve_member_access_name(self, obj, member_name, node=None):
        member_base, type_args = self.split_function_type_arguments(member_name)
        if type_args:
            member_name = self.format_function_type_arguments(member_base, type_args)

        if not self.is_tuple_field_member(member_name):
            return member_name

        receiver_type = self.lookup_value_type(obj)
        if receiver_type is None and node is not None:
            receiver_type = self.infer_value_type(node)
        if receiver_type is None:
            return member_name

        field_name = self.tuple_field_member_name(member_name)
        tuple_elements = self.tuple_type_elements(
            receiver_type
        ) or self.split_tuple_type(receiver_type)
        if tuple_elements is not None and int(member_name) < len(tuple_elements):
            return field_name

        generic = self.parse_generic_type(receiver_type)
        if (
            generic is not None
            and generic[0] == "Tuple"
            and int(member_name) < len(generic[1])
        ):
            return field_name

        if self.lookup_struct_member_type(receiver_type, field_name) is None:
            return member_name
        return field_name

    def is_tuple_field_member(self, member_name):
        return isinstance(member_name, str) and member_name.isdigit()

    def tuple_field_member_name(self, member_name):
        return f"field{member_name}"

    def resolve_struct_type(self, type_name, seen=None):
        if not type_name:
            return None
        variant_type = self.variant_type(type_name)
        if variant_type is not None:
            return variant_type.name, {}
        seen = seen or set()
        generic = self.parse_generic_type(type_name)
        if generic is not None:
            base_name, args = generic
            for candidate in self.type_lookup_names(base_name):
                if candidate in self.struct_member_types:
                    generics = self.struct_generics.get(candidate, [])
                    if len(generics) != len(args):
                        continue
                    substitutions = dict(zip(generics, args))
                    return candidate, substitutions

                if candidate in seen:
                    continue

                alias = self.type_aliases.get(candidate)
                if alias is None:
                    continue

                alias_type = self.apply_alias_type_arguments(alias, args)
                if alias_type is None:
                    continue

                seen.add(candidate)
                resolved = self.resolve_struct_type(alias_type, seen)
                if resolved is not None:
                    return resolved
            return None

        for candidate in self.type_lookup_names(type_name):
            if candidate in self.struct_member_types:
                return candidate, {}

            if candidate in seen:
                continue

            alias = self.type_aliases.get(candidate)
            if alias is not None and not getattr(alias, "generics", None):
                seen.add(candidate)
                resolved = self.resolve_struct_type(alias.alias_type, seen)
                if resolved is not None:
                    return resolved

        return None

    def apply_alias_type_arguments(self, alias, args):
        generics = getattr(alias, "generics", None) or []
        if not generics:
            return alias.alias_type if not args else None
        if len(generics) != len(args):
            return None

        substitutions = {
            self.generic_parameter_name(generic): arg
            for generic, arg in zip(generics, args)
        }
        return self.apply_type_substitutions(alias.alias_type, substitutions)

    def apply_type_substitutions(self, type_name, substitutions):
        result = type_name
        for name, replacement in substitutions.items():
            result = self.replace_type_identifier(result, name, replacement)
        return result


def _is_unsuffixed_numeric_literal(expression):
    if isinstance(expression, UnaryOpNode) and expression.op == "-":
        expression = expression.operand
    if not isinstance(expression, str):
        return False
    match = RUST_NUMERIC_LITERAL_RE.match(expression.strip())
    return match is not None and not match.group("suffix")
