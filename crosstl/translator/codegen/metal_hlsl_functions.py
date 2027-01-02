"""Metal emission of HLSL function and program-scope semantics.

HLSL passes ``out``/``inout`` arguments by copy-in/copy-out and value arrays
by value, allows static globals with run-time initializers, and lets programs
use names that Metal parses as keywords. These members lower that to Metal:
reference parameters with argument write-backs, thread-private globals passed
to the functions that use them, value-array parameter copies, renaming of
program identifiers that collide with Metal keywords, and the compute-only
program check.
"""

import re
from copy import deepcopy

from ...backend.common_ast import AssignmentNode as BackendAssignmentNode
from ...backend.common_ast import ReturnNode as BackendReturnNode
from ...backend.common_ast import VariableNode as BackendVariableNode
from ..ast import (
    ArrayAccessNode,
    ArrayLiteralNode,
    ArrayType,
    AssignmentNode,
    ASTNode,
    BinaryOpNode,
    ConstantNode,
    FunctionCallNode,
    IdentifierNode,
    MemberAccessNode,
    ParameterNode,
    PointerAccessNode,
    PointerType,
    ReturnNode,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
)
from ..refusals import MetalRefusal
from ..semantics.host_constant_queries import DEFINED_QUERY
from ..semantics.hub_types import is_pure_callee
from .array_utils import format_c_style_array_declaration, split_array_type_suffix
from .glsl_written_globals import written_unqualified_global_ids
from .metal_keyword_identifiers import METAL_UNDECLARABLE_NAMES
from .metal_reference_argument_aliasing import metal_reference_argument_aliases
from .metal_reference_parameters import (
    binds_address_space_reference,
    has_parameter_value_type,
)
from .metal_refusals import MetalLoweringRefused
from .stage_utils import (
    function_stage_name,
    normalize_stage_name,
    should_emit_qualified_function,
    stage_matches,
)


class MetalHlslFunctionMixin:
    """HLSL function-call and program-scope members of ``MetalCodeGen``."""

    METAL_VECTOR_COMPONENT_NAMES = frozenset("xyzwrgba")

    def metal_reference_parameter_qualifier(self, call, index):
        """Return ``out``/``inout`` when a user call writes through argument ``index``."""
        func_name = self.function_call_name(call)
        if not isinstance(func_name, str):
            return None
        overloads = self.function_overloads_by_name.get(func_name, [])
        if not overloads:
            return None
        arguments = getattr(call, "args", []) or []
        arity = len(arguments)
        qualifiers = set()
        for overload in overloads:
            params = (
                getattr(overload, "parameters", getattr(overload, "params", [])) or []
            )
            if len(params) != arity:
                if not self.metal_user_function_accepts_argument_count(overload, arity):
                    continue
            qualifiers.add(self._metal_reference_qualifier(params[index]))
        if len(qualifiers) < 2:
            return qualifiers.pop() if qualifiers else None

        # A temporary would turn a literal or read-only input into a
        # writable lvalue and could select a different overload.
        argument = arguments[index]
        if None in qualifiers and not self._metal_writeback_storage(argument):
            return None

        # Without a temporary a device element cannot bind a thread
        # reference, so Metal may call the value overload and lose a store.
        candidates = self._metal_reference_candidates(func_name, arguments)
        if len(candidates) == 1:
            function = candidates[0]
            params = getattr(function, "parameters", getattr(function, "params", []))
            return self._metal_reference_qualifier(params[index])
        if None in qualifiers and self._metal_reference_needs_conversion(
            argument, candidates, index
        ):
            return None
        raise MetalRefusal(
            f"Metal cannot determine whether argument {index + 1} of "
            f"'{func_name}' requires a reference copy across overloads"
        )

    def _metal_reference_candidates(self, name, arguments):
        candidates = self.metal_call_overload_candidates(name, arguments)
        if len(candidates) < 2:
            return candidates
        # The shorter forwarding overload supplies omitted defaults.
        # Do not count it and its original declaration as two matches.
        exact = [
            fn
            for fn in candidates
            if len(getattr(fn, "parameters", getattr(fn, "params", [])) or [])
            == len(arguments)
        ]
        if exact and len(exact) != len(candidates):
            types = [
                self.map_type(t) if t is not None else None
                for t in map(self.expression_result_type, arguments)
            ]
            matching = [
                fn
                for fn in exact
                if self.metal_overload_matches_argument_types(fn, types)
            ]
            if len(matching) == 1:
                return matching
        return candidates

    def _metal_reference_qualifier(self, parameter):
        names = self.parameter_qualifier_names(parameter)
        return "inout" if "inout" in names else "out" if "out" in names else None

    def _metal_writeback_storage(self, argument):
        root = self.metal_argument_storage_root(argument)
        if isinstance(root, UnaryOpNode):
            if root.op != "*":
                return False
        elif not isinstance(
            root, (IdentifierNode, VariableNode, ParameterNode, PointerAccessNode, str)
        ):
            return False
        if self.argument_address_space(argument) == "constant":
            return False
        member = self._metal_member_pointer_writable(argument)
        if member is not None:
            return member
        name = self.assignment_target_root_name(argument)
        return (
            not self._metal_readonly_raw_buffer_store(argument, name)
            and self._metal_readonly_parameter_store_reason(argument, name) is None
        )

    def _metal_reference_needs_conversion(self, argument, candidates, index):
        """A mutable reference cannot bind a numeric conversion."""
        actual = self.expression_result_type(argument)
        if actual is None:
            return False
        actual = self.map_type(actual)
        for function in candidates:
            params = getattr(function, "parameters", getattr(function, "params", []))
            param = params[index]
            if self._metal_reference_qualifier(param) is not None:
                expected = self.parameter_raw_type(param)
                if expected is None or self.map_type(expected) == actual:
                    return False
        return True

    def metal_argument_binds_parameter_reference(self, expr, parameter):
        """Whether an lvalue can bind to the reference ``parameter`` lowers to.

        An ``out``/``inout`` parameter without an address-space qualifier is a
        ``thread T&``. A qualified one (``inout device int``) is a reference in
        that address space, which binds a whole lvalue rooted in a variable of
        the same address space; anything else goes through a temporary.
        """
        address_space = self.normalized_address_space(
            self.parameter_address_space(parameter, default="thread")
        )
        if address_space in {None, "thread"}:
            return self.metal_argument_binds_thread_reference(expr)
        if not self.metal_argument_is_whole_storage_lvalue(expr):
            return False
        return (
            self.normalized_address_space(self.argument_address_space(expr))
            == address_space
        )

    def metal_argument_storage_root(self, expr):
        node = expr
        while isinstance(node, (MemberAccessNode, ArrayAccessNode)):
            node = node.object if isinstance(node, MemberAccessNode) else node.array
        return node

    def metal_argument_is_whole_storage_lvalue(self, expr):
        """Whether ``expr`` names addressable storage: no vector component or converted layout member."""
        node = expr
        while isinstance(node, (MemberAccessNode, ArrayAccessNode)):
            if isinstance(node, MemberAccessNode):
                layout_member = self.metal_hlsl_layout_member(node)
                if layout_member is not None and layout_member.converted:
                    return False
                object_type = self.map_type(self.expression_result_type(node.object))
                member = str(node.member)
                if (
                    member
                    and set(member) <= self.METAL_VECTOR_COMPONENT_NAMES
                    and self.vector_component_type(object_type) is not None
                    and not self.is_matrix_value_type(object_type)
                ):
                    return False
                node = node.object
            else:
                array_type = self.map_type(self.expression_result_type(node.array))
                if self.vector_value_width(array_type) is not None:
                    return False
                node = node.array
        return True

    def metal_argument_binds_thread_reference(self, expr):
        """Whether an lvalue can bind to a ``thread T&`` parameter directly.

        Locals and parameters live in the thread address space, as do their
        struct fields and array elements. Vector components, buffer elements,
        threadgroup or constant data and resource texels need a temporary.
        """
        if not self.metal_argument_is_whole_storage_lvalue(expr):
            return False
        name = self.expression_name(self.metal_argument_storage_root(expr))
        if not isinstance(name, str) or name not in self.local_variable_types:
            return False
        # A local structure may hold a pointer into a device buffer.
        if self.argument_address_space(expr) != "thread":
            return False
        local_type = self.type_name_string(self.local_variable_types.get(name))
        return not (
            local_type
            and (
                self.is_structured_buffer_type(local_type)
                or "*" in str(local_type)
                or local_type.startswith(("device ", "constant ", "threadgroup "))
            )
        )

    def metal_expression_is_side_effect_free(self, expr):
        if id(expr) in self.metal_sequenced_call_ids:
            # A call evaluated in place with its copies (metal_reference_sequenced_calls).
            return False
        if id(expr) in self.metal_argument_substitutions:
            # Already evaluated into a local.
            return True
        for node in self.iter_ast_nodes(expr):
            if isinstance(node, AssignmentNode):
                return False
            if isinstance(node, FunctionCallNode) and not self.is_value_function(
                self.function_call_name(node)
            ):
                return False
            if isinstance(node, UnaryOpNode) and str(
                getattr(node, "op", getattr(node, "operator", ""))
            ) in {"++", "--"}:
                return False
        return True

    def is_value_function(self, name):
        """Whether ``name`` is a conversion or a built-in function that only computes a value."""
        declared = getattr(self, "function_overloads_by_name", None) or {}
        return bool(name) and name not in declared and is_pure_callee(name)

    def metal_statement_evaluated_expressions(self, stmt):
        """Expressions a simple statement evaluates exactly once."""
        if isinstance(stmt, (VariableNode, BackendVariableNode)):
            return [getattr(stmt, "initial_value", None)]
        if isinstance(stmt, (AssignmentNode, BackendAssignmentNode)):
            return [
                getattr(stmt, "target", getattr(stmt, "left", None)),
                getattr(stmt, "value", getattr(stmt, "right", None)),
            ]
        if isinstance(stmt, FunctionCallNode):
            return [stmt]
        if "ExpressionStatementNode" in type(stmt).__name__:
            return [getattr(stmt, "expression", None)]
        if isinstance(stmt, (ReturnNode, BackendReturnNode)):
            return [getattr(stmt, "value", None)]
        return []

    def metal_reference_argument_writebacks(self, stmt, conditional_calls=None):
        """Find reference arguments that need copy-in/copy-out temporaries.

        A call that copies arguments in a conditionally evaluated operand (the right operand of ``&&`` or ``||``,
        an arm of ``?:``) is appended to ``conditional_calls``; it must be evaluated in place
        (:mod:`.metal_reference_sequenced_calls`). Without that list such a call is refused.
        """
        if not getattr(self, "function_overloads_by_name", None):
            return []
        writebacks = []
        visited = set()

        def visit(expr, conditional):
            if expr is None or isinstance(expr, (str, int, float, bool)):
                return
            if id(expr) in self.metal_argument_substitutions:
                # Already evaluated into a local, with its own copies.
                return
            if isinstance(expr, (list, tuple)):
                for item in expr:
                    visit(item, conditional)
                return
            # CrossGL nodes keep legacy alias attributes (``left``/``target``,
            # ``args``/``arguments``); visit each node once.
            if id(expr) in visited:
                return
            visited.add(id(expr))
            if isinstance(expr, BinaryOpNode):
                visit(expr.left, conditional)
                operator = self.map_operator(getattr(expr, "op", ""))
                visit(expr.right, conditional or operator in {"&&", "||"})
                return
            if isinstance(expr, TernaryOpNode):
                visit(expr.condition, conditional)
                visit(expr.true_expr, True)
                visit(expr.false_expr, True)
                return
            if isinstance(expr, FunctionCallNode):
                args = list(getattr(expr, "args", []) or [])
                for index, argument in enumerate(args):
                    qualifier = self.metal_reference_parameter_qualifier(expr, index)
                    parameter = (
                        None
                        if qualifier is None
                        else self.metal_reference_argument_parameter(expr, index)
                    )
                    binds = parameter is not None and (
                        self.metal_argument_binds_parameter_reference(
                            argument, parameter
                        )
                    )
                    # Only a thread T& lowered from copy-in/copy-out can alias; a
                    # qualified reference (inout device T) aliases as the source intends.
                    aliased = (
                        binds
                        and self.normalized_address_space(
                            self.parameter_address_space(parameter, default="thread")
                        )
                        in {None, "thread"}
                        and metal_reference_argument_aliases(
                            self, expr, index, parameter
                        )
                    )
                    if parameter is None or (binds and not aliased):
                        visit(argument, conditional)
                        continue
                    space = self.normalized_address_space(
                        self.parameter_address_space(parameter, default="thread")
                    )
                    if space not in {None, "thread"}:
                        # A thread temporary cannot bind a reference in another address space.
                        raise MetalRefusal(
                            f"Metal cannot bind this argument to the {space} reference "
                            f"parameter of '{self.function_call_name(expr)}': it is not "
                            f"whole {space} storage"
                        )
                    if conditional and conditional_calls is not None:
                        if not any(expr is call for call in conditional_calls):
                            conditional_calls.append(expr)
                    elif conditional:
                        what = (
                            "an lvalue that other accesses during the call alias"
                            if binds
                            else "a non-thread lvalue"
                        )
                        raise MetalLoweringRefused(
                            [
                                f"{what} passed to the {qualifier} parameter of "
                                f"'{self.function_call_name(expr)}' in a conditionally "
                                "evaluated expression: Metal copies it through a thread "
                                "temporary around the whole statement"
                            ]
                        )
                    if not self.metal_expression_is_side_effect_free(argument):
                        raise MetalRefusal(
                            "Metal reference argument of "
                            f"'{self.function_call_name(expr)}' must be free of "
                            "side effects to be copied in and out"
                        )
                    writebacks.append((argument, qualifier, parameter))
                    visit(argument, conditional)
                return
            for key, child in getattr(expr, "__dict__", {}).items():
                if key in {"parent", "annotations"}:
                    continue
                if isinstance(child, ASTNode) or isinstance(child, (list, tuple)):
                    visit(child, conditional)

        for expression in self.metal_statement_evaluated_expressions(stmt):
            visit(expression, False)
        if writebacks and isinstance(stmt, (ReturnNode, BackendReturnNode)):
            raise MetalRefusal(
                "Metal cannot copy a reference argument back after a return "
                "statement; assign the call result to a local first"
            )
        return writebacks

    def metal_reference_argument_parameter(self, call, index):
        """Return the parameter that Metal lowers to a ``thread T&`` reference.

        Array and pointer parameters are Metal pointers rather than references:
        the callee writes through the argument, so it needs no temporary.
        """
        name = self.function_call_name(call)
        overloads = self.function_overloads_by_name[name]
        if len(overloads) > 1:
            # The temporary must match the selected reference, including
            # half and bfloat overloads with identical arity and qualifiers.
            overloads = self._metal_reference_candidates(name, call.args)
        overload = overloads[0]
        parameter = list(
            getattr(overload, "parameters", getattr(overload, "params", [])) or []
        )[index]
        raw_type = self.parameter_raw_type(parameter)
        if isinstance(raw_type, PointerType) or self.is_array_type_node(raw_type):
            return None
        # A qualified parameter (``inout device float v``) is a reference in its
        # address space; metal_argument_binds_parameter_reference decides whether
        # the argument binds it in place, and a mismatch is refused.
        return parameter

    def generate_statement_with_argument_writebacks(self, stmt, indent, writebacks):
        """Emit a statement whose reference arguments use copy-in/copy-out.

        CrossGL ``out``/``inout`` parameters have copy-in/copy-out semantics,
        while Metal lowers them to ``thread T&``, which cannot bind buffer
        elements, threadgroup data or vector components. Each such argument is
        copied into a thread temporary before the statement (``inout``) and
        stored back after it, preserving the source semantics.
        """
        indent_str = "    " * indent
        prologue = ""
        epilogue = ""
        substitutions = {}
        for argument, qualifier, parameter in writebacks:
            self.metal_writeback_temporary_count += 1
            name = f"__crossgl_ref{self.metal_writeback_temporary_count}"
            raw_type = getattr(
                parameter, "param_type", getattr(parameter, "vtype", None)
            )
            declared_type = self.map_type(self.type_name_string(raw_type))
            source = self.generate_expression(argument)
            if qualifier == "inout":
                prologue += f"{indent_str}{declared_type} {name} = {source};\n"
            else:
                prologue += f"{indent_str}{declared_type} {name};\n"
            substitutions[id(argument)] = name
            # A GLSL buffer block held as bytes is read through a const pointer, so its element is stored back
            # through the block's own store (which also refuses a readonly block).
            block_store = self.generate_glsl_buffer_block_store(argument, name, "=")
            if block_store is not None:
                epilogue += self.generate_statement_code(block_store, indent)
                continue
            target, value = source, name
            layout_store = self.metal_hlsl_layout_store_target(argument)
            if layout_store is not None:
                # Buffer storage whose reads convert (packed vectors, booleans held as uints) is stored back
                # through its own type.
                target, write_conversion = layout_store
                if write_conversion:
                    value = f"{write_conversion}({name})"
            epilogue += f"{indent_str}{target} = {value};\n"
        previous = self.metal_argument_substitutions
        self.metal_argument_substitutions = {**previous, **substitutions}
        self.metal_writeback_statement_ids.add(id(stmt))
        try:
            body = self.generate_statement(stmt, indent)
        finally:
            self.metal_writeback_statement_ids.discard(id(stmt))
            self.metal_argument_substitutions = previous
        return prologue + body + epilogue

    def collect_metal_runtime_initialized_constants(self, global_vars):
        """Program constants whose initializers Metal cannot evaluate statically.

        A Metal program-scope ``constant`` needs a constant expression; calls to
        functions (``cos``, ``asfloat``...) would require a global constructor,
        which Metal rejects when the library is linked. Such a constant, and
        any constant initialized from one, becomes an accessor function.
        """
        names = set()
        for node in global_vars or []:
            if not isinstance(node, VariableNode):
                continue
            name = self.metal_variable_name(node)
            initial_value = getattr(node, "initial_value", None)
            if not name or initial_value is None:
                continue
            qualifiers = {
                str(qualifier).lower()
                for qualifier in getattr(node, "qualifiers", []) or []
            }
            if not qualifiers & {"const", "constant"}:
                continue
            if qualifiers & {"uniform", "extern", "device", "threadgroup"}:
                continue
            if self.is_program_scope_groupshared_global(node):
                continue
            vtype = self.type_name_string(getattr(node, "vtype", None))
            if (
                not vtype
                or "[" in vtype
                or self.is_array_type_node(getattr(node, "vtype", None))
            ):
                continue
            if (
                self.is_texture_or_image_resource_type(vtype)
                or self.is_sampler_type(vtype)
                or self.is_structured_buffer_type(vtype)
            ):
                continue
            if self.metal_initializer_requires_evaluation(initial_value, names):
                names.add(name)
        return names

    def metal_initializer_requires_evaluation(self, expr, runtime_constants):
        for node in self.iter_ast_nodes(expr):
            if isinstance(node, FunctionCallNode):
                callee = self.function_call_name(node)
                if isinstance(callee, str) and (
                    self.is_builtin_value_constructor_type(callee)
                    or callee in self.structs_by_name
                    or callee == DEFINED_QUERY
                ):
                    continue
                return True
            if isinstance(node, IdentifierNode) and node.name in runtime_constants:
                return True
        return False

    def is_metal_thread_private_global(self, node):
        """A mutable ``static`` program-scope value, or an unqualified one the program writes: one copy per thread."""
        if not isinstance(node, VariableNode):
            return False
        qualifiers = {
            str(qualifier).lower()
            for qualifier in getattr(node, "qualifiers", []) or []
        }
        if "static" not in qualifiers and not self.is_metal_written_global(node):
            return False
        if qualifiers & {"const", "constant", "uniform", "extern"}:
            return False
        if self.is_program_scope_groupshared_global(node):
            return False
        vtype = self.type_name_string(getattr(node, "vtype", None))
        if not vtype:
            return False
        return not (
            self.is_texture_or_image_resource_type(vtype)
            or self.is_sampler_type(vtype)
            or self.is_structured_buffer_type(vtype)
        )

    def is_metal_written_global(self, node):
        """An unqualified value some function writes (``var<private>``, a plain GLSL global), not a host-set one."""
        return id(node) in self.metal_written_global_ids and not getattr(
            node, "attributes", None
        )

    def collect_metal_lowered_thread_private_globals(
        self, ast, target_stage, global_vars, all_functions
    ):
        """Give every invocation its own copy of each thread-private global.

        Metal program-scope variables live in the constant address space, so a
        per-thread mutable global becomes a value-initialized local of every
        entry that reaches it. Helper functions that reach it, directly or
        through calls, receive the entry's copy as a ``thread`` reference
        parameter appended to their signature and to every call site. Globals
        that a function shadows with a parameter or local of the same name, or
        whose type cannot be passed by reference, stay global and keep their
        diagnostic.
        """
        self.metal_forwarded_thread_private_globals = {}
        self.metal_written_global_ids = written_unqualified_global_ids(ast)
        candidates = [
            node
            for node in global_vars or []
            if self.is_metal_thread_private_global(node)
        ]
        if not candidates:
            return {}, set()
        entries = self.metal_program_scope_groupshared_stage_entries(ast, target_stage)
        entry_ids = {id(func) for _stage_name, func, _stage_locals in entries}
        helpers = [
            func
            for func in all_functions or []
            if id(func) not in entry_ids and getattr(func, "name", None)
        ]
        helper_calls = {}
        for func in helpers:
            helper_calls.setdefault(func.name, set()).update(
                self.called_user_function_names(func)
            )
        lowered_by_function = {}
        lowered_ids = set()
        for node in candidates:
            name = self.metal_variable_name(node)
            if not name:
                continue
            reaching_helpers = {
                func.name
                for func in helpers
                if self.metal_function_uses_global(func, name)
            }
            changed = True
            while changed:
                changed = False
                for helper_name, calls in helper_calls.items():
                    if helper_name not in reaching_helpers and (
                        calls & reaching_helpers
                    ):
                        reaching_helpers.add(helper_name)
                        changed = True
            reference_parameter = None
            if reaching_helpers:
                reference_parameter = self.metal_thread_private_reference_parameter(
                    node, name
                )
                if reference_parameter is None or any(
                    name in self.metal_function_declared_names(func)
                    for func in helpers
                    if func.name in reaching_helpers
                ):
                    continue
            used_entries = []
            blocked = False
            for _stage_name, func, stage_locals in entries:
                if not (
                    self.metal_function_uses_global(func, name)
                    or self.called_user_function_names(func) & reaching_helpers
                ):
                    continue
                if name in self.metal_entry_local_names(func, stage_locals):
                    blocked = True
                    break
                used_entries.append(func)
            if blocked:
                continue
            for helper_name in sorted(reaching_helpers):
                self.metal_forwarded_thread_private_globals.setdefault(
                    helper_name, []
                ).append((name, reference_parameter, getattr(node, "vtype", None)))
            lowered = deepcopy(node)
            lowered.qualifiers = [
                qualifier
                for qualifier in getattr(lowered, "qualifiers", []) or []
                if str(qualifier).lower() != "static"
            ]
            if getattr(lowered, "initial_value", None) is None:
                # Source thread-private globals start zeroed for each thread.
                lowered.initial_value = ArrayLiteralNode([])
            for func in used_entries:
                lowered_by_function.setdefault(id(func), []).append(lowered)
            lowered_ids.add(id(node))
        return lowered_by_function, lowered_ids

    def metal_function_uses_global(self, func, name):
        """A parameter hides a global for the entire function body."""
        if not self.node_uses_identifier(getattr(func, "body", []), name):
            return False
        parameters = getattr(func, "parameters", getattr(func, "params", []))
        return not any(self.metal_variable_name(p) == name for p in parameters or ())

    def metal_function_declared_names(self, func):
        names = {
            getattr(param, "name", None)
            for param in getattr(func, "parameters", getattr(func, "params", [])) or []
            if getattr(param, "name", None)
        }
        return names | self.metal_entry_local_names(func)

    def metal_thread_private_reference_parameter(self, node, name):
        """Return a ``thread`` reference declaration for a forwarded global."""
        vtype = getattr(node, "vtype", None)
        sizes = []
        while isinstance(vtype, ArrayType):
            size = getattr(vtype, "size", None)
            if size is None:
                return None
            sizes.append(self.expression_to_string(size))
            vtype = vtype.element_type
        type_name = self.type_name_string(vtype)
        if not type_name or "[" in type_name:
            return None
        mapped_type = self.map_type(type_name)
        if not mapped_type:
            return None
        if sizes:
            suffix = "".join(f"[{size}]" for size in sizes)
            return f"thread {mapped_type} (&{name}){suffix}"
        return f"thread {mapped_type}& {name}"

    def append_required_thread_private_global_parameters(self, params_str, func_name):
        forwarded = getattr(self, "metal_forwarded_thread_private_globals", {}).get(
            func_name, []
        )
        if not forwarded:
            return params_str
        declarations = [declaration for _name, declaration, _vtype in forwarded]
        for name, declaration, vtype in forwarded:
            self.local_variable_types[name] = self.type_name_string(vtype)
            # A forwarded threadgroup variable keeps its address space, so a reference argument
            # taken from it is copied in and out rather than bound to a thread reference.
            self.current_address_space_variables[name] = declaration.split(" ", 1)[0]
        if params_str:
            return f"{params_str}, {', '.join(declarations)}"
        return ", ".join(declarations)

    def required_function_thread_private_global_argument_names(self, func_name):
        return [
            name
            for name, _declaration, _vtype in getattr(
                self, "metal_forwarded_thread_private_globals", {}
            ).get(func_name, [])
        ]

    def metal_generated_companion_name(self, base_name):
        """A deterministic generated name that no program identifier uses."""
        used = getattr(self, "metal_program_identifier_names", set())
        candidate = base_name
        while candidate in used:
            candidate = f"{candidate}_"
        return candidate

    METAL_RESERVED_PROGRAM_IDENTIFIERS = (
        frozenset(
            {
                "kernel",
                "vertex",
                "fragment",
                "device",
                "constant",
                "thread",
                "threadgroup",
                "threadgroup_imageblock",
                "ray_data",
                "object_data",
            }
        )
        | METAL_UNDECLARABLE_NAMES
    )

    def rename_metal_reserved_program_identifiers(self, ast):
        """Rename program-scope variables spelled like Metal keywords.

        Program-scope resources, values and shader-scope constants become
        entry parameters or declarations whose names Metal parses as keywords.
        Every declaration and reference with the name is renamed on a copy of
        the AST.
        """
        reserved = {
            getattr(node, "name", None)
            for node in [
                *(getattr(ast, "global_variables", []) or []),
                *(getattr(ast, "constants", []) or []),
            ]
        } & self.METAL_RESERVED_PROGRAM_IDENTIFIERS
        for cbuffer in getattr(ast, "cbuffers", []) or []:
            for member in getattr(cbuffer, "members", []) or []:
                if (
                    getattr(member, "name", None)
                    in self.METAL_RESERVED_PROGRAM_IDENTIFIERS
                ):
                    reserved.add(member.name)
        if not reserved:
            return ast
        ast = deepcopy(ast)
        used = self.collect_metal_program_identifier_names(ast)
        renames = {}
        for name in sorted(reserved):
            candidate = f"{name}_"
            while candidate in used:
                candidate = f"{candidate}_"
            used.add(candidate)
            renames[name] = candidate
        # A callee such as ``half(1.0)`` names a type or function, not the
        # renamed variable.
        callees = {
            id(node.function)
            for node in self.iter_unique_ast_nodes(ast)
            if isinstance(node, FunctionCallNode)
        }
        for node in self.iter_unique_ast_nodes(ast):
            if id(node) in callees:
                continue
            if isinstance(
                node, (IdentifierNode, VariableNode, ParameterNode, ConstantNode)
            ):
                new_name = renames.get(getattr(node, "name", None))
                if new_name is not None:
                    node.name = new_name
        return ast

    def collect_metal_program_identifier_names(self, ast):
        names = set()
        for node in self.iter_unique_ast_nodes(ast):
            name = getattr(node, "name", None)
            if isinstance(name, str):
                names.add(name)
        return names

    # Builtins whose arguments are written through output references.
    METAL_VALUE_ARRAY_WRITING_BUILTINS = frozenset({"frexp", "modf", "sincos"})

    def metal_value_array_parameter_dimensions(self, raw_param_type, node, mapped):
        """Return the dimension texts of a copyable ``in`` array parameter.

        An ``in`` array parameter has value semantics: writes inside the
        function must not reach the caller's array. Metal array parameters
        decay to pointers, so such a parameter is received under another name
        and copied into a local array that keeps the source name.
        """
        if not self.is_array_type_node(raw_param_type):
            return None
        if "in" not in self.parameter_qualifier_names(node):
            return None
        if self.resource_array_parameter(raw_param_type, node) is not None:
            return None
        if self.is_structured_buffer_type(raw_param_type):
            return None
        if self.array_indirect_element_type_node(raw_param_type) is not None:
            return None
        _base_type, suffix = split_array_type_suffix(mapped)
        dimensions = re.findall(r"\[([^\[\]]*)\]", suffix)
        if not dimensions or any(not dimension.strip() for dimension in dimensions):
            return None
        return [dimension.strip() for dimension in dimensions]

    def metal_value_array_parameter_is_mutated(self, func, name):
        """Return whether a function body may write to the array ``name``."""
        for node in self.iter_ast_nodes(getattr(func, "body", None)):
            if isinstance(node, AssignmentNode):
                target = getattr(node, "target", getattr(node, "left", None))
                if self.assignment_target_root_name(target) == name:
                    return True
            elif isinstance(node, UnaryOpNode):
                if getattr(node, "operator", None) in {
                    "++",
                    "--",
                    "&",
                } and (self.assignment_target_root_name(node.operand) == name):
                    return True
            elif isinstance(node, FunctionCallNode):
                if self.metal_call_may_write_argument_root(node, name):
                    return True
        return False

    def metal_call_may_write_argument_root(self, call, name):
        callee_name = self.function_call_name(call)
        arguments = list(
            getattr(call, "arguments", None) or getattr(call, "args", None) or []
        )
        overloads = (
            self.function_overloads_by_name.get(callee_name, []) if callee_name else []
        )
        for index, argument in enumerate(arguments):
            if self.assignment_target_root_name(argument) != name:
                continue
            if callee_name in self.METAL_VALUE_ARRAY_WRITING_BUILTINS:
                return True
            for callee in overloads:
                parameters = list(
                    getattr(callee, "parameters", getattr(callee, "params", [])) or []
                )
                if index >= len(parameters):
                    continue
                qualifiers = self.parameter_qualifier_names(parameters[index])
                if qualifiers & {"out", "inout"}:
                    return True
                if self.is_array_type_node(
                    self.parameter_raw_type(parameters[index])
                ) and not qualifiers & {"in", "const", "constant"}:
                    # A pointer-like array parameter may write the caller's
                    # elements, which here are the elements of the copy.
                    return True
        return False

    def metal_value_array_input_name(self, name, reserved_names):
        candidate = f"{name}_crosstl_input"
        suffix = 2
        while candidate in reserved_names:
            candidate = f"{name}_crosstl_input{suffix}"
            suffix += 1
        return candidate

    def metal_value_array_copy_statements(self, mapped, name, input_name, dimensions):
        indices = [f"crosstl_{name}_i{level}" for level in range(len(dimensions))]
        subscript = "".join(f"[{index}]" for index in indices)
        statement = f"{name}{subscript} = {input_name}{subscript};"
        for level in reversed(range(len(dimensions))):
            index = indices[level]
            statement = (
                f"for (int {index} = 0; {index} < int({dimensions[level]}); "
                f"++{index}) {{ {statement} }}"
            )
        return [f"{format_c_style_array_declaration(mapped, name)};", statement]

    def generate_function_value_argument(self, func_name, index, arg, param_type):
        """Render a user-function argument with source implicit conversions.

        Only unambiguous calls convert: the function has one overload and the
        parameter is passed by value.
        """
        if (
            param_type is None
            or len(self.function_overloads_by_name.get(func_name, [])) != 1
        ):
            return self.generate_expression(arg)
        if self.metal_reference_parameter_qualifier_for(func_name, index) is not None:
            return self.generate_expression(arg)
        if binds_address_space_reference(
            self, func_name, index
        ) and has_parameter_value_type(self, arg, param_type):
            # The parameter is a `constant T&` or `device T&` reference, which binds
            # the argument itself; a conversion would leave no object to bind.
            return self.generate_expression(arg)
        return self.generate_expression_with_expected(arg, param_type)

    def is_metal_bfloat_user_call(self, expr):
        """Whether ``expr`` calls a user function whose result is bfloat."""
        if not isinstance(expr, FunctionCallNode):
            return False
        if self.function_call_name(expr) not in self.user_function_names:
            return False
        result_type = self.expression_result_type(expr)
        return result_type is not None and self.map_type(result_type) == "bfloat"

    def metal_reference_parameter_qualifier_for(self, func_name, index):
        overloads = self.function_overloads_by_name.get(func_name, [])
        if len(overloads) != 1:
            return None
        params = list(
            getattr(overloads[0], "parameters", getattr(overloads[0], "params", []))
            or []
        )
        if index >= len(params):
            return None
        return self._metal_reference_qualifier(params[index])

    def metal_program_is_compute_only(self, ast, target_stage):
        stage_names = set()
        for stage_type, stage in (getattr(ast, "stages", {}) or {}).items():
            stage_name = normalize_stage_name(stage_type)
            if not stage_matches(target_stage, stage_name):
                continue
            if getattr(stage, "entry_point", None) is not None:
                stage_names.add(stage_name)
        for func in getattr(ast, "functions", []) or []:
            qualifier_name = function_stage_name(func)
            if not qualifier_name:
                continue
            if should_emit_qualified_function(target_stage, qualifier_name):
                stage_names.add(qualifier_name)
        return stage_names == {"compute"}
