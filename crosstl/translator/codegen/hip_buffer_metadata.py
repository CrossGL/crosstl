"""Structured-buffer lengths and counters, user-function call arguments and byte-address buffer calls of the HIP generator."""

from ..ast import (
    ArrayAccessNode,
    FunctionCallNode,
    IdentifierNode,
    MemberAccessNode,
)
from .c_reference_parameters import (
    is_pointer_parameter,
    mismatched_output_arguments,
    multi_component_swizzle_arguments,
    overlapping_output_arguments,
)
from .cuda_subscripts import matrix_column_output_arguments
from .generic_function_utils import generic_function_specialization_named
from .hip_refusals import HipLoweringRefused
from .resource_arrays import format_array_declarator


class HipBufferMetadataMixin:
    """Buffer metadata members of ``HipCodeGen``."""

    def collect_structured_buffer_length_requirements(self, root):
        """Collect buffers that need explicit length sidecar parameters."""
        functions = self.query_collect_functions(root)
        functions_by_name = {getattr(func, "name", None): func for func in functions}
        functions_by_name = {
            name: func for name, func in functions_by_name.items() if name
        }
        param_names = {
            func_name: {
                getattr(param, "name", None)
                for param in getattr(func, "parameters", getattr(func, "params", []))
            }
            for func_name, func in functions_by_name.items()
        }
        param_names = {
            func_name: {name for name in names if name}
            for func_name, names in param_names.items()
        }

        global_length_names = set()
        function_param_length_names = {
            func_name: set() for func_name in functions_by_name
        }

        def mark_resource_name(func_name, resource_name):
            if not resource_name:
                return False
            if resource_name in param_names.get(func_name, set()):
                before = len(function_param_length_names[func_name])
                function_param_length_names[func_name].add(resource_name)
                return len(function_param_length_names[func_name]) != before
            before = len(global_length_names)
            global_length_names.add(resource_name)
            return len(global_length_names) != before

        for func_name, func in functions_by_name.items():
            for call in self.query_walk_nodes(getattr(func, "body", [])):
                if not isinstance(call, FunctionCallNode):
                    continue
                buffer_expr = self.structured_buffer_dimensions_target(call)
                if buffer_expr is None:
                    continue
                mark_resource_name(func_name, self.get_expression_name(buffer_expr))

        changed = True
        while changed:
            changed = False
            for caller_name, caller in functions_by_name.items():
                caller_params = param_names.get(caller_name, set())
                for call in self.query_walk_nodes(getattr(caller, "body", [])):
                    if not isinstance(call, FunctionCallNode):
                        continue
                    callee_name = self.raw_function_call_name(call)
                    callee = functions_by_name.get(callee_name)
                    if callee is None:
                        continue

                    callee_required = function_param_length_names.get(
                        callee_name, set()
                    )
                    if not callee_required:
                        continue

                    callee_params = getattr(
                        callee, "parameters", getattr(callee, "params", [])
                    )
                    raw_args = getattr(call, "arguments", getattr(call, "args", []))
                    for index, param in enumerate(callee_params):
                        if index >= len(raw_args):
                            continue
                        param_name = getattr(param, "name", None)
                        if param_name not in callee_required:
                            continue

                        arg_name = self.get_expression_name(raw_args[index])
                        if not arg_name:
                            continue
                        if arg_name in caller_params:
                            before = len(function_param_length_names[caller_name])
                            function_param_length_names[caller_name].add(arg_name)
                            changed = (
                                changed
                                or len(function_param_length_names[caller_name])
                                != before
                            )
                        else:
                            before = len(global_length_names)
                            global_length_names.add(arg_name)
                            changed = changed or len(global_length_names) != before

        return (
            global_length_names,
            {
                func_name: names
                for func_name, names in function_param_length_names.items()
                if names
            },
        )

    def structured_buffer_dimensions_target(self, call):
        """Return the buffer expression queried by a dimensions call."""
        func_name = self.raw_function_call_name(call)
        raw_args = getattr(call, "arguments", getattr(call, "args", []))
        if func_name == "buffer_dimensions" and raw_args:
            return raw_args[0]

        function_expr = getattr(call, "function", getattr(call, "name", None))
        if isinstance(function_expr, MemberAccessNode):
            member = getattr(function_expr, "member", None)
            if member == "GetDimensions":
                return getattr(
                    function_expr,
                    "object_expr",
                    getattr(function_expr, "object", None),
                )
        return None

    def structured_buffer_length_name(self, name):
        """Return the sidecar length parameter/declaration name for a buffer."""
        return f"{name}_length"

    def structured_buffer_requires_length(self, name):
        """Return whether a global buffer needs a length sidecar."""
        return bool(name and name in self.structured_buffer_length_names)

    def structured_buffer_parameter_requires_length(
        self, func_name, name, type_name=None
    ):
        """Return whether a function parameter needs a length sidecar."""
        if not name:
            return False
        if name not in self.structured_buffer_length_function_params.get(
            func_name, set()
        ):
            return False
        return type_name is None or self.buffer_type_supports_length(type_name)

    def buffer_type_supports_length(self, type_name):
        """Return whether a resource type can use a HIP length sidecar."""
        return (
            self.structured_buffer_type_parts(type_name) is not None
            or self.byte_address_buffer_base_type(type_name) is not None
        )

    def structured_buffer_length_declaration(self, name, type_name):
        """Format a global/local sidecar length declaration when required."""
        if not self.structured_buffer_requires_length(name):
            return None
        if not self.buffer_type_supports_length(type_name):
            return None
        return self.format_structured_buffer_length_declarator(type_name, name)

    def structured_buffer_length_parameter(self, func_name, name, type_name):
        """Format a sidecar length parameter when required."""
        if not self.structured_buffer_parameter_requires_length(
            func_name, name, type_name
        ):
            return None
        return self.format_structured_buffer_length_declarator(type_name, name)

    def format_structured_buffer_length_declarator(self, type_name, name):
        """Format the HIP uint pointer sidecar matching a buffer declarator."""
        type_name = self.type_name_string(type_name)
        length_name = self.structured_buffer_length_name(name)
        if "[" not in type_name or "]" not in type_name:
            return f"const uint* {length_name}"

        array_suffix = type_name[type_name.find("[") :]
        return format_array_declarator("const uint*", length_name, array_suffix)

    def structured_buffer_length_data_expression(self, buffer_expr):
        """Return the sidecar length pointer paired with a buffer expression."""
        if isinstance(buffer_expr, ArrayAccessNode):
            array_expr = getattr(
                buffer_expr, "array_expr", getattr(buffer_expr, "array", None)
            )
            index_expr = getattr(
                buffer_expr, "index_expr", getattr(buffer_expr, "index", None)
            )
            base_length = self.structured_buffer_length_data_expression(array_expr)
            if base_length is None:
                return None
            return f"{base_length}[{self.visit(index_expr)}]"

        name = self.get_expression_name(buffer_expr)
        if not name:
            return None

        length_parameter = self.current_structured_buffer_length_parameters.get(name)
        if length_parameter is not None:
            return length_parameter

        if self.structured_buffer_requires_length(name):
            return self.structured_buffer_length_name(name)
        return None

    def structured_buffer_length_expression(self, buffer_expr):
        """Return the scalar length expression for a buffer resource."""
        length_data = self.structured_buffer_length_data_expression(buffer_expr)
        if length_data is None:
            return None
        return f"{length_data}[0]"

    def structured_buffer_counter_name(self, name):
        """Return the sidecar counter parameter/declaration name for a buffer."""
        return f"{name}_counter"

    def structured_buffer_counter_declaration(self, name, type_name):
        """Format a global/local sidecar counter declaration when required."""
        if not self.structured_buffer_requires_counter(type_name):
            return None
        return self.format_structured_buffer_counter_declarator(type_name, name)

    def structured_buffer_counter_parameter(self, name, type_name):
        """Format a sidecar counter parameter when required."""
        if not self.structured_buffer_requires_counter(type_name):
            return None
        return self.format_structured_buffer_counter_declarator(type_name, name)

    def format_structured_buffer_counter_declarator(self, type_name, name):
        """Format the HIP uint pointer sidecar matching a buffer declarator."""
        type_name = self.type_name_string(type_name)
        counter_name = self.structured_buffer_counter_name(name)
        if "[" not in type_name or "]" not in type_name:
            return f"uint* {counter_name}"

        array_suffix = type_name[type_name.find("[") :]
        return format_array_declarator("uint*", counter_name, array_suffix)

    def structured_buffer_counter_expression(self, buffer_expr):
        """Return the sidecar counter expression paired with a buffer expression."""
        if isinstance(buffer_expr, ArrayAccessNode):
            array_expr = getattr(
                buffer_expr, "array_expr", getattr(buffer_expr, "array", None)
            )
            index_expr = getattr(
                buffer_expr, "index_expr", getattr(buffer_expr, "index", None)
            )
            base_counter = self.structured_buffer_counter_expression(array_expr)
            if base_counter is None:
                return None
            return f"{base_counter}[{self.visit(index_expr)}]"

        name = self.get_expression_name(buffer_expr)
        if not name:
            return None
        return self.structured_buffer_counter_name(name)

    def hip_reject_unbindable_reference_arguments(self, func_name, params, raw_args):
        """Refuse calls whose out/inout arguments cannot bind to references."""
        overlapping = overlapping_output_arguments(params, raw_args)
        if overlapping:
            raise HipLoweringRefused(
                [
                    f"overlapping out/inout arguments: {func_name} receives "
                    f"{', '.join(overlapping)} through more than one parameter that "
                    "reaches the caller; HIP references would not copy out separately"
                ]
            )
        columns = matrix_column_output_arguments(self, params, raw_args)
        if columns:
            raise HipLoweringRefused(
                [
                    f"matrix column passed to an out/inout parameter: {func_name} receives "
                    + ", ".join(
                        f"a column m[i] as argument {position}" for position in columns
                    )
                    + "; HIP reads a column as a new vector, which a reference cannot "
                    "bind to; copy it into a local, pass that and assign it back"
                ]
            )
        swizzles = multi_component_swizzle_arguments(
            params, raw_args, self.member_swizzle_components
        )
        if swizzles:
            raise HipLoweringRefused(
                [
                    f"swizzle passed to an out/inout parameter: {func_name} receives "
                    + ", ".join(
                        f"'.{swizzle}' as argument {position}"
                        for position, swizzle in swizzles
                    )
                    + "; HIP builds a swizzle of several components as a new vector, "
                    "which a reference cannot bind to; copy it into a local, pass that "
                    "and assign it back"
                ]
            )
        # The function index keeps one overload per name, so the parameters of an
        # overloaded name may belong to another overload than the one called.
        mismatched = []
        if func_name not in self.overloaded_function_names:
            callee = self.query_functions_by_name.get(func_name)
            mismatched = mismatched_output_arguments(
                params,
                raw_args,
                self.hip_output_parameter_type,
                self.hip_output_argument_type,
                {
                    getattr(generic, "name", generic)
                    for generic in getattr(callee, "generic_params", None) or []
                },
            )
        if mismatched:
            raise HipLoweringRefused(
                [
                    f"out/inout argument of another type: {func_name} receives "
                    + ", ".join(
                        f"argument {position} of type {actual} for a parameter of type {expected}"
                        for position, actual, expected in mismatched
                    )
                    + "; a HIP reference binds only an object of its own type; copy "
                    "it into a local of the parameter type, pass that and assign it back"
                ]
            )

    def hip_output_parameter_type(self, parameter):
        type_node = getattr(parameter, "param_type", getattr(parameter, "vtype", None))
        if is_pointer_parameter(parameter):
            type_node = self.resource_type_with_access(type_node, parameter)
        return self.map_type(type_node) if type_node is not None else None

    def hip_output_argument_type(self, argument):
        type_node = self.expression_result_type(argument)
        return self.map_type(type_node) if type_node else None

    def hip_user_function_call_arguments(self, func_name, raw_args, args):
        """Expand user calls with HIP sidecar resource arguments."""
        callee = self.query_functions_by_name.get(func_name)
        if callee is None:
            specialized = generic_function_specialization_named(self, func_name)
            if specialized is not None:
                self.hip_reject_unbindable_reference_arguments(
                    func_name,
                    getattr(
                        specialized, "parameters", getattr(specialized, "params", [])
                    ),
                    raw_args,
                )
            return args + self.hip_captured_function_call_args(func_name)

        params = getattr(callee, "parameters", getattr(callee, "params", []))
        self.hip_reject_unbindable_reference_arguments(func_name, params, raw_args)
        query_params = self.query_metadata_function_params.get(func_name, set())
        expanded_args = []
        for index, arg in enumerate(args):
            expanded_args.append(arg)
            if index >= len(params) or index >= len(raw_args):
                continue

            param = params[index]
            param_name = getattr(param, "name", None)
            if param_name in query_params and self.takes_query_metadata(param):
                metadata_arg = self.query_metadata_expression(raw_args[index])
                if metadata_arg:
                    expanded_args.append(metadata_arg)

            param_type = self.get_parameter_type(param)
            if self.structured_buffer_parameter_requires_length(
                func_name, param_name, param_type
            ):
                length_arg = self.structured_buffer_length_data_expression(
                    raw_args[index]
                )
                if length_arg:
                    expanded_args.append(length_arg)

            if self.structured_buffer_requires_counter(param_type):
                counter_arg = self.structured_buffer_counter_expression(raw_args[index])
                if counter_arg:
                    expanded_args.append(counter_arg)

        expanded_args.extend(self.hip_captured_function_call_args(func_name))
        return expanded_args

    def hip_captured_function_call_args(self, func_name):
        return [
            self.visit(IdentifierNode(param.name))
            for param in self.hip_function_capture_params.get(func_name, [])
        ]

    def byte_address_buffer_member_call(self, function_expr):
        """Return byte-address buffer member-call pieces, if applicable."""
        if not isinstance(function_expr, MemberAccessNode):
            return None

        buffer_expr = getattr(
            function_expr, "object_expr", getattr(function_expr, "object", None)
        )
        buffer_type = self.expression_result_type(buffer_expr)
        if self.byte_address_buffer_base_type(buffer_type) is None:
            return None

        return buffer_expr, getattr(function_expr, "member", ""), buffer_type

    def byte_address_buffer_component_count(self, operation):
        """Return the uint lane count for byte-address load/store operations."""
        operation_counts = {
            "Load": 1,
            "Load2": 2,
            "Load3": 3,
            "Load4": 4,
            "Store": 1,
            "Store2": 2,
            "Store3": 3,
            "Store4": 4,
        }
        return operation_counts.get(operation)

    def byte_address_buffer_atomic_operations(self):
        """Return supported RWByteAddressBuffer atomic method mappings."""
        return {
            "InterlockedAdd": ("add", "atomicAdd", 2),
            "InterlockedMin": ("min", "atomicMin", 2),
            "InterlockedMax": ("max", "atomicMax", 2),
            "InterlockedAnd": ("and", "atomicAnd", 2),
            "InterlockedOr": ("or", "atomicOr", 2),
            "InterlockedXor": ("xor", "atomicXor", 2),
            "InterlockedExchange": ("exchange", "atomicExch", 2),
            "InterlockedCompareExchange": ("compare_exchange", "atomicCAS", 3),
        }

    def generate_byte_address_buffer_atomic(
        self, buffer_expr, buffer_type, operation, args
    ):
        """Lower RWByteAddressBuffer Interlocked* methods to HIP atomics."""
        operation_info = self.byte_address_buffer_atomic_operations().get(operation)
        if operation_info is None:
            return None

        operation_name, intrinsic, required_args = operation_info
        has_out_arg = len(args) == required_args + 1
        fallback = "((void)0)" if has_out_arg else "0u"
        if len(args) < required_args or len(args) > required_args + 1:
            return self.byte_address_buffer_diagnostic_call(
                operation, buffer_type, fallback
            )
        diagnostic = self.byte_address_buffer_read_write_diagnostic(
            buffer_expr, buffer_type, operation, fallback
        )
        if diagnostic is not None:
            return diagnostic
        if not self.byte_address_buffer_is_writable(buffer_type):
            return self.byte_address_buffer_diagnostic_call(
                operation, buffer_type, fallback
            )

        helper_name = self.require_byte_address_atomic_helper(operation_name, intrinsic)
        buffer_name = self.visit(buffer_expr)
        helper_args = [buffer_name, *args[:required_args]]
        call = f"{helper_name}({', '.join(helper_args)})"
        if has_out_arg:
            return f"{args[required_args]} = {call}"
        return call

    def byte_address_atomic_helper_name(self, operation):
        """Return a stable HIP helper name for a byte-address atomic operation."""
        return f"cgl_byte_address_atomic_{operation}_uint"

    def require_byte_address_atomic_helper(self, operation, intrinsic):
        """Register a HIP byte-address atomic helper and return its name."""
        helper_name = self.byte_address_atomic_helper_name(operation)
        if helper_name in self.helper_functions:
            return helper_name

        pointer_expr = "reinterpret_cast<unsigned int*>(buffer + offset)"
        if operation == "compare_exchange":
            helper = (
                "__device__ inline uint "
                f"{helper_name}(unsigned char* buffer, uint offset, "
                "uint compare_value, uint value)\n"
                "{\n"
                f"    return {intrinsic}({pointer_expr}, compare_value, value);\n"
                "}"
            )
            self.helper_functions[helper_name] = helper
            return helper_name

        helper = (
            "__device__ inline uint "
            f"{helper_name}(unsigned char* buffer, uint offset, uint value)\n"
            "{\n"
            f"    return {intrinsic}({pointer_expr}, value);\n"
            "}"
        )
        self.helper_functions[helper_name] = helper
        return helper_name

    def byte_address_buffer_value_type(self, component_count):
        """Return the HIP uint vector type for a byte-address operation."""
        if component_count == 1:
            return "uint"
        return f"uint{component_count}"

    def byte_address_helper_suffix(self, component_count):
        """Return a stable helper-name suffix for byte-address operations."""
        if component_count == 1:
            return "uint"
        return f"uint{component_count}"

    def require_byte_address_load_helper(self, component_count):
        """Register a HIP byte-address load helper and return its name."""
        helper_name = (
            f"cgl_byte_address_load_{self.byte_address_helper_suffix(component_count)}"
        )
        if helper_name in self.helper_functions:
            return helper_name

        if component_count == 1:
            helper = (
                "__device__ inline uint "
                f"{helper_name}(const unsigned char* buffer, uint offset)\n"
                "{\n"
                "    return *reinterpret_cast<const uint*>(buffer + offset);\n"
                "}"
            )
            self.helper_functions[helper_name] = helper
            return helper_name

        scalar_helper = self.require_byte_address_load_helper(1)
        components = ("x", "y", "z", "w")[:component_count]
        args = [
            f"{scalar_helper}(buffer, offset + {index * 4}u)"
            for index, _ in enumerate(components)
        ]
        value_type = self.byte_address_buffer_value_type(component_count)
        constructor = self.function_map[
            value_type
        ]  # make_uint2, make_uint3 or make_uint4
        helper = (
            f"__device__ inline {value_type} "
            f"{helper_name}(const unsigned char* buffer, uint offset)\n"
            "{\n"
            f"    return {constructor}({', '.join(args)});\n"
            "}"
        )
        self.helper_functions[helper_name] = helper
        return helper_name

    def require_byte_address_store_helper(self, component_count):
        """Register a HIP byte-address store helper and return its name."""
        helper_name = (
            f"cgl_byte_address_store_{self.byte_address_helper_suffix(component_count)}"
        )
        if helper_name in self.helper_functions:
            return helper_name

        value_type = self.byte_address_buffer_value_type(component_count)
        if component_count == 1:
            helper = (
                "__device__ inline void "
                f"{helper_name}(unsigned char* buffer, uint offset, uint value)\n"
                "{\n"
                "    *reinterpret_cast<uint*>(buffer + offset) = value;\n"
                "}"
            )
            self.helper_functions[helper_name] = helper
            return helper_name

        scalar_helper = self.require_byte_address_store_helper(1)
        components = ("x", "y", "z", "w")[:component_count]
        lines = [
            f"    {scalar_helper}(buffer, offset + {index * 4}u, value.{component});"
            for index, component in enumerate(components)
        ]
        helper = (
            f"__device__ inline void {helper_name}"
            f"(unsigned char* buffer, uint offset, {value_type} value)\n"
            "{\n" + "\n".join(lines) + "\n}"
        )
        self.helper_functions[helper_name] = helper
        return helper_name

    def byte_address_buffer_diagnostic_call(self, operation, buffer_type, fallback):
        """Refuse unsupported byte-address buffer operations; the returned value stands in until the refusal is raised."""
        buffer_type = self.type_name_string(buffer_type) or "unknown buffer"
        return self.refuse_lowering(
            f"{self.resource_backend_name()} byte-address buffer call: {operation} on {buffer_type}",
            fallback,
        )

    def byte_address_buffer_access_diagnostic_call(
        self, operation, buffer_type, reason, fallback
    ):
        """Refuse unsupported byte-address access metadata; the returned value stands in until the refusal is raised."""
        buffer_type = self.type_name_string(buffer_type) or "unknown buffer"
        return self.refuse_lowering(
            f"{self.resource_backend_name()} byte-address buffer access: {operation} {reason} on {buffer_type}",
            fallback,
        )

    def byte_address_buffer_read_diagnostic(
        self, buffer_expr, buffer_type, operation, fallback
    ):
        access = self.buffer_resource_access(buffer_expr)
        if access == "writeonly":
            return self.byte_address_buffer_access_diagnostic_call(
                operation,
                buffer_type,
                "requires readable buffer access",
                fallback,
            )
        return None

    def byte_address_buffer_write_diagnostic(self, buffer_expr, buffer_type, operation):
        access = self.buffer_resource_access(buffer_expr)
        if access == "readonly":
            return self.byte_address_buffer_access_diagnostic_call(
                operation,
                buffer_type,
                "requires writable buffer access",
                "((void)0)",
            )
        return None

    def byte_address_buffer_read_write_diagnostic(
        self, buffer_expr, buffer_type, operation, fallback
    ):
        access = self.buffer_resource_access(buffer_expr)
        if access in {"readonly", "writeonly"}:
            return self.byte_address_buffer_access_diagnostic_call(
                operation,
                buffer_type,
                "requires readwrite buffer access",
                fallback,
            )
        return None

    def visit_str(self, node) -> str:
        return str(node)

    def visit_int(self, node) -> str:
        return str(node)

    def visit_float(self, node) -> str:
        return str(node)
