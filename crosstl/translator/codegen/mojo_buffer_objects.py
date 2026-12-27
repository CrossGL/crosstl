"""Mojo kernel arguments for HLSL buffer objects: structured and byte-address buffers become pointers.

Mojo has no global variables, so a buffer object declared outside a function cannot stay a module-scope ``var``.
A Mojo GPU kernel receives it the way it receives a CrossGL ``buffer T*``: as an ``UnsafePointer`` argument.

* ``StructuredBuffer<T>`` and ``RWStructuredBuffer<T>`` (and ``RasterizerOrderedStructuredBuffer<T>``) become an
  ``UnsafePointer[T]`` to the first element; ``b[i]`` and ``buffer_load(b, i)`` read element ``i``.
* ``ByteAddressBuffer`` and ``RWByteAddressBuffer`` become an ``UnsafePointer[UInt32]`` to the buffer's 32-bit
  words. ``buffer_load(b, a)`` reads word ``a >> 2``; ``buffer_load2/3/4`` and ``buffer_store/2/3/4`` read and
  write consecutive words through generated helpers, so the address is evaluated once. HLSL requires the address
  of these operations to be a multiple of four (``Load``/``Store`` of ``ByteAddressBuffer``).
* ``buffer_dimensions(b, n)`` (the HLSL ``GetDimensions`` query; ``buffer_strides`` already wrote any stride
  output as a constant) reads ``b_length``, an extra ``UInt32`` kernel argument written only for a buffer whose
  size the program queries. Like the ``b_length`` CUDA output declares, it holds the element count of a structured
  buffer and the size in bytes of a byte-address buffer.

* An append buffer receives its capacity in elements. It and any structured buffer using IncrementCounter or
  DecrementCounter also receive a pointer to one writable UInt32 counter. A full buffer drops the append, keeping
  the increment. All updates wrap modulo 2**32, as in the Direct3D 11.3 functional specification, section 5.3.10.2.

The element layout must be the one the host wrote. Mojo lays out ``SIMD`` vectors, structures and arrays with their
natural alignment, which for scalars, vectors, structures and arrays is MSL's rule set (``T3`` sized and aligned
like ``T4``; structures aligned to their widest member). A buffer whose ``@buffer_layout`` (``hlsl_structured``,
``std430`` or ``metal``) places any scalar elsewhere, such as an HLSL ``StructuredBuffer<float3>`` with its 12-byte
stride, and an element holding a matrix or an MSL packed vector, are refused instead of read at the wrong offsets.

Consume buffers, buffer objects passed to a user function and byte-address atomics are refused.
"""

from __future__ import annotations

from ..ast import (
    BufferOpNode,
    FunctionCallNode,
    IdentifierNode,
    MemberAccessNode,
    NamedType,
    VariableNode,
)
from ..refusals import MojoRefusal
from ..semantics.structured_layouts import (
    StructuredLayoutUnsupportedError,
    layouts_agree,
)
from .mojo_tables import (
    MOJO_BUFFER_COUNTER_METHODS,
    MOJO_BUFFER_OP_ALIASES,
    MOJO_BYTE_ADDRESS_ATOMIC_METHODS,
)

__all__ = ["MojoBufferObjectMixin", "MOJO_POINTER_BUFFER_TYPES"]

# The canonical buffer object types (mojo_resource_types.canonical_buffer_resource_type) a kernel receives as a
# pointer argument.
MOJO_STRUCTURED_POINTER_BUFFER_TYPES = frozenset(
    {"StructuredBuffer", "RWStructuredBuffer", "AppendStructuredBuffer"}
)
MOJO_BYTE_ADDRESS_POINTER_BUFFER_TYPES = frozenset(
    {"ByteAddressBuffer", "RWByteAddressBuffer"}
)
MOJO_POINTER_BUFFER_TYPES = (
    MOJO_STRUCTURED_POINTER_BUFFER_TYPES | MOJO_BYTE_ADDRESS_POINTER_BUFFER_TYPES
)
_WRITABLE_BUFFER_TYPES = frozenset({"RWStructuredBuffer", "RWByteAddressBuffer"})
# CrossGL's buffer calls (the HLSL front end writes these for the buffer methods) and the words each moves.
_LOAD_CALLS = {
    "buffer_load": 1,
    "buffer_load2": 2,
    "buffer_load3": 3,
    "buffer_load4": 4,
}
_STORE_CALLS = {
    "buffer_store": 1,
    "buffer_store2": 2,
    "buffer_store3": 3,
    "buffer_store4": 4,
}
# The method spellings of the same operations, for a buffer written as ``b.Load(a)``.
_MEMBER_CALLS = {
    "Load": "buffer_load",
    "Load2": "buffer_load2",
    "Load3": "buffer_load3",
    "Load4": "buffer_load4",
    "Store": "buffer_store",
    "Store2": "buffer_store2",
    "Store3": "buffer_store3",
    "Store4": "buffer_store4",
    "GetDimensions": "buffer_dimensions",
    "IncrementCounter": "buffer_increment_counter",
    "DecrementCounter": "buffer_decrement_counter",
    "Append": "buffer_append",
    "Consume": "buffer_consume",
}
_COUNTER_CALLS = frozenset({"buffer_increment_counter", "buffer_decrement_counter"})
_QUEUE_METHODS = {"Append": "append", "Consume": "consume"}
_QUEUE_CALLS = {"buffer_append": "append", "buffer_consume": "consume"}
_DIMENSIONS_CALL = "buffer_dimensions"
_COMPANION_CALLS = _COUNTER_CALLS | {_DIMENSIONS_CALL, "buffer_append"}
# A byte-address atomic is spelled atomicOp(buffer, address, value...) in CrossGL.
_ATOMIC_PREFIX = "atomic"
_LENGTH_SUFFIX = "_length"
_NO_BYTE_ADDRESS_ATOMICS = "byte-address atomics are not lowered for Mojo"
# @buffer_layout values and the rule names of structured_layouts.
_LAYOUT_RULES = {"hlsl_structured": "hlsl", "std430": "std430", "metal": "metal"}
# The layout of a buffer without the attribute (docs/source/adr/0005-default-buffer-layout.md).
_DEFAULT_LAYOUT = "std430"
# The rule set structured_layouts gives Mojo's own layout of scalars, SIMD vectors, structures and arrays.
_MOJO_LAYOUT_RULES = "mojo"
_SKIPPED_ATTRIBUTES = frozenset({"parent", "annotations", "source_location"})


def _call_name(node):
    function = getattr(node, "function", None)
    if isinstance(function, str):
        return function
    if isinstance(function, IdentifierNode):
        return function.name
    if isinstance(function, MemberAccessNode):
        return _MEMBER_CALLS.get(function.member)
    return None


def _call_buffer_operand(node):
    function = getattr(node, "function", None)
    if isinstance(function, MemberAccessNode):
        return function.object_expr
    arguments = getattr(node, "arguments", None) or []
    return arguments[0] if arguments else None


def _walk(node, visited):
    if isinstance(node, (list, tuple)):
        for item in node:
            yield from _walk(item, visited)
        return
    if isinstance(node, dict):
        for item in node.values():
            yield from _walk(item, visited)
        return
    if node is None or not hasattr(node, "__dict__") or id(node) in visited:
        return
    visited.add(id(node))
    yield node
    for attribute, value in vars(node).items():
        if attribute not in _SKIPPED_ATTRIBUTES and not isinstance(value, str):
            yield from _walk(value, visited)


def _buffer_argument_uses(ast):
    """Find the buffers whose length, counter, or both are needed before declaring kernel arguments."""
    lengths, counters = set(), set()
    for node in _walk(ast, set()):
        if isinstance(node, BufferOpNode):
            operation = MOJO_BUFFER_OP_ALIASES.get(getattr(node, "operation", ""))
            call = _MEMBER_CALLS.get(operation)
            operand = getattr(node, "buffer_expr", None)
        elif isinstance(node, FunctionCallNode):
            call = _call_name(node)
            if call not in _COMPANION_CALLS:
                continue
            operand = _call_buffer_operand(node)
        else:
            continue
        if not isinstance(operand, (VariableNode, IdentifierNode)):
            continue
        if call in {_DIMENSIONS_CALL, "buffer_append"}:
            lengths.add(operand.name)
        if call in _COUNTER_CALLS or call == "buffer_append":
            counters.add(operand.name)
    return lengths, counters


def _declared_layout(node):
    for attribute in getattr(node, "attributes", None) or []:
        if str(getattr(attribute, "name", "")).lower() != "buffer_layout":
            continue
        for argument in getattr(attribute, "arguments", None) or []:
            value = getattr(argument, "name", getattr(argument, "value", argument))
            return str(value).strip().strip('"').lower()
    return None


def _element_type_node(node):
    """The element type of the structured buffer a variable or a parameter declares."""
    type_node = (
        getattr(node, "var_type", None)
        or getattr(node, "param_type", None)
        or getattr(node, "vtype", None)
    )
    if isinstance(type_node, NamedType) and len(type_node.generic_args) == 1:
        return type_node.generic_args[0]
    return None


class MojoBufferObjectMixin:
    """HLSL buffer-object members of ``MojoCodeGen``."""

    def reset_mojo_buffer_objects(self, ast=None):
        # name -> (canonical buffer type, element type or None for a byte-address buffer)
        self.mojo_buffer_objects = {}
        (
            self.mojo_buffer_length_names,
            self.mojo_counted_buffers,
        ) = _buffer_argument_uses(ast)
        self.mojo_buffer_lengths = {}
        self.mojo_buffer_counters = {}
        self.mojo_append_helpers = {}
        self._mojo_program_identifier_names = None
        self.mojo_buffer_object_program = ast
        # kernel argument -> the extra arguments every function that reads it also receives
        self.mojo_kernel_argument_companions = {}
        # ("load" | "store", words)
        self.required_mojo_buffer_word_helpers = set()

    # Declarations

    def mojo_buffer_object_argument_type(self, node, variable_type):
        """The pointer type an HLSL buffer object declared outside a function is passed as, or None."""
        info = self.buffer_resource_info(variable_type)
        if info is None:
            return None
        buffer_type, element_type = info
        name = getattr(node, "name", None)
        if buffer_type == "ConsumeStructuredBuffer":
            raise MojoRefusal(
                f"Unsupported {buffer_type} {name}: Mojo cannot consume from a structured buffer"
            )
        if buffer_type not in MOJO_POINTER_BUFFER_TYPES:
            return None
        if element_type is None:
            pointee = "uint"
        else:
            pointee = self.type_name(element_type)
            if self.is_array_type_name(pointee):
                raise MojoRefusal(
                    f"Mojo kernel argument {name}: a {buffer_type} of arrays ({pointee}) has no pointer form"
                )
            self.check_mojo_buffer_element_layout(node, buffer_type, pointee)
        self.mojo_buffer_objects[name] = (buffer_type, element_type)
        return f"{pointee}*"

    def mojo_entry_buffer_object_parameter_type(self, parameter, param_type):
        """The pointer type a structured or byte-address buffer parameter of an entry point is passed as.

        An entry point is the Mojo kernel, so its buffer object parameters are kernel arguments like the buffer
        objects declared outside a function. Any other parameter type is returned unchanged.
        """
        pointer = self.mojo_buffer_object_argument_type(parameter, param_type)
        if pointer is None:
            return param_type
        name = getattr(parameter, "name", None)
        if name in self.mojo_counted_buffers:
            raise MojoRefusal(
                f"Mojo kernel parameter {name}: only a buffer declared outside a function receives a counter"
            )
        if name in self.mojo_buffer_length_names:
            raise MojoRefusal(
                f"Mojo kernel parameter {name}: the program queries the size of this {param_type} parameter, "
                "and only a buffer declared outside a function receives a size argument"
            )
        return pointer

    def check_mojo_buffer_element_layout(self, node, buffer_type, element_type):
        """Refuse a buffer whose declared element layout Mojo's natural layout does not reproduce."""
        layout = _declared_layout(node) or _DEFAULT_LAYOUT
        name = getattr(node, "name", None)
        rules = _LAYOUT_RULES.get(layout)
        if rules is None:
            raise MojoRefusal(
                f"Mojo kernel argument {name}: buffer layout {layout} of {buffer_type} has no Mojo counterpart"
            )
        element_node = _element_type_node(node)
        try:
            agree = element_node is not None and layouts_agree(
                self.mojo_buffer_object_program,
                element_node,
                rules,
                _MOJO_LAYOUT_RULES,
                f"Mojo kernel argument {name}",
            )
        except StructuredLayoutUnsupportedError as error:
            raise MojoRefusal(
                f"Mojo kernel argument {name}: the {layout} layout of {buffer_type}<{element_type}> is not "
                f"known ({error})"
            ) from error
        if not agree:
            raise MojoRefusal(
                f"Mojo kernel argument {name}: {buffer_type}<{element_type}> uses the {layout} layout, which "
                "places its elements or members at other offsets than Mojo's natural layout (a 3-component "
                "vector takes 16 bytes and a vector is aligned to its size)"
            )

    def declare_mojo_buffer_companions(self, name, arguments):
        """Expose a buffer's capacity and hidden UAV counter alongside the data pointer as needed."""
        info = self.mojo_buffer_objects.get(name)
        if info is None:
            return ""
        kind, element = info
        companions, metadata = [], []

        def declare(suffix, value_type):
            argument = self.mojo_unique_local_identifier(
                name + suffix, self.mojo_program_identifier_names() | arguments.keys()
            )
            arguments[argument] = value_type
            self.register_variable_type(argument, value_type)
            companions.append(argument)
            return argument

        if name in self.mojo_buffer_length_names:
            length = declare(_LENGTH_SUFFIX, "uint")
            self.mojo_buffer_lengths[name] = length
            unit = "bytes" if element is None else "elements"
            metadata.append(
                f"# CrossGL buffer length: name={length} buffer={name} counts={unit}\n"
            )
        if name in self.mojo_counted_buffers and kind in {
            "RWStructuredBuffer",
            "AppendStructuredBuffer",
        }:
            counter = declare("Counter", "uint*")
            self.mojo_buffer_counters[name] = counter
            metadata.append(
                f"# CrossGL buffer counter: name={counter} buffer={name} counts=elements\n"
            )
        if companions:
            self.mojo_kernel_argument_companions[name] = tuple(companions)
        return "".join(metadata)

    def mojo_program_identifier_names(self):
        names = getattr(self, "_mojo_program_identifier_names", None)
        if names is None:
            names = set()
            for node in _walk(self.mojo_buffer_object_program, set()):
                for attribute in ("name", "identifier"):
                    value = getattr(node, attribute, None)
                    if isinstance(value, str):
                        names.add(value)
            self._mojo_program_identifier_names = names
        return names

    def refuse_mojo_buffer_object_type(self, buffer_type):
        """The refusal for an HLSL buffer object anywhere but a module- or stage-scope declaration."""
        raise MojoRefusal(
            f"Mojo receives an HLSL {buffer_type} only as a kernel argument declared outside a function: a "
            f"{buffer_type} parameter, local, array, structure member or typed buffer has no Mojo spelling"
        )

    # Calls

    def mojo_buffer_object_info(self, expr):
        """``(buffer type, element type)`` of a buffer object kernel argument ``expr`` names, or None."""
        if not isinstance(expr, (IdentifierNode, VariableNode)):
            return None
        info = getattr(self, "mojo_buffer_objects", {}).get(expr.name)
        if info is None:
            return None
        if self.parse_pointer_type_name(str(self.expression_result_type(expr))) is None:
            # A local of the same name hides the kernel argument.
            return None
        return info

    def mojo_buffer_object_call(self, expr):
        """``(CrossGL buffer call name, buffer type, element type)`` of a call or method call on a buffer object
        kernel argument, such as ``buffer_load(b, i)`` or ``b.Load(i)``, or None."""
        if isinstance(expr, BufferOpNode):
            operation = MOJO_BUFFER_OP_ALIASES.get(getattr(expr, "operation", ""))
            func_name = _MEMBER_CALLS.get(operation)
            operand = getattr(expr, "buffer_expr", None)
        elif isinstance(expr, FunctionCallNode):
            func_name = _call_name(expr)
            operand = _call_buffer_operand(expr)
        else:
            return None
        info = self.mojo_buffer_object_info(operand)
        if func_name is None or info is None:
            return None
        return (func_name, *info)

    def mojo_buffer_object_load_type(self, func_name, element_type):
        """The CrossGL type ``func_name`` reads from a buffer object holding ``element_type`` (None: words)."""
        width = _LOAD_CALLS.get(func_name)
        if width is None:
            return None
        if element_type is not None:
            return element_type if width == 1 else None
        return self.byte_address_load_result_type(width)

    def mojo_buffer_object_result_type(self, expr):
        """The CrossGL type a call on a buffer object kernel argument returns, or None for any other call."""
        call = self.mojo_buffer_object_call(expr)
        if call is None:
            return None
        func_name, _buffer_type, element_type = call
        if func_name in _COUNTER_CALLS:
            return "uint"
        if func_name in _STORE_CALLS or func_name in {
            _DIMENSIONS_CALL,
            "buffer_append",
        }:
            return "void"
        return self.mojo_buffer_object_load_type(func_name, element_type)

    def mojo_buffer_object_result_info(self, expr):
        """``(helper name, resource type, value type)`` of a load from a buffer object, for target-shape checks."""
        call = self.mojo_buffer_object_call(expr)
        if call is None:
            return None
        func_name, buffer_type, element_type = call
        value_type = self.mojo_buffer_object_load_type(func_name, element_type)
        if value_type is None:
            return None
        resource_type = buffer_type
        if element_type is not None:
            resource_type = f"{buffer_type}<{self.type_name(element_type)}>"
        return func_name, resource_type, value_type

    def generate_mojo_buffer_object_member_call(self, member, obj_expr, args):
        """A ``b.Load(a)``-style method call on a buffer object kernel argument, or None."""
        info = self.mojo_buffer_object_info(obj_expr)
        if info is None:
            return None
        if member in MOJO_BUFFER_COUNTER_METHODS:
            return self.generate_mojo_counter_call(
                _MEMBER_CALLS[member], info[0], [obj_expr, *args], member
            )
        if member in MOJO_BYTE_ADDRESS_ATOMIC_METHODS and info[1] is None:
            self.validate_resource_read_write_access(obj_expr, member)
            raise MojoRefusal(
                f"Unsupported Mojo byte-address buffer atomic method {member} on {info[0]} {obj_expr.name}; "
                f"{_NO_BYTE_ADDRESS_ATOMICS}"
            )
        if member in _QUEUE_METHODS and info[0] != f"{member}StructuredBuffer":
            raise MojoRefusal(
                f"Unsupported {member} of {info[0]} {obj_expr.name} for Mojo codegen; only an "
                f"{_QUEUE_METHODS[member]} buffer has it"
            )
        func_name = _MEMBER_CALLS.get(member)
        if func_name is None:
            return None
        return self.generate_mojo_buffer_object_call(func_name, [obj_expr, *args])

    def generate_mojo_buffer_object_call(self, func_name, args):
        """A CrossGL buffer call on a buffer object kernel argument, or None for any other call."""
        if not args or not isinstance(func_name, str):
            return None
        info = self.mojo_buffer_object_info(args[0])
        if info is None:
            return None
        buffer_type, element_type = info
        name = args[0].name
        if func_name == "buffer_append" and buffer_type == "AppendStructuredBuffer":
            return self.generate_mojo_append_call(name, element_type, args)
        if func_name in _QUEUE_CALLS:
            raise MojoRefusal(
                f"Unsupported {func_name} of {buffer_type} {name} for Mojo codegen; only an "
                f"{_QUEUE_CALLS[func_name]} buffer has it"
            )
        if func_name in _COUNTER_CALLS:
            return self.generate_mojo_counter_call(
                func_name, buffer_type, args, func_name
            )
        if buffer_type == "AppendStructuredBuffer" and (
            func_name in _LOAD_CALLS or func_name in _STORE_CALLS
        ):
            raise MojoRefusal(
                f"Unsupported {func_name} of append-only {buffer_type} {name}"
            )
        if func_name in _LOAD_CALLS:
            return self.generate_mojo_buffer_object_load(
                name, buffer_type, element_type, _LOAD_CALLS[func_name], args
            )
        if func_name in _STORE_CALLS:
            return self.generate_mojo_buffer_object_store(
                name, buffer_type, element_type, _STORE_CALLS[func_name], args
            )
        if func_name == _DIMENSIONS_CALL:
            return self.generate_mojo_buffer_object_dimensions(name, buffer_type, args)
        if func_name.startswith(_ATOMIC_PREFIX) and element_type is None:
            raise MojoRefusal(
                f"Unsupported Mojo byte-address buffer atomic call {func_name} on {buffer_type} {name}; "
                f"{_NO_BYTE_ADDRESS_ATOMICS}"
            )
        return None

    def generate_mojo_counter_call(self, operation, buffer_type, args, spelling):
        """Increment returns the old slot. Decrement returns the slot after subtracting one."""
        buffer = args[0]
        self.validate_resource_read_write_access(buffer, spelling)
        counter = self.mojo_buffer_counters.get(buffer.name)
        if buffer_type != "RWStructuredBuffer" or not counter or len(args) != 1:
            raise MojoRefusal(
                f"Unsupported Mojo buffer counter operation {spelling} on {buffer_type} {buffer.name}: "
                "expected one read-write RWStructuredBuffer"
            )
        self.requires_atomic_import = True
        if operation == "buffer_increment_counter":
            return f"Atomic[UInt32].fetch_add({counter}, UInt32(1))"
        return f"(Atomic[UInt32].fetch_add({counter}, UInt32(4294967295)) - UInt32(1))"

    def generate_mojo_append_call(self, name, element_type, args):
        """Pass the value by copy so a side effect runs once even when the buffer is full."""
        self.validate_resource_write_access(args[0], "Append")
        counter = self.mojo_buffer_counters.get(name)
        length = self.mojo_buffer_lengths.get(name)
        if len(args) != 2 or not counter or not length:
            raise MojoRefusal(
                f"Unsupported Append on {name}: expected one value, a writable counter and capacity"
            )
        context = f"Append value of {name}"
        self.validate_expression_target_shape(args[1], element_type, context)
        value = self.generate_expression(args[1], element_type, context)
        self.requires_atomic_import = True
        kind = self.map_type(element_type)
        if kind not in self.mojo_append_helpers:
            self.mojo_append_helpers[kind] = self.mojo_unique_local_identifier(
                f"crosstl_buffer_append_{len(self.mojo_append_helpers)}",
                self.mojo_program_identifier_names(),
            )
        helper = self.mojo_append_helpers[kind]
        return f"{helper}({self.mojo_identifier(name)}, {length}, {counter}, {value})"

    def mojo_buffer_word_index(self, address):
        """The word index of byte address ``address``: HLSL byte-address operations take multiples of four."""
        return f"Int({self.generate_expression(address)}) >> 2"

    def generate_mojo_buffer_object_load(
        self, name, buffer_type, element_type, width, args
    ):
        if len(args) != 2:
            raise MojoRefusal(
                f"Unsupported buffer load of {buffer_type} {name} for Mojo codegen; expected one address "
                f"argument, got {len(args) - 1}"
            )
        self.validate_resource_read_access(args[0], "buffer_load")
        pointer = self.mojo_identifier(name)
        if element_type is not None:
            if width != 1:
                raise MojoRefusal(
                    f"Unsupported buffer_load{width} of {buffer_type} {name} for Mojo codegen; only a "
                    "byte-address buffer loads words"
                )
            return f"{pointer}[Int({self.generate_expression(args[1])})]"
        word = self.mojo_buffer_word_index(args[1])
        if width == 1:
            return f"{pointer}[{word}]"
        self.required_mojo_buffer_word_helpers.add(("load", width))
        return f"crosstl_buffer_load{width}({pointer}, {word})"

    def generate_mojo_buffer_object_store(
        self, name, buffer_type, element_type, width, args
    ):
        if buffer_type not in _WRITABLE_BUFFER_TYPES:
            store_name = "buffer_store" if width == 1 else f"buffer_store{width}"
            raise MojoRefusal(
                f"Unsupported {store_name} of read-only {buffer_type} {name} for Mojo codegen"
            )
        if element_type is not None:
            if width != 1 or len(args) != 3:
                raise MojoRefusal(
                    f"Unsupported buffer store of {buffer_type} {name} for Mojo codegen; a structured buffer "
                    f"stores one element at an index, got {width} word(s) and {len(args) - 1} argument(s)"
                )
            # buffer_store(b, i, v) writes element i, like b[i] = v.
            self.validate_resource_write_access(args[0], "buffer_store")
            context = f"buffer_store value of {name}"
            self.validate_expression_target_shape(args[2], element_type, context)
            value = self.generate_expression(args[2], element_type, context)
            index = self.generate_expression(args[1])
            return f"{self.mojo_identifier(name)}[Int({index})] = {value}"
        if len(args) != 3:
            raise MojoRefusal(
                f"Unsupported buffer store of {buffer_type} {name} for Mojo codegen; expected an address and "
                f"a value, got {len(args) - 1} argument(s)"
            )
        self.validate_resource_write_access(args[0], "buffer_store")
        value = self.mojo_buffer_word_value(name, args[2], width)
        word = self.mojo_buffer_word_index(args[1])
        self.required_mojo_buffer_word_helpers.add(("store", width))
        return f"crosstl_buffer_store{width}({self.mojo_identifier(name)}, {word}, {value})"

    def mojo_buffer_word_value(self, name, value, width):
        """``value`` as the ``UInt32`` words a byte-address store writes, converted like HLSL's ``uint`` argument."""
        value_type = self.type_name(self.expression_result_type(value))
        generated = self.generate_expression(value)
        if width == 1:
            if value_type is not None and not self.is_scalar_numeric_type(value_type):
                raise MojoRefusal(
                    f"Unsupported buffer_store to {name} for Mojo codegen; numeric scalar value required, got "
                    f"{value_type}"
                )
            return generated if value_type == "uint" else f"UInt32({generated})"
        vector_info = self.vector_type_info(value_type) if value_type else None
        if (
            vector_info is None
            or vector_info[1] != width
            or vector_info[0] == "DType.bool"
        ):
            raise MojoRefusal(
                f"Unsupported buffer_store{width} to {name} for Mojo codegen; numeric {width}-component vector "
                f"value required, got {value_type}"
            )
        if vector_info[0] == "DType.uint32":
            return generated
        return f"({generated}).cast[DType.uint32]()"

    def generate_mojo_buffer_object_dimensions(self, name, buffer_type, args):
        if len(args) > 2:
            raise MojoRefusal(
                f"Unsupported buffer_dimensions of {buffer_type} {name} for Mojo codegen; expected at most one "
                f"count output, got {len(args) - 1}"
            )
        length = self.mojo_buffer_lengths.get(name)
        if length is None:
            raise MojoRefusal(
                f"Unsupported buffer_dimensions of {buffer_type} {name} for Mojo codegen; the buffer has no "
                "size argument"
            )
        if len(args) == 1:
            return length
        target = args[1]
        target_type = self.type_name(self.expression_result_type(target))
        if target_type is None or not self.is_scalar_integer_type(target_type):
            raise MojoRefusal(
                "Unsupported GetDimensions out parameter for Mojo codegen; integer scalar target required: "
                f"{target_type}"
            )
        self.validate_resource_write_access(target, "GetDimensions")
        target_expr = self.generate_expression(target)
        return f"{target_expr} = {self.map_type(target_type)}({length})"

    def is_scalar_numeric_type(self, type_name):
        return self.is_scalar_integer_type(type_name) or type_name in {
            "float",
            "half",
            "double",
        }

    # Helpers

    def mojo_buffer_object_helper_source(self):
        """The append and byte-address helpers requested by this program."""
        code = ""
        pointer = "UnsafePointer[UInt32, MutAnyOrigin]"
        for kind, helper in getattr(self, "mojo_append_helpers", {}).items():
            code += (
                f"def {helper}(buffer: UnsafePointer[{kind}, MutAnyOrigin], capacity: UInt32, "
                f"counter: {pointer}, value: {kind}):\n"
                "    var slot = Atomic[UInt32].fetch_add(counter, UInt32(1))\n"
                "    if slot < capacity:\n"
                "        buffer[Int(slot)] = value\n\n"
            )
        if not getattr(self, "required_mojo_buffer_word_helpers", None):
            return code
        code += "# CrossGL byte-address buffer words\n"
        for kind, width in sorted(self.required_mojo_buffer_word_helpers):
            lanes = 4 if width == 3 else width
            vector = f"SIMD[DType.uint32, {lanes}]"
            if kind == "load":
                words = [
                    f"buffer[word + {lane}]" if lane else "buffer[word]"
                    for lane in range(width)
                ]
                words += ["UInt32(0)"] * (lanes - width)
                code += (
                    f"def crosstl_buffer_load{width}(buffer: {pointer}, word: Int) -> {vector}:\n"
                    f"    return {vector}({', '.join(words)})\n\n"
                )
                continue
            value_type = "UInt32" if width == 1 else vector
            code += f"def crosstl_buffer_store{width}(buffer: {pointer}, word: Int, value: {value_type}):\n"
            if width == 1:
                code += "    buffer[word] = value\n\n"
                continue
            for lane in range(width):
                offset = f"word + {lane}" if lane else "word"
                code += f"    buffer[{offset}] = value[{lane}]\n"
            code += "\n"
        return code
