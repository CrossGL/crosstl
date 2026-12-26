"""Mojo spelling of CrossGL workgroup-shared memory and of pointers into it.

A CrossGL ``shared`` (or ``groupshared``, ``threadgroup``, ``workgroup``) array is one array per thread block. In
Mojo it is ``stack_allocation[N, T, address_space=AddressSpace.SHARED]()``, called in the kernel, which returns a
pointer to the block's array; ``tile[i]`` reads and writes it as before. A two-dimensional ``T tile[A][B]`` is a
shared array of ``A`` rows of ``StaticTuple[T, B]``, so ``tile[i][j]`` still names one element. A helper function
that reads the array takes that pointer as an extra argument, as it takes a buffer. ``semantics/threadgroup_memory.py``
writes a shared scalar, vector or structure as an array of one element. An array used as one value,
``int copy[8] = tile``, is read and written through the pointer as the ``StaticTuple`` its elements make up.
"""

import re

from ..ast import (
    ArrayNode,
    AssignmentNode,
    FunctionCallNode,
    FunctionNode,
    IdentifierNode,
    MemberAccessNode,
    PointerType,
    ReturnNode,
    VariableNode,
)
from ..refusals import MojoRefusal
from .c_family_operands import postfix_operand

__all__ = ["MOJO_SHARED_ADDRESS_SPACES", "MojoSharedMemoryMixin", "accessed_pointer"]

# The CrossGL address-space qualifiers of a pointee that name workgroup-shared memory.
MOJO_SHARED_ADDRESS_SPACES = frozenset(
    {"groupshared", "shared", "threadgroup", "workgroup"}
)
# The qualifiers that name memory a Mojo pointer with no address space reaches: device or generic memory.
MOJO_GENERIC_ADDRESS_SPACES = frozenset(
    {"device", "global", "constant", "thread", "private"}
)


SHARED_ARRAY = "mojo_shared_array"


def _pointer_positions(functions):
    """``(function name, index)`` of every parameter that is a pointer."""
    return {
        (function.name, index)
        for function in functions
        if isinstance(function, FunctionNode)
        for index, parameter in enumerate(function.parameters or [])
        if isinstance(parameter.param_type, PointerType)
        or pointee_type_text(getattr(parameter.param_type, "name", None)) is not None
    }


def _shared_array_values(function, name, pointers):
    """The uses of the shared array ``name`` as one value: copied, assigned, returned or passed to a function.

    ``pointers`` are the :func:`_pointer_positions`: an argument there is the address of the array.
    """
    if any(getattr(p, "name", None) == name for p in function.parameters or []):
        return
    nodes = list(function.body.walk()) if function.body is not None else []
    if any(isinstance(node, VariableNode) and node.name == name for node in nodes):
        return
    for node in nodes:
        if isinstance(node, AssignmentNode):
            values = [node.target, node.value]
        elif isinstance(node, VariableNode):
            values = [node.initial_value]
        elif isinstance(node, ReturnNode):
            values = [node.value]
        elif isinstance(node, FunctionCallNode):
            callee = getattr(node.function, "name", node.function)
            values = [
                argument
                for index, argument in enumerate(node.arguments or [])
                if (callee, index) not in pointers
            ]
        else:
            continue
        for value in values:
            if isinstance(value, IdentifierNode) and value.name == name:
                yield value


def pointee_type_text(type_name):
    """The pointee, with its address space, of a pointer spelled ``T*`` or ``ptr<T>``, as the importers of C dialects
    write it; ``None`` for any other type."""
    text = str(type_name or "").strip()
    if text.endswith("*"):
        return text[:-1].strip()
    if text.startswith("ptr<") and text.endswith(">"):
        return text[len("ptr<") : -1].strip()
    return None


def split_pointee_address_space(pointee):
    """``("threadgroup", "float")`` for the pointee ``threadgroup float``, ``(None, pointee)`` without one."""
    words = str(pointee).split(None, 1)
    if len(words) == 2 and words[0].lower() in (
        MOJO_SHARED_ADDRESS_SPACES | MOJO_GENERIC_ADDRESS_SPACES
    ):
        return words[0].lower(), words[1].strip()
    return None, str(pointee).strip()


def _names_shared_memory(pointee):
    return split_pointee_address_space(pointee)[0] in MOJO_SHARED_ADDRESS_SPACES


# A pointer member read as a value.
_READ = ".as_unsafe_any_origin()"


def accessed_pointer(text):
    """The pointer ``text`` where its memory is accessed or it is assigned, which needs no origin conversion."""
    return text.removesuffix(_READ)


class MojoSharedMemoryMixin:
    """Workgroup-shared memory members of ``MojoCodeGen``."""

    def mojo_pointer_type(self, pointee):
        """The Mojo pointer type for a CrossGL pointee, which may name its address space."""
        space, element_type = split_pointee_address_space(pointee)
        mapped = self.map_type(element_type)
        if space in MOJO_SHARED_ADDRESS_SPACES:
            self.requires_shared_memory_imports = True
            return (
                f"UnsafePointer[{mapped}, MutUntrackedOrigin, "
                "address_space=AddressSpace.SHARED]"
            )
        # Mojo 1.2 cannot infer a pointer's origin from a declaration; MutAnyOrigin is the origin a kernel's
        # buffer arguments carry and allows both reads and writes.
        return f"UnsafePointer[{mapped}, MutAnyOrigin]"

    def mojo_generic_pointer(self, expr, code, target_type):
        """``code``, the value of ``expr``, as a pointer into any memory where ``target_type`` is one."""
        target = pointee_type_text(self.type_name(target_type))
        if target is None or _names_shared_memory(target):
            return code
        source = pointee_type_text(self.type_name(self.expression_result_type(expr)))
        if source is None or not _names_shared_memory(source):
            return code
        return f"{postfix_operand(code)}.address_space_cast[AddressSpace.GENERIC]().as_unsafe_any_origin()"

    def mojo_member_pointer(self, mapped):
        """``mapped``, a pointer type, as the type of a structure member.

        Mojo refuses ``MutAnyOrigin``, the origin of every other pointer, in a member.
        """
        return re.sub(r"\bMutAnyOrigin\]$", "MutUntrackedOrigin]", mapped)

    def mojo_member_pointer_read(self, text, member_type):
        """``text``, a structure's member, as a value: a pointer gets the origin of the other pointers."""
        if not self.is_pointer_type_name(self.type_name(member_type)):
            return text
        mapped = self.map_type(member_type)
        return text if self.mojo_member_pointer(mapped) == mapped else text + _READ

    def mojo_written_pointer(self, expr, code):
        """``code``, the argument ``expr`` of a ``mut`` parameter: a structure's pointer member in the parameter's type."""
        if not isinstance(expr, MemberAccessNode) or not code.endswith(_READ):
            return code
        mapped = self.map_type(self.expression_result_type(expr))
        return f"UnsafePointer(to={accessed_pointer(code)}).bitcast[{mapped}]()[]"

    def mojo_member_pointer_value(self, target, target_type, value):
        """``value`` as it is assigned to ``target``, with the origin of a structure's pointer member."""
        if not isinstance(target, MemberAccessNode) or target_type is None:
            return value
        mapped = self.map_type(target_type)
        if self.mojo_member_pointer(mapped) == mapped:
            return value
        return f"({value}).unsafe_origin_cast[MutUntrackedOrigin]()"

    def mojo_pointer_member_constructor(self, fields):
        """The member-wise constructor of a structure with pointer members, from pointers of any origin.

        ``fields`` lists each member's name and Mojo type. Without a pointer among them ``@fieldwise_init`` writes it.
        """
        if all(self.mojo_member_pointer(mapped) == mapped for _, mapped in fields):
            return ""
        code = f"    def __init__(out self, {', '.join(f'{n}: {t}' for n, t in fields)}):\n"
        for name, mapped in fields:
            cast = ".unsafe_origin_cast[MutUntrackedOrigin]()"
            suffix = "" if self.mojo_member_pointer(mapped) == mapped else cast
            code += f"        self.{name} = {name}{suffix}\n"
        return f"\n{code}"

    def mojo_shared_declared_type(self, node):
        if isinstance(node, ArrayNode):
            return self.array_declared_type(node)
        return self.variable_declared_type(node)

    def mojo_shared_pointer_type_name(self, node):
        """The CrossGL pointer type of a shared array's Mojo pointer, ``threadgroup <element>*``."""
        name = getattr(node, "name", None)
        declared = self.mojo_shared_declared_type(node)
        if not declared or not self.is_array_type_name(declared):
            raise MojoRefusal(
                f"Mojo workgroup-shared scalar '{name}': only shared arrays have a Mojo spelling, a "
                "stack_allocation in AddressSpace.SHARED"
            )
        element_type, size = self.parse_array_type_name(declared)
        size = self.format_array_size(size)
        if size is None or getattr(node, "initial_value", None) is not None:
            raise MojoRefusal(
                f"Mojo workgroup-shared array '{name}' needs a fixed size and no initializer"
            )
        return f"threadgroup {element_type}*", element_type, size

    def generate_mojo_shared_declaration(self, node, indent):
        """``var tile = stack_allocation[N, T, address_space=AddressSpace.SHARED]()`` in the kernel."""
        pointer_type, element_type, size = self.mojo_shared_pointer_type_name(node)
        self.requires_shared_memory_imports = True
        name = getattr(node, "name", None)
        self.register_variable_type(name, pointer_type)
        return (
            f"{'    ' * indent}var {self.mojo_identifier(name)} = stack_allocation[{size}, "
            f"{self.map_type(element_type)}, address_space=AddressSpace.SHARED]()\n"
        )

    def mark_mojo_shared_array_values(self, program):
        """Note on each use of a shared array as one value the CrossGL array type it has."""
        self.mojo_module_shared_variables = {}
        stages = list((getattr(program, "stages", None) or {}).values())
        module_functions = list(getattr(program, "functions", None) or [])
        scopes = [
            (
                [
                    *module_functions,
                    *(getattr(stage, "local_functions", None) or []),
                    getattr(stage, "entry_point", None),
                ],
                getattr(stage, "local_variables", None) or [],
            )
            for stage in stages
        ]
        scopes.append(
            (
                [*module_functions, *(f for scope in scopes for f in scope[0])],
                getattr(program, "global_variables", None) or [],
            )
        )
        for functions, variables in scopes:
            pointers = _pointer_positions(functions)
            for node in variables:
                declared = self.mojo_shared_declared_type(node)
                if not self.is_mojo_shared_variable(node) or not declared:
                    continue
                for function in functions:
                    if isinstance(function, FunctionNode):
                        for value in _shared_array_values(
                            function, node.name, pointers
                        ):
                            value.annotations[SHARED_ARRAY] = declared

    def mojo_shared_array_value(self, expr):
        """``tile.bitcast[StaticTuple[T, N]]()[]`` for a use of a shared array as one value, else ``None``."""
        if not isinstance(expr, IdentifierNode) or SHARED_ARRAY not in expr.annotations:
            return None
        array_type = self.map_type(expr.annotations[SHARED_ARRAY])
        return f"{self.mojo_identifier(expr.name)}.bitcast[{array_type}]()[]"

    def mojo_stage_shared_arguments(self, stage):
        """The shared arrays of a stage, by name, as the pointer types helper functions take them as."""
        arguments = {}
        for node in getattr(stage, "local_variables", []) or []:
            if self.is_mojo_shared_variable(node):
                arguments[node.name] = self.mojo_shared_pointer_type_name(node)[0]
        return arguments

    def mojo_program_shared_arguments(self, program):
        """The shared arrays of the program and its stages; a function outside the stages takes the ones it reads."""
        arguments = {
            name: self.mojo_shared_pointer_type_name(node)[0]
            for name, node in self.mojo_module_shared_variables.items()
        }
        for stage in (getattr(program, "stages", None) or {}).values():
            for name, pointer_type in self.mojo_stage_shared_arguments(stage).items():
                arguments.setdefault(name, pointer_type)
        return arguments

    def declare_mojo_module_shared_variable(self, node):
        """Note workgroup memory declared outside every function, which each kernel that reaches it allocates."""
        if not self.is_mojo_shared_variable(node):
            return False
        self.mojo_module_shared_variables[node.name] = node
        self.register_variable_type(
            node.name, self.mojo_shared_pointer_type_name(node)[0]
        )
        return True

    def is_mojo_kernel_local(self, name):
        """Whether a kernel declares the module's variable ``name`` as its own local."""
        return (
            self.is_mojo_private_global_name(name)
            or name in self.mojo_module_shared_variables
        )

    def mojo_kernel_shared_declarations(self, entry, stage, indent):
        """The allocations of the workgroup memory of a kernel: its stage's and what it uses of the module's."""
        return self.generate_function_local_shared_declarations(
            stage, indent
        ) + self.mojo_module_shared_declarations(entry, indent)

    def mojo_module_shared_declarations(self, entry, indent):
        """The allocations of the module's workgroup memory that ``entry`` or a function it calls names."""
        captured = self.stage_local_function_extra_params
        used = {name for name, _type_name in captured.get(entry.name, [])}
        for node in entry.body.walk() if entry.body is not None else ():
            if isinstance(node, IdentifierNode):
                used.add(node.name)
            elif isinstance(node, FunctionCallNode):
                callee = getattr(node.function, "name", node.function)
                used |= {name for name, _type_name in captured.get(callee, [])}
        return "".join(
            self.generate_mojo_shared_declaration(node, indent)
            for name, node in self.mojo_module_shared_variables.items()
            if name in used
        )
