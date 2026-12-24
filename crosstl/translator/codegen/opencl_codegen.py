"""CrossGL to OpenCL C 3.0 code generator.

A CrossGL compute stage becomes one ``__kernel`` function (OpenCL C 3.0 section 6.7.1). OpenCL C has no
program-scope resources, so the stage's declarations become the kernel's arguments and locals:

- a ``buffer`` is a ``__global`` pointer argument, ``const`` when it is ``readonly``;
- a ``uniform`` scalar, vector or structure is an argument passed by value, and a ``uniform`` array a
  ``__constant`` pointer argument;
- a ``shared`` variable is a ``__local`` variable of the kernel's outermost block (section 6.7.1).

A function that reads one of them takes it as an extra argument, appended after its own parameters, and every call
passes it on. ``out`` and ``inout`` parameters are pointers to the caller's variable. Program constants are
``__constant`` variables. The stage's ``local_size`` is the kernel's ``reqd_work_group_size``. A kernel may not be
called ``main``, so the entry ``main`` is written ``compute_main``.

Every construct the emitter has no faithful spelling for raises :class:`~.opencl_refusals.OpenCLLoweringRefused`:
other stages, textures and samplers, matrices, bool vectors, function overloads, recursion, and the layouts OpenCL C
gives otherwise than CrossGL's buffers (a 3-lane vector or a ``bool`` inside a buffer structure).
"""

from __future__ import annotations

from dataclasses import dataclass

from .. import ast as A
from ..semantics.double_literals import type_double_literals
from ..semantics.helpers import is_helper
from .opencl_builtins import WORK_ITEM_VALUES as _BUILTIN_VALUES
from .opencl_builtins import convert, helper_definition, needs_subgroups
from .opencl_expressions import OpenCLExpressionMixin, Symbol, call_name
from .opencl_names import cl_name
from .opencl_refusals import OpenCLLoweringRefused, refuse
from .opencl_rules import (  # noqa: F401  (registers the rule-table entries)
    OPENCL_RULE_ENTRIES,
)
from .opencl_statements import OpenCLStatementMixin
from .opencl_subgroups import (  # noqa: F401  (registers the native rotations)
    lower_wave_operation,
)
from .opencl_types import VOID, CLType, convert_type, declaration, literal_int, spell
from .stage_refusals import StageUnsupportedError

__all__ = ["OpenCLCodeGen", "OpenCLLoweringRefused"]

_INDENT = "    "
_KERNEL_ONLY_REASON = (
    "a __kernel enqueued over an NDRange is the only entry point, and there is no graphics or ray-tracing "
    "pipeline to run another stage"
)
_RESOURCE_QUALIFIERS = ("buffer", "uniform", "shared", "storage", "workgroup")
# The kind of kernel resource each declaration qualifier makes.
_RESOURCE_KINDS = {
    "buffer": "buffer",
    "storage": "buffer",
    "uniform": "uniform",
    "shared": "shared",
    "workgroup": "shared",
}
_STAGE_ATTRIBUTES = frozenset(
    {
        "compute",
        "kernel",
        "vertex",
        "fragment",
        "geometry",
        "mesh",
        "task",
        "amplification",
        "hull",
        "domain",
    }
)
# Function-form built-in parameters: WGSL's names and the CrossGL compute built-in each one is.
_BUILTIN_PARAMETERS = {
    "global_invocation_id": "gl_GlobalInvocationID",
    "local_invocation_id": "gl_LocalInvocationID",
    "workgroup_id": "gl_WorkGroupID",
    "num_workgroups": "gl_NumWorkGroups",
    "local_invocation_index": "gl_LocalInvocationIndex",
    "subgroup_size": "gl_SubgroupSize",
    "subgroup_invocation_id": "gl_SubgroupInvocationID",
    "num_subgroups": "gl_NumSubgroups",
    "subgroup_id": "gl_SubgroupID",
}
_PARAMETER_MODES = {"in": "in", "out": "out", "inout": "inout", "const": "in"}
# The address space of the memory a pointer parameter with each qualifier points into.
_POINTER_SPACES = {
    "buffer": "__global",
    "storage": "__global",
    "shared": "__local",
    "workgroup": "__local",
}


@dataclass(frozen=True)
class _Unit:
    """What one compute stage contributes to the program: declarations as ``(name, text)`` pairs and kernels."""

    structs: list
    constants: list
    helpers: list
    functions: list
    kernels: list
    half: bool
    double: bool


class _Resource:
    """A kernel resource: its CrossGL name, OpenCL C name, kind, type and kernel declarator."""

    def __init__(self, name, kind, cl_type, parameter, members=None):
        self.name = name
        self.cl = cl_name(name)
        self.kind = kind
        self.type = cl_type
        self.parameter = parameter
        # A constant block's members, each read by its own name: source name -> (OpenCL C member, type).
        self.members = members or {}
        self.names = set(self.members) if kind == "cbuffer" else {name}

    def symbols(self):
        """The names this resource declares and the symbol each one reads."""
        if self.kind == "cbuffer":
            return {
                member: Symbol(f"{self.cl}.{cl}", t, "", "uniform")
                for member, (cl, t) in self.members.items()
            }
        return {self.name: self.symbol()}

    def symbol(self):
        space = {"buffer": "__global", "shared": "__local", "uniform": "__constant"}[
            self.kind
        ]
        if self.kind == "uniform" and self.type.kind != "pointer":
            space = ""
        return Symbol(self.cl, self.type, space, self.kind)

    def capture_declarator(self):
        """The parameter a function that reads this resource takes it through."""
        if self.kind == "cbuffer":
            return self.parameter
        if self.kind == "shared":
            t = self.type
            if t.kind != "array":
                refuse(
                    f"resource: the workgroup variable '{self.name}' is read by a function; only workgroup "
                    "arrays are passed to functions"
                )
            return f"__local {declaration(t, self.cl)}"
        return self.parameter


class OpenCLCodeGen(OpenCLExpressionMixin, OpenCLStatementMixin):
    """Writes OpenCL C 3.0 kernels for CrossGL compute programs."""

    def generate(self, ast):
        """The OpenCL C source of ``ast``, or :class:`OpenCLLoweringRefused`.

        Each compute stage is one ``__kernel`` of the program. A program without a compute stage is a library of
        functions, which OpenCL C compiles as it is (``clCompileProgram`` needs no kernel).
        """
        type_double_literals(ast)
        stages, entries = self._entries(ast)
        if len(stages) <= 1:
            return self._assemble(
                [self._unit(ast, stages[0] if stages else None, entries)]
            )
        return self._assemble([self._unit(ast, stage, ()) for stage in stages])

    def _unit(self, ast, stage, entries):
        """The declarations one compute stage (or the function-form entries) needs, and its kernels."""
        self._reset(ast)
        self._collect_structs(ast, stage)
        self._collect_constants(ast)
        if stage is not None:
            self.workgroup_size = self._workgroup_size(stage)
        self._collect_resources(ast, stage)
        self._collect_functions(ast, stage, entries)
        self._compute_captures()
        structs = self._struct_lines()
        constants = self._constant_lines()
        functions = [
            (cl_name(name), self._prototype(name) + ";", self._function_text(name))
            for name in self.function_order
        ]
        if stage is not None:
            kernels = [self._kernel_text(stage)]
        else:
            kernels = [self._function_kernel_text(entry) for entry in entries]
        return _Unit(
            structs=structs,
            constants=constants,
            helpers=[(key, self.helpers[key][1]) for key in self.helper_order],
            functions=functions,
            kernels=kernels,
            half=self.uses_half,
            double=self.uses_double,
        )

    def _assemble(self, units):
        """One OpenCL C program from the units: the declarations they share once, then every kernel."""
        structs, functions, kernels, helpers, constants = {}, {}, {}, {}, {}
        for unit in units:
            for cl, text in unit.structs:
                if structs.setdefault(cl, text) != text:
                    refuse(
                        f"structure: two compute stages declare the structure '{cl}' differently"
                    )
            for key, text in unit.helpers:
                helpers.setdefault(key, text)
            for line in unit.constants:
                constants.setdefault(line, line)
            for cl, prototype, text in unit.functions:
                if functions.setdefault(cl, (prototype, text)) != (prototype, text):
                    refuse(
                        f"function: '{cl}' reads different resources in two compute stages, so it has no one "
                        "OpenCL C definition"
                    )
            for name, text in unit.kernels:
                if name in kernels:
                    refuse(f"stage: two compute kernels are written '{name}'")
                kernels[name] = text
        clashes = sorted(set(kernels) & set(functions))
        if clashes:
            refuse(f"stage: the kernel name '{clashes[0]}' is also a function's")
        self.uses_half = any(unit.half for unit in units)
        self.uses_double = any(unit.double for unit in units)
        parts = [self._header()]
        for block in (
            list(structs.values()),
            list(constants.values()),
            list(helpers.values()),
            [prototype for prototype, _ in functions.values()],
        ):
            if block:
                parts.append("\n".join(block))
        parts.extend(text for _, text in functions.values())
        parts.extend(kernels.values())
        return "\n\n".join(part for part in parts if part) + "\n"

    # State --------------------------------------------------------------------------------------------------------
    def _reset(self, ast):
        self.ast = ast
        self.scopes = [{}]
        self.structs = {}
        self.struct_order = []
        self.struct_fields = {}
        self.constant_values = {}
        self.constants = []
        self.resources = {}
        self.resource_order = []
        self.functions = {}
        self.function_order = []
        self.signatures = {}
        self.captures = {}
        self.helpers = {}
        self.helper_order = []
        self.uses_half = False
        self.uses_double = False
        self.in_compute = False
        self.workgroup_size = None
        self.return_type = VOID
        self.current_function = None
        self.work_item_aliases = {}

    def note_type(self, t):
        if t is not None and t.kind == "value" and t.value.kind == "f":
            if t.value.bits == 16:
                self.uses_half = True
            elif t.value.bits == 64:
                self.uses_double = True

    def note_declared(self, t):
        while t.kind in ("array", "pointer"):
            t = t.element
        self.note_type(t)

    def note_work_item(self, name):
        _ = needs_subgroups(name)

    def require_helper(self, name, t):
        key = (name, spell(t))
        if key not in self.helpers:
            self.helpers[key] = helper_definition(name, t)
            self.helper_order.append(key)
        return self.helpers[key][0]

    def require_built_helper(self, key, build):
        """The name of the helper ``key``; ``build()`` returns its ``(name, definition)`` the first time."""
        if key not in self.helpers:
            self.helpers[key] = build()
            self.helper_order.append(key)
        return self.helpers[key][0]

    # Program shape ------------------------------------------------------------------------------------------------
    def _entries(self, ast):
        """The program's compute stages, or its function-form compute entries (``@compute fn``).

        OpenCL C has no graphics or ray-tracing pipeline: a ``__kernel`` enqueued over an NDRange is its only entry
        point (OpenCL C 3.0 section 6.7.1), so every other stage is refused by name.
        """
        stages = getattr(ast, "stages", None) or {}
        if isinstance(stages, dict):
            items = list(stages.items())
        else:
            items = [(getattr(s, "stage", None), s) for s in stages]
        compute, others = [], set()
        for key, stage in items:
            kind = getattr(stage, "stage", key)
            kind = str(getattr(kind, "value", kind)).split(".")[-1].lower()
            if kind != "compute":
                others.add(kind)
                continue
            compute.append(stage)
        entries = []
        for function in getattr(ast, "functions", None) or []:
            names = {
                attribute.name
                for attribute in getattr(function, "attributes", None) or []
            }
            stage_names = names & _STAGE_ATTRIBUTES
            others |= stage_names - {"compute", "kernel"}
            if stage_names & {"compute", "kernel"}:
                entries.append(function)
        if others:
            raise StageUnsupportedError(
                "opencl", "OpenCL C", sorted(others), _KERNEL_ONLY_REASON
            )
        if compute and entries:
            refuse("stage: a program with both a compute stage and compute functions")
        return compute, entries

    def _workgroup_size(self, stage):
        config = getattr(stage, "execution_config", None) or {}
        # ``@ numthreads(x, y, z)`` and ``@ workgroup_size``, as HLSL, Slang and WGSL entries carry, are one tuple.
        for name in ("local_size", "workgroup_size", "numthreads"):
            if name in config:
                sizes = [
                    literal_int(str(size).rstrip("uU"), self.constant_values)
                    for size in config[name]
                ]
                if any(size is None or size <= 0 for size in sizes):
                    refuse(f"stage: {name} is not three positive integer literals")
                return tuple(sizes)
        sizes = []
        for axis in ("local_size_x", "local_size_y", "local_size_z"):
            if axis not in config:
                sizes.append(
                    1
                    if sizes
                    or any(a in config for a in ("local_size_y", "local_size_z"))
                    else None
                )
                continue
            size = literal_int(config[axis], self.constant_values)
            if size is None or size <= 0:
                refuse(f"stage: {axis} is not a positive integer literal")
            sizes.append(size)
        if all(size is None for size in sizes):
            return None
        return tuple(1 if size is None else size for size in sizes)

    def _collect_structs(self, ast, stage):
        nodes = list(getattr(ast, "structs", None) or []) + list(
            getattr(stage, "local_structs", None) or []
        )
        for node in nodes:
            if isinstance(node, A.EnumNode):
                refuse(f"enumeration: '{node.name}' has no OpenCL C lowering yet")
            if node.name in self.structs:
                refuse(f"structure: '{node.name}' is declared twice")
            if getattr(node, "generic_params", None):
                refuse(
                    f"structure: the generic structure '{node.name}' has no OpenCL C lowering"
                )
            self.structs[node.name] = node
        names = set()
        for node in nodes:
            fields = []
            for member in node.members:
                if getattr(member, "default_value", None) is not None:
                    refuse(
                        f"structure: the member '{node.name}.{member.name}' has a default value"
                    )
                t = convert_type(member.member_type, self.structs, self.constant_values)
                if t.kind in ("void", "pointer") or (
                    t.kind == "array" and t.size is None
                ):
                    refuse(
                        f"structure: the member '{node.name}.{member.name}' has no OpenCL C type"
                    )
                self.note_declared(t)
                fields.append((member.name, cl_name(member.name), t))
            self.struct_fields[node.name] = fields
            cl = cl_name(node.name)
            if cl in names:
                refuse(f"structure: two structures are written '{cl}'")
            names.add(cl)
        self.struct_order = self._dependency_order(nodes)

    def _dependency_order(self, nodes):
        order, visiting = [], set()

        def visit(name):
            if name in order:
                return
            if name in visiting:
                refuse(f"structure: '{name}' contains itself")
            visiting.add(name)
            for _, _, t in self.struct_fields[name]:
                while t.kind == "array":
                    t = t.element
                if t.kind == "struct":
                    visit(t.name)
            visiting.discard(name)
            order.append(name)

        for node in nodes:
            visit(node.name)
        return order

    def struct_members(self, name):
        return [(cl, t) for _, cl, t in self.struct_fields[name]]

    def struct_member(self, name, member):
        for source, cl, t in self.struct_fields.get(name, []):
            if source == member:
                return cl, t
        refuse(f"member: '{name}' has no member '{member}'")

    def struct_name(self, name):
        return cl_name(name)

    def _collect_constants(self, ast):
        for node in getattr(ast, "constants", None) or []:
            if node.name in self.constant_values:
                refuse(f"constant: '{node.name}' is declared twice")
            t = convert_type(node.const_type, self.structs, self.constant_values)
            self.note_declared(t)
            self.constants.append((node, t))
            self.constant_values[node.name] = node.value
        for node in getattr(ast, "global_variables", None) or []:
            qualifiers = set(getattr(node, "qualifiers", None) or [])
            if _resource_kinds(node):
                continue
            if "const" not in qualifiers or node.initial_value is None:
                refuse(
                    f"global: the program-scope variable '{node.name}' is private to each invocation, which "
                    "OpenCL C has no program-scope spelling for"
                )
            t = convert_type(node.var_type, self.structs, self.constant_values)
            self.note_declared(t)
            self.constants.append(
                (A.ConstantNode(node.name, node.var_type, node.initial_value), t)
            )
            self.constant_values[node.name] = node.initial_value

    def _constant_lines(self):
        lines = []
        for node, t in self.constants:
            name = cl_name(node.name)
            lines.append(
                f"__constant {declaration(t, name)} = {self.initializer(node.value, t)};"
            )
            self.scopes[0][node.name] = Symbol(name, t, "__constant", "constant")
        return lines

    def _collect_resources(self, ast, stage):
        nodes = [
            node
            for node in getattr(ast, "global_variables", None) or []
            if _resource_kinds(node)
        ] + list(getattr(stage, "local_variables", None) or [])
        for node in nodes:
            if self._work_item_input(node):
                continue
            qualifiers = set(getattr(node, "qualifiers", None) or [])
            kinds = _resource_kinds(node)
            if len(kinds) != 1:
                refuse(
                    f"resource: the stage variable '{node.name}' is not a buffer, uniform or shared variable"
                )
            if node.name in self.resources:
                refuse(f"resource: '{node.name}' is declared twice")
            if getattr(node, "initial_value", None) is not None:
                refuse(f"resource: the {kinds[0]} '{node.name}' has an initializer")
            resource = self._resource(node, kinds[0], qualifiers)
            self.resources[node.name] = resource
            self.resource_order.append(node.name)
        blocks = list(getattr(ast, "cbuffers", None) or []) + list(
            getattr(stage, "local_cbuffers", None) or []
        )
        for block in blocks:
            self._constant_block(block)

    def _work_item_input(self, node):
        """Bind a stage input that names a compute built-in (``uint3 id @input @gl_GlobalInvocationID``) to it.

        OpenCL C reads work-item values through functions (section 6.15.1), so the input is not a kernel argument:
        each read of its name is the built-in's work-item function.
        """
        attributes = [a.name for a in getattr(node, "attributes", None) or []]
        if "input" not in attributes:
            return False
        builtins = [name for name in attributes if name in _BUILTIN_VALUES]
        if len(builtins) != 1:
            return False
        builtin = builtins[0]
        lanes = _BUILTIN_VALUES[builtin][1]
        t = convert_type(node.var_type, self.structs, self.constant_values)
        if not (
            t.kind == "value"
            and t.value.kind == "u"
            and t.value.bits == 32
            and t.lanes == lanes
        ):
            refuse(
                f"resource: the input '{node.name}' reads {builtin}, whose OpenCL C value is not a {spell(t)}"
            )
        if node.name in self.work_item_aliases:
            refuse(f"resource: '{node.name}' is declared twice")
        self.work_item_aliases[node.name] = builtin
        return True

    def _constant_block(self, block):
        """A constant block: a structure of its members, passed to the kernel by value (OpenCL C 3.0 section 6.11)."""
        if block.name in self.resources or block.name in self.structs:
            refuse(
                f"resource: the constant block '{block.name}' is named like another declaration"
            )
        members, fields = {}, []
        for member in block.members or []:
            if member.name in members or any(
                member.name in r.names for r in self.resources.values()
            ):
                refuse(
                    f"resource: the constant block member '{member.name}' is declared twice"
                )
            t = convert_type(member.member_type, self.structs, self.constant_values)
            if t.kind in ("void", "pointer") or (t.kind == "array" and t.size is None):
                refuse(
                    f"resource: the constant block member '{block.name}.{member.name}' has no OpenCL C type"
                )
            if t.is_value and t.value.bits == 16:
                refuse(
                    f"resource: the constant block member '{block.name}.{member.name}' is a half value"
                )
            self.note_declared(t)
            members[member.name] = (cl_name(member.name), t)
            fields.append((member.name, cl_name(member.name), t))
        if not fields:
            refuse(f"resource: the constant block '{block.name}' has no members")
        type_name = f"{block.name}_t"
        self.structs[type_name] = block
        self.struct_fields[type_name] = fields
        self.struct_order.append(type_name)
        block_type = CLType("struct", name=type_name)
        self._check_buffer_layout(block_type, block.name)
        resource = _Resource(
            f"{block.name}_values", "cbuffer", block_type, None, members
        )
        resource.parameter = f"{cl_name(type_name)} {resource.cl}"
        self.resources[resource.name] = resource
        self.resource_order.append(resource.name)

    def _resource(self, node, kind, qualifiers):
        if kind == "buffer" and _structured_buffer(node.var_type) is not None:
            t = None
        else:
            t = convert_type(node.var_type, self.structs, self.constant_values)
            self.note_declared(t)
        cl = cl_name(node.name)
        if kind == "buffer":
            structured = _structured_buffer(node.var_type)
            if structured is not None:
                element = convert_type(
                    structured[1], self.structs, self.constant_values
                )
                self.note_declared(element)
                if structured[0] == "StructuredBuffer":
                    qualifiers = set(qualifiers) | {"readonly"}
            elif t.kind == "array" and t.size is None:
                element = t.element
            elif t.kind == "pointer":
                element = t.element
            else:
                refuse(
                    f"resource: the buffer '{node.name}' is not a runtime-sized array"
                )
            self._check_buffer_layout(element, node.name)
            readonly = (
                "readonly" in qualifiers
                or ("read" in qualifiers and "read_write" not in qualifiers)
                or getattr(node.var_type, "access_mode", None) == "readonly"
            )
            pointer = CLType(
                "pointer", element=element, space="__global", const=readonly
            )
            return _Resource(node.name, kind, pointer, declaration(pointer, cl))
        if kind == "uniform":
            if t.kind == "array":
                if t.size is None:
                    refuse(f"resource: the uniform array '{node.name}' has no length")
                self._check_buffer_layout(t.element, node.name)
                pointer = CLType(
                    "pointer", element=t.element, space="__constant", const=True
                )
                return _Resource(node.name, kind, pointer, declaration(pointer, cl))
            if t.kind == "value" and (t.is_bool or t.value.bits == 16):
                refuse(
                    f"resource: the uniform '{node.name}' is a {spell(t)}, which an OpenCL C kernel argument "
                    "may not be (section 6.11)"
                )
            if t.kind == "struct":
                self._check_buffer_layout(t, node.name)
            elif t.kind != "value":
                refuse(
                    f"resource: the uniform '{node.name}' has no OpenCL C kernel argument type"
                )
            return _Resource(node.name, kind, t, declaration(t, cl))
        if t.kind == "array" and t.size is None:
            refuse(f"resource: the workgroup array '{node.name}' has no length")
        if t.kind not in ("value", "struct", "array"):
            refuse(
                f"resource: the workgroup variable '{node.name}' has no OpenCL C type"
            )
        return _Resource(node.name, kind, t, None)

    def _check_buffer_layout(self, t, name):
        """Refuse buffer elements whose OpenCL C layout differs from CrossGL's (3-lane vectors and bools)."""
        if t.kind == "array":
            self._check_buffer_layout(t.element, name)
        elif t.kind == "struct":
            for member, _, member_type in self.struct_fields[t.name]:
                inner = member_type
                while inner.kind == "array":
                    inner = inner.element
                if inner.kind == "value" and inner.lanes == 3:
                    refuse(
                        f"resource: '{name}' holds the 3-lane vector member '{t.name}.{member}', which OpenCL C "
                        "pads to 4 lanes inside a structure"
                    )
                self._check_buffer_layout(member_type, name)
        elif t.kind == "value" and t.is_bool:
            refuse(
                f"resource: '{name}' holds bool values, whose size OpenCL C leaves to the implementation"
            )

    # Functions ----------------------------------------------------------------------------------------------------
    def _collect_functions(self, ast, stage, entries=()):
        entry_ids = {id(entry) for entry in entries}
        nodes = [
            node
            for node in list(getattr(ast, "functions", None) or []) + list(
                getattr(stage, "local_functions", None) or []
            )
            if id(node) not in entry_ids
        ]
        self.entry_names = set()
        for entry in entries:
            cl = "compute_main" if entry.name == "main" else cl_name(entry.name)
            if cl in self.entry_names:
                refuse(f"stage: two compute entries are written '{cl}'")
            self.entry_names.add(cl)
        written = {
            resource.cl for resource in self.resources.values()
        } | self.entry_names
        for node in nodes:
            if node.name in self.functions:
                refuse(
                    f"function: '{node.name}' is overloaded, which OpenCL C has no lowering for"
                )
            if node.body is None:
                refuse(f"function: '{node.name}' has no body")
            if getattr(node, "generic_params", None):
                refuse(
                    f"function: the generic function '{node.name}' has no OpenCL C lowering"
                )
            if node.name in self.structs or node.name in self.resources:
                refuse(
                    f"function: '{node.name}' is also the name of a structure or resource"
                )
            cl = cl_name(node.name)
            if cl in written:
                refuse(f"function: two declarations are written '{cl}'")
            written.add(cl)
            self.functions[node.name] = node
            self.function_order.append(node.name)
            self.signatures[node.name] = self._signature(node)

    def _signature(self, node):
        return_type = convert_type(node.return_type, self.structs, self.constant_values)
        if return_type.kind in ("array", "pointer"):
            refuse(
                f"function: '{node.name}' returns a {return_type.kind}, which C cannot"
            )
        self.note_declared(return_type)
        parameters = []
        for parameter in node.parameters or []:
            qualifiers = list(getattr(parameter, "qualifiers", None) or [])
            modes = [_PARAMETER_MODES[q] for q in qualifiers if q in _PARAMETER_MODES]
            spaces = sorted(
                {_POINTER_SPACES[q] for q in qualifiers if q in _POINTER_SPACES}
            )
            unknown = [
                q
                for q in qualifiers
                if q not in _PARAMETER_MODES
                and q not in _POINTER_SPACES
                and q != "readonly"
            ]
            if unknown or getattr(parameter, "attributes", None):
                refuse(
                    f"function: the parameter '{parameter.name}' of '{node.name}' has qualifiers {unknown}"
                )
            mode = "in"
            for candidate in modes:
                if candidate != "in":
                    mode = candidate
            t = convert_type(parameter.param_type, self.structs, self.constant_values)
            if spaces:
                t = self._pointer_parameter(
                    node, parameter, t, spaces, mode, qualifiers
                )
            elif t.kind in ("void", "pointer"):
                refuse(
                    f"function: the parameter '{parameter.name}' of '{node.name}' has type {t.kind}"
                )
            if (
                t.kind == "array"
                and mode == "in"
                and _writes_name(node.body, parameter.name)
            ):
                refuse(
                    f"function: '{node.name}' writes its array parameter '{parameter.name}', which C passes by "
                    "reference"
                )
            self.note_declared(t)
            parameters.append((parameter.name, cl_name(parameter.name), t, mode))
        return return_type, parameters

    def _pointer_parameter(self, node, parameter, t, spaces, mode, qualifiers):
        """The OpenCL C pointer a ``buffer T*`` or ``shared T*`` parameter is: ``__global T*`` or ``__local T*``.

        The address space is part of an OpenCL C pointer type (section 6.7), so the parameter keeps the space of
        the memory it points into, and a call passes the kernel's buffer or workgroup pointer as it is.
        """
        where = f"the parameter '{parameter.name}' of '{node.name}'"
        if t.kind != "pointer" or t.element.kind in ("void", "pointer", "array"):
            refuse(
                f"function: {where} is a {spaces[0]} variable but not a pointer to values"
            )
        if len(spaces) != 1:
            refuse(f"function: {where} names two address spaces")
        if mode != "in":
            refuse(
                f"function: {where} is an {mode} pointer, which OpenCL C output does not lower"
            )
        space = spaces[0]
        if space == "__global":
            self._check_buffer_layout(t.element, parameter.name)
        self.note_declared(t.element)
        return CLType(
            "pointer",
            element=t.element,
            space=space,
            const=t.const or "readonly" in qualifiers,
        )

    def _compute_captures(self):
        direct, calls = {}, {}
        for name in self.function_order:
            # A parameter hides a resource in the whole function, and a helper a semantic pass added reads none.
            names = _identifier_names(self.functions[name].body) - {
                parameter[0] for parameter in self.signatures[name][1]
            }
            if is_helper(self.functions[name]):
                names = set()
            own = _declared_names(self.functions[name].body)
            used = [r for r in self.resource_order if self.resources[r].names & names]
            shadowed = (
                sorted(set().union(*(self.resources[r].names for r in used)) & own)
                if used
                else []
            )
            if shadowed:
                refuse(
                    f"function: '{name}' declares '{shadowed[0]}', the name of a kernel resource"
                )
            direct[name] = set(used)
            calls[name] = _called_names(self.functions[name].body) & set(self.functions)
        self._refuse_recursion(calls)
        for name in self.function_order:
            reached, pending = set(), [name]
            needed = set()
            while pending:
                current = pending.pop()
                if current in reached:
                    continue
                reached.add(current)
                needed |= direct[current]
                pending.extend(calls[current])
            self.captures[name] = [r for r in self.resource_order if r in needed]

    def _refuse_recursion(self, calls):
        state = {}

        def visit(name):
            if state.get(name) == 1:
                refuse(
                    f"function: '{name}' is recursive, which OpenCL C forbids (section 6.11)"
                )
            if state.get(name) == 2:
                return
            state[name] = 1
            for callee in sorted(calls[name]):
                visit(callee)
            state[name] = 2

        for name in self.function_order:
            visit(name)

    def _prototype(self, name):
        return_type, parameters = self.signatures[name]
        texts = []
        for _, cl, t, mode in parameters:
            if mode != "in" and t.kind != "array":
                texts.append(f"{spell(t)}* {cl}")
            else:
                texts.append(declaration(t, cl))
        for resource in self.captures[name]:
            texts.append(self.resources[resource].capture_declarator())
        return f"{spell(return_type)} {cl_name(name)}({', '.join(texts) or 'void'})"

    def _function_text(self, name):
        node = self.functions[name]
        return_type, parameters = self.signatures[name]
        self.current_function = name
        self.return_type = return_type
        self.in_compute = True
        self.push_scope()
        for resource in self.captures[name]:
            for source, symbol in self.resources[resource].symbols().items():
                self.declare(source, symbol)
        for source, cl, t, mode in parameters:
            if mode != "in" and t.kind != "array":
                self.declare(source, Symbol(f"(*{cl})", t, "", "out"))
            else:
                self.declare(source, Symbol(cl, t, "", "param"))
        lines = self.block_lines(node.body.statements, 1, scoped=False)
        self.pop_scope()
        self.current_function = None
        return "\n".join([self._prototype(name) + " {", *lines, "}"])

    def user_call(self, name, arguments):
        return_type, parameters = self.signatures[name]
        if len(arguments) != len(parameters):
            refuse(
                f"function: '{name}' takes {len(parameters)} arguments, not {len(arguments)}"
            )
        texts = []
        for argument, (_, _, t, mode) in zip(arguments, parameters):
            if t.kind == "pointer":
                texts.append(self._pointer_argument(name, argument, t))
                continue
            if mode == "in":
                if t.kind == "array":
                    text, source = self.expression(argument)
                    if source != t:
                        refuse(
                            f"function: an argument of '{name}' is not its array type"
                        )
                    texts.append(text)
                else:
                    texts.append(self.typed(argument, t))
                continue
            if isinstance(argument, A.MemberAccessNode):
                _, base_type, _ = self.lvalue(argument.object_expr)
                if base_type.is_vector:
                    refuse(
                        f"function: a vector lane passed to the {mode} parameter of '{name}'"
                    )
            if isinstance(argument, A.ArrayAccessNode):
                _, base_type, _ = self.lvalue(argument.array_expr)
                if base_type.is_vector:
                    refuse(
                        f"function: a vector lane passed to the {mode} parameter of '{name}'"
                    )
            text, source, space = self.lvalue(argument)
            if source != t:
                refuse(
                    f"function: the {mode} argument of '{name}' does not have the parameter's type"
                )
            if space == "__constant":
                refuse(
                    f"function: a constant passed to the {mode} parameter of '{name}'"
                )
            texts.append(text if t.kind == "array" else f"&{text}")
        for resource in self.captures[name]:
            for source in sorted(self.resources[resource].names):
                symbol = self.lookup(source)
                if symbol is None or symbol.kind not in ("buffer", "uniform", "shared"):
                    refuse(
                        f"function: '{name}' reads the resource '{source}', which is hidden here"
                    )
            texts.append(self.resources[resource].cl)
        return f"{cl_name(name)}({', '.join(texts)})", return_type

    def _pointer_argument(self, name, argument, t):
        """A buffer or workgroup pointer passed to the pointer parameter ``t`` of ``name``, as it is."""
        text, source = self.expression(argument)
        if (
            source.kind != "pointer"
            or source.element != t.element
            or source.space != t.space
            or (source.const and not t.const)
        ):
            refuse(
                f"function: a pointer argument of '{name}' does not point to {declaration(t, '').strip()} memory"
            )
        return text

    # Kernel -------------------------------------------------------------------------------------------------------
    def _kernel_text(self, stage):
        entry = stage.entry_point
        if entry is None or entry.body is None:
            refuse("stage: the compute stage has no entry function")
        if entry.parameters:
            refuse(
                "stage: the compute entry takes parameters, which OpenCL C output does not lower yet"
            )
        name = "compute_main" if entry.name == "main" else cl_name(entry.name)
        if name in {cl_name(f) for f in self.functions}:
            refuse(f"stage: the kernel name '{name}' is also a function's")
        self.current_function = None
        self.return_type = VOID
        self.in_compute = True
        self.push_scope()
        parameters, locals_ = [], []
        for resource_name in self.resource_order:
            resource = self.resources[resource_name]
            for source, symbol in resource.symbols().items():
                self.declare(source, symbol)
            if resource.kind == "shared":
                locals_.append(
                    f"{_INDENT}__local {declaration(resource.type, resource.cl)};"
                )
            else:
                parameters.append(resource.parameter)
        body = self.block_lines(entry.body.statements, 1, scoped=False)
        self.pop_scope()
        self.in_compute = False
        attribute = ""
        if self.workgroup_size is not None:
            x, y, z = self.workgroup_size
            attribute = f" __attribute__((reqd_work_group_size({x}, {y}, {z})))"
        signature = (
            f"__kernel{attribute} void {name}({', '.join(parameters) or 'void'})"
        )
        return name, "\n".join([signature + " {", *locals_, *body, "}"])

    def _function_kernel_text(self, entry):
        """The ``__kernel`` of a function-form compute entry: its parameters, then the resources it reads."""
        if entry.body is None:
            refuse(f"stage: the compute entry '{entry.name}' has no body")
        attributes = {attribute.name: attribute for attribute in entry.attributes or []}
        self.workgroup_size = None
        if "workgroup_size" in attributes:
            sizes = [
                literal_int(a, self.constant_values)
                for a in attributes["workgroup_size"].arguments or []
            ]
            if (
                not sizes
                or len(sizes) > 3
                or any(size is None or size <= 0 for size in sizes)
            ):
                refuse(
                    f"stage: the workgroup size of '{entry.name}' is not a list of positive integer literals"
                )
            self.workgroup_size = tuple(sizes + [1] * (3 - len(sizes)))
        if (
            convert_type(entry.return_type, self.structs, self.constant_values).kind
            != "void"
        ):
            refuse(f"stage: the compute entry '{entry.name}' returns a value")
        name = "compute_main" if entry.name == "main" else cl_name(entry.name)
        self.current_function = None
        self.return_type = VOID
        self.in_compute = True
        self.push_scope()
        parameters, prelude = [], []
        for parameter in entry.parameters or []:
            declarator, line = self._entry_parameter(entry, parameter)
            if declarator is not None:
                parameters.append(declarator)
            if line is not None:
                prelude.append(f"{_INDENT}{line};")
        own = {parameter.name for parameter in entry.parameters or []}
        used = self._resources_reached(entry.body, own)
        locals_ = []
        for resource_name in self.resource_order:
            if resource_name not in used:
                continue
            resource = self.resources[resource_name]
            for source, symbol in resource.symbols().items():
                self.declare(source, symbol)
            if resource.kind == "shared":
                locals_.append(
                    f"{_INDENT}__local {declaration(resource.type, resource.cl)};"
                )
            else:
                parameters.append(resource.parameter)
        body = self.block_lines(entry.body.statements, 1, scoped=False)
        self.pop_scope()
        self.in_compute = False
        attribute = ""
        if self.workgroup_size is not None:
            x, y, z = self.workgroup_size
            attribute = f" __attribute__((reqd_work_group_size({x}, {y}, {z})))"
        signature = (
            f"__kernel{attribute} void {name}({', '.join(parameters) or 'void'})"
        )
        return name, "\n".join([signature + " {", *locals_, *prelude, *body, "}"])

    def _entry_parameter(self, entry, parameter):
        """The kernel argument and prelude line of one parameter of a function-form compute entry."""
        t = convert_type(parameter.param_type, self.structs, self.constant_values)
        self.note_declared(t)
        cl = cl_name(parameter.name)
        builtin = None
        for attribute in parameter.attributes or []:
            if attribute.name == "builtin" and attribute.arguments:
                argument = attribute.arguments[0]
                builtin = _BUILTIN_PARAMETERS.get(
                    getattr(argument, "name", str(argument))
                )
                if builtin is None:
                    refuse(
                        f"stage: the built-in {getattr(argument, 'name', argument)} of '{entry.name}'"
                    )
            elif attribute.name in _BUILTIN_VALUES:
                builtin = attribute.name
            elif attribute.name not in ("group", "binding", "set"):
                refuse(
                    f"stage: the parameter '{parameter.name}' of '{entry.name}' has the attribute @{attribute.name}"
                )
        if builtin is not None:
            text, source = self.work_item(builtin, None)
            self.declare(parameter.name, Symbol(cl, t))
            return None, f"{declaration(t, cl)} = {convert(text, source, t)}"
        qualifiers = set(parameter.resource_qualifiers or []) | set(
            parameter.qualifiers or []
        )
        kinds = {_RESOURCE_KINDS[q] for q in qualifiers if q in _RESOURCE_KINDS}
        if len(kinds) > 1 or (
            qualifiers
            - set(_RESOURCE_KINDS)
            - {"read", "read_write", "readonly", "write"}
        ):
            refuse(
                f"stage: the parameter '{parameter.name}' of '{entry.name}' has qualifiers {sorted(qualifiers)}"
            )
        kind = next(iter(kinds), None)
        if kind == "shared":
            refuse(
                f"stage: the workgroup parameter '{parameter.name}' of '{entry.name}'"
            )
        if kind is not None:
            node = A.VariableNode(
                parameter.name, parameter.param_type, qualifiers=sorted(qualifiers)
            )
            resource = self._resource(node, kind, qualifiers)
            self.declare(parameter.name, resource.symbol())
            return resource.parameter, None
        if t.kind in ("void", "pointer", "array") or (
            t.is_value and (t.is_bool or t.value.bits == 16)
        ):
            refuse(
                f"stage: the parameter '{parameter.name}' of '{entry.name}' has a type an OpenCL C kernel "
                "argument may not have (section 6.11)"
            )
        if t.kind == "struct":
            self._check_buffer_layout(t, parameter.name)
        self.declare(parameter.name, Symbol(cl, t, "", "uniform"))
        return declaration(t, cl), None

    def _resources_reached(self, body, own):
        """The program resources ``body`` reads directly or through the functions it calls."""
        names = _identifier_names(body)
        used = {
            r for r in self.resource_order if self.resources[r].names & (names - own)
        }
        for callee in _called_names(body) & set(self.functions):
            used |= set(self.captures[callee])
        return used

    def _struct_lines(self):
        lines = []
        for name in self.struct_order:
            cl = cl_name(name)
            members = [
                f"{_INDENT}{declaration(t, member)};"
                for _, member, t in self.struct_fields[name]
            ]
            if not members:
                refuse(f"structure: '{name}' has no members")
            lines.append(
                (cl, "\n".join([f"typedef struct {cl} {{", *members, f"}} {cl};"]))
            )
        return lines

    def _header(self):
        lines = ["// Generated by CrossTL: OpenCL C 3.0"]
        if self.uses_half:
            lines.append("#pragma OPENCL EXTENSION cl_khr_fp16 : enable")
        if self.uses_double:
            lines.append("#pragma OPENCL EXTENSION cl_khr_fp64 : enable")
        return "\n".join(lines)


_STRUCTURED_BUFFERS = frozenset({"StructuredBuffer", "RWStructuredBuffer"})


def _structured_buffer(type_node):
    """``(wrapper, element type)`` of a ``StructuredBuffer<T>`` or ``RWStructuredBuffer<T>``, or ``None``."""
    if isinstance(type_node, A.NamedType) and type_node.name in _STRUCTURED_BUFFERS:
        arguments = type_node.generic_args or []
        if len(arguments) != 1:
            refuse(f"resource: {type_node.name} takes one element type")
        return type_node.name, arguments[0]
    return None


def _resource_kinds(node):
    """The kernel resource kinds a declaration's qualifiers or type make it: a list of zero or more."""
    qualifiers = set(getattr(node, "qualifiers", None) or [])
    kinds = {_RESOURCE_KINDS[q] for q in _RESOURCE_QUALIFIERS if q in qualifiers}
    if _structured_buffer(getattr(node, "var_type", None)) is not None:
        kinds.add("buffer")
    return sorted(kinds)


# AST walks ------------------------------------------------------------------------------------------------------------
def _walk(node):
    stack = [node]
    while stack:
        current = stack.pop()
        if isinstance(current, (list, tuple)):
            stack.extend(reversed(current))
            continue
        if not isinstance(current, A.ASTNode):
            continue
        yield current
        for key, child in vars(current).items():
            if key in ("annotations", "parent"):
                continue
            if isinstance(child, (A.ASTNode, list, tuple)):
                stack.append(child)


def _identifier_names(node):
    return {n.name for n in _walk(node) if isinstance(n, A.IdentifierNode)}


def _declared_names(node):
    return {n.name for n in _walk(node) if isinstance(n, A.VariableNode)}


def _called_names(node):
    names = set()
    for n in _walk(node):
        if isinstance(n, A.FunctionCallNode):
            try:
                names.add(call_name(n))
            except OpenCLLoweringRefused:
                continue
    return names


def _writes_name(body, name):
    for n in _walk(body):
        target = None
        if isinstance(n, A.AssignmentNode):
            target = n.target
        elif isinstance(n, A.UnaryOpNode) and n.operator in ("++", "--"):
            target = n.operand
        while isinstance(target, (A.ArrayAccessNode, A.MemberAccessNode)):
            target = (
                target.array_expr
                if isinstance(target, A.ArrayAccessNode)
                else target.object_expr
            )
        if isinstance(target, A.IdentifierNode) and target.name == name:
            return True
    return False
