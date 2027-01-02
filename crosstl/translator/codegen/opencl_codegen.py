"""CrossGL to OpenCL C 3.0 code generator.

A CrossGL compute stage becomes one ``__kernel`` function (OpenCL C 3.0 section 6.7.1). OpenCL C has no
program-scope resources, so the stage's declarations become the kernel's arguments and locals:

- a ``buffer`` is a ``__global`` pointer argument, ``const`` when it is ``readonly``;
- a ``uniform`` scalar, vector or structure is an argument passed by value, and a ``uniform`` array a
  ``__constant`` pointer argument;
- a ``shared`` variable is a ``__local`` variable of the kernel's outermost block (section 6.7.1).

A function that reads one of them takes it as an extra argument, appended after its own parameters, and every call
passes it on. ``out`` and ``inout`` parameters are pointers to the caller's variable. Program constants use
``__constant`` storage. Device variables use program-scope ``__global`` storage to persist between launches.
The stage's ``local_size`` is the kernel's ``reqd_work_group_size``. A kernel may not be called ``main``, so the entry ``main`` is written ``compute_main``.

Every construct the emitter has no faithful spelling for raises :class:`~.opencl_refusals.OpenCLLoweringRefused`:
other stages, textures and samplers, matrices, bool vectors, recursion, and the layouts OpenCL C
gives otherwise than CrossGL's buffers (a 3-lane vector or a ``bool`` inside a buffer structure).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .. import ast as A
from ..argument_block_layouts import has_argument_marks
from ..semantics.atomic_volatile_memory import is_only_indexed
from ..semantics.builtin_values import glsl_builtin_name
from ..semantics.constant_table_arguments import constant_array_parameters
from ..semantics.device_variables import is_device_variable
from ..semantics.double_literals import type_double_literals
from ..semantics.helpers import HELPER_MARK, helper_resource_names, is_helper
from ..semantics.hub_types import type_from_name
from .buffer_length_arguments import lower_buffer_lengths
from .generic_pointer_spaces import assign_generic_pointer_spaces
from .host_workgroup_size_ids import is_host_sized_workgroup
from .opencl_aggregates import RESULT, OpenCLAggregateMixin, copy_lines
from .opencl_builtins import WORK_ITEM_VALUES as _BUILTIN_VALUES
from .opencl_builtins import (
    convert,
    helper_definition,
    needs_subgroups,
    wide_atomic_extensions,
)
from .opencl_calls import OpenCLCallMixin
from .opencl_expressions import OpenCLExpressionMixin, Symbol
from .opencl_images import (
    OpenCLImageMixin,
    image_accesses,
    is_image_attribute,
    is_image_resource,
)
from .opencl_layouts import OpenCLLayoutMixin, member_declaration, support_types
from .opencl_matrices import OpenCLMatrixMixin, matrix_from_name
from .opencl_memory import ADDRESS_SPACES, OpenCLMemoryMixin
from .opencl_names import cl_name
from .opencl_pointer_writes import pointer_sources
from .opencl_refusals import OpenCLLoweringRefused, refuse
from .opencl_resources import (
    RESOURCE_KINDS,
    Resource,
    buffer_resource,
    called_names,
    constant_buffer,
    declared_names,
    entry_resource,
    entry_resources,
    identifier_names,
    image_kind,
    resource_kinds,
    structured_buffer,
    writes_name,
)
from .opencl_rules import (  # noqa: F401  (registers the rule-table entries)
    OPENCL_RULE_ENTRIES,
)
from .opencl_statements import OpenCLStatementMixin
from .opencl_subgroups import (  # noqa: F401  (registers the native rotations)
    lower_wave_operation,
)
from .opencl_types import (
    SAMPLER,
    VOID,
    CLType,
    convert_type,
    declaration,
    literal_int,
    spell,
    value,
)
from .precise_evaluation import declaration_is_precise
from .stage_refusals import StageUnsupportedError
from .union_layout import UnionLayoutCollector

__all__ = ["OpenCLCodeGen", "OpenCLLoweringRefused"]

_INDENT = "    "
_KERNEL_ONLY_REASON = (
    "a __kernel enqueued over an NDRange is the only entry point, and there is no graphics or ray-tracing "
    "pipeline to run another stage"
)
# What a program variable with a value for each work-item may be qualified as.
_PRIVATE_QUALIFIERS = frozenset({"static", "private", "thread", "var", "mut"})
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
_PARAMETER_MODES = {
    "thread": "in",
    "in": "in",
    "out": "out",
    "inout": "inout",
    "const": "in",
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
    mipmaps: bool
    multisampling: bool
    double: bool
    has_unions: bool


def _with_pointer_spaces(ast):
    """``ast`` with the address space of each pointer named, or as it is where one has none that the program fixes.

    A pointer without a name is in OpenCL C 3.0's generic address space, which is optional and has no atomics of
    OpenCL C 1.2 (``atomic_add`` takes a ``__global`` or a ``__local`` pointer).
    """
    unknown = []
    placed = assign_generic_pointer_spaces(ast, unknown.append)
    return ast if unknown else placed


class OpenCLCodeGen(
    OpenCLExpressionMixin,
    OpenCLStatementMixin,
    OpenCLMemoryMixin,
    OpenCLAggregateMixin,
    OpenCLCallMixin,
    OpenCLImageMixin,
    OpenCLLayoutMixin,
    OpenCLMatrixMixin,
):
    """Writes OpenCL C 3.0 kernels for CrossGL compute programs."""

    def generate(self, ast):
        """The OpenCL C source of ``ast``, or :class:`OpenCLLoweringRefused`.

        Each compute stage is one ``__kernel`` of the program. A program without a compute stage is a library of
        functions, which OpenCL C compiles as it is (``clCompileProgram`` needs no kernel).
        """
        type_double_literals(ast)
        lower_buffer_lengths(ast)
        ast = _with_pointer_spaces(ast)
        self.constant_array_parameters = constant_array_parameters(ast)
        stages, entries = self._entries(ast)
        if len(stages) <= 1:
            stage = stages[0] if stages else None
            unit = self._unit(ast, stage, entries, infer_spaces=True)
            return self._assemble([unit])
        return self._assemble([self._unit(ast, stage, ()) for stage in stages])

    def _unit(self, ast, stage, entries, *, infer_spaces=False):
        """The declarations one compute stage (or the function-form entries) needs, and its kernels."""
        self._reset(ast)
        self._collect_structs(ast, stage)
        self._collect_constants(ast)
        if stage is not None:
            self.workgroup_size = self._workgroup_size(stage)
        self._collect_image_accesses(ast, stage, entries)
        self._collect_resources(ast, stage)
        self._collect_private_globals()
        self._collect_functions(ast, stage, entries)
        callee_order = self._compute_captures()
        for entry in entries:
            self._place_entry_parameters(entry)
        structs = self._struct_lines()
        constants = self._constant_lines() + self._device_lines()
        bodies = [(name, self._function_text(name)) for name in self.function_order]
        if stage is not None:
            kernels = [self._kernel_text(stage)]
        else:
            kernels = [self._function_kernel_text(entry) for entry in entries]
        # Only a unit covering the whole executable sees every call to a shared
        # helper. Keep generic parameters for libraries and separate stage units.
        if infer_spaces and kernels:
            self._finish_reference_spaces(callee_order)
        functions = []
        for name, body in bodies:
            prototype = self._prototype(name)
            functions.append((cl_name(name), prototype + ";", prototype + " " + body))
        return _Unit(
            structs=structs,
            constants=constants,
            helpers=[(key, self.helpers[key][1]) for key in self.helper_order],
            functions=functions,
            kernels=kernels,
            half=self.uses_half,
            mipmaps=self.uses_mipmaps,
            multisampling=self.uses_multisampling,
            double=self.uses_double,
            has_unions=bool(self.union_layouts),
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
        self.uses_mipmaps = any(unit.mipmaps for unit in units)
        self.uses_multisampling = any(unit.multisampling for unit in units)
        self.uses_double = any(unit.double for unit in units)
        body = "\n".join(
            [*structs.values(), *constants.values(), *helpers.values()]
            + [text for _, text in functions.values()]
            + list(kernels.values())
        )
        parts = [self._header(body)]
        if any(unit.has_unions for unit in units):
            parts.append(
                '#if !__ENDIAN_LITTLE__\n#error "CrossGL unions require little-endian storage"\n#endif'
            )
        support = [text for _, text in support_types(body)]
        if support:
            parts.append("\n".join(support))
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
        self.pixel_samplers = set()
        self.struct_fields = {}
        self.union_layouts = {}
        self.union_shapes = {}
        self.constant_values = {}
        self.constants = []
        self.fixed_samplers = []
        self.resources = {}
        self.resource_order = []
        self.enums = {}
        self.enumerators = {}
        # Structures whose members a buffer packs or a constant block places, and their fields before that.
        self.packed_structs = set()
        self.placed_structs = {}
        self.unplaced_fields = {}
        # The memory an ``inout`` parameter refers to, by function and parameter name, where it is not private.
        self.reference_spaces = {}
        self.inferred_reference_spaces = {}
        self.forwarded_references = {}
        self.array_copy_inputs = {}
        self.temporaries = {}
        self.uses_mipmaps = False
        self.uses_multisampling = False
        self.image_access = None
        self.functions = {}
        self.function_order = []
        # The pointer parameters that functions write through, found when a call first passes a pointer.
        self.pointer_writes = None
        self.pointer_sources = {}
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
        # The kernel's ``__local`` variables by name while a kernel body is written, else None.
        self.kernel_locals = None
        self.private_globals = []
        self.device_globals = []

    def note_type(self, t):
        if t is not None and t.kind == "value" and t.value.kind == "f":
            if t.value.bits == 16:
                self.uses_half = True
            elif t.value.bits == 64:
                self.uses_double = True

    def note_declared(self, t):
        while t.kind in ("array", "pointer", "pipe"):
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
        """The size the kernel requires, or None when the host chooses it at dispatch."""
        config = getattr(stage, "execution_config", None) or {}
        if is_host_sized_workgroup(config):
            return None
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
        for node in [n for n in nodes if isinstance(n, A.EnumNode)]:
            self.collect_enumeration(node)
            self.structs[node.name] = self.enums[node.name]
        nodes = [node for node in nodes if not isinstance(node, A.EnumNode)]
        if not all(node.members for node in nodes):
            # C has no structure without members. One that only names functions has no values to declare.
            used = {
                getattr(node, "name", None)
                for node in ast.walk()
                if isinstance(node, (A.NamedType, A.IdentifierNode))
            }
            nodes = [node for node in nodes if node.members or node.name in used]
        for node in nodes:
            if node.name in self.structs:
                refuse(f"structure: '{node.name}' is declared twice")
            if getattr(node, "generic_params", None):
                refuse(
                    f"structure: the generic structure '{node.name}' has no OpenCL C lowering"
                )
            self.structs[node.name] = node
            layout = UnionLayoutCollector.attribute(node, "union_layout")
            if layout is not None:
                self.union_layouts[node.name] = layout
        names = set()
        for node in nodes:
            fields = []
            for member in node.members:
                if getattr(member, "default_value", None) is not None:
                    refuse(
                        f"structure: the member '{node.name}.{member.name}' has a default value"
                    )
                t = convert_type(member.member_type, self.structs, self.constant_values)
                field_type = t
                while field_type.kind == "array":
                    field_type = field_type.element
                if (
                    t.kind in ("void", "pointer")
                    or field_type.kind in ("event", "pipe")
                    or (t.kind == "array" and t.size is None)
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
        return [
            (cl, t) for source, cl, t in self.struct_fields[name] if source is not None
        ]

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
            if self.is_fixed_sampler(node):
                self.fixed_samplers.append((node.name, node.value))
                continue
            t = convert_type(node.const_type, self.structs, self.constant_values)
            self.note_declared(t)
            self.constants.append((node, t))
            self.constant_values[node.name] = node.value
        for node in getattr(ast, "global_variables", None) or []:
            qualifiers = set(getattr(node, "qualifiers", None) or [])
            if self.is_fixed_sampler(node):
                self.fixed_samplers.append((node.name, node.initial_value))
                continue
            if resource_kinds(node):
                continue
            if is_device_variable(node):
                self.device_globals.append((node, cl_name(node.name)))
                continue
            if not qualifiers & {"const", "constant"} or node.initial_value is None:
                unknown = sorted(qualifiers - _PRIVATE_QUALIFIERS)
                if unknown:
                    refuse(
                        f"global: the program-scope variable '{node.name}' is {' '.join(unknown)}"
                    )
                self.private_globals.append(node)
                continue
            t = convert_type(node.var_type, self.structs, self.constant_values)
            self.note_declared(t)
            self.constants.append(
                (A.ConstantNode(node.name, node.var_type, node.initial_value), t)
            )
            self.constant_values[node.name] = node.initial_value

    def _constant_lines(self):
        lines = []
        for name, state in self.fixed_samplers:
            lines.append(self.fixed_sampler(name, state))
            self.scopes[0][name] = Symbol(cl_name(name), SAMPLER, "", "constant")
        for node, t in self.constants:
            name = cl_name(node.name)
            lines.append(
                f"__constant {declaration(t, name)} = {self.initializer(node.value, t)};"
            )
            self.scopes[0][node.name] = Symbol(name, t, "__constant", "constant")
        return lines

    def _device_initializer(self, node, t):
        # At program scope only compile-time data is available. In particular a kernel built-in
        # or an earlier mutable object cannot be used to initialize another device variable.
        initial = node.initial_value
        calls = called_names(initial)
        if identifier_names(initial) - calls - self.constant_values.keys() or any(
            callee in self.functions
            or (
                callee not in self.structs
                and type_from_name(callee) is None
                and matrix_from_name(callee) is None
            )
            for callee in calls
        ):
            refuse(
                f"global: the device variable '{node.name}' needs a constant initializer"
            )
        return self.initializer(initial, t)

    def _device_lines(self):
        """Program-scope storage belongs to the program, never to an invocation or a kernel argument."""
        lines = []
        if not self.device_globals:
            return lines
        used = {symbol.text for symbol in self.scopes[0].values()}
        used.update(cl_name(name) for name in (*self.resources, *self.functions))
        for node, name in self.device_globals:
            if name in used:
                refuse(f"global: two declarations use the OpenCL name '{name}'")
            used.add(name)
            qualifiers = set(node.qualifiers or [])
            if node.name in self.resources or qualifiers - {
                "device",
                "static",
                "const",
                "volatile",
            }:
                refuse(
                    f"global: conflicting declarations or qualifiers for '{node.name}'"
                )
            t = convert_type(node.var_type, self.structs, self.constant_values)
            if t.kind not in ("value", "struct", "array", "matrix"):
                refuse(f"global: the device variable '{node.name}' is a {t.kind}")
            self.note_declared(t)
            modifiers = "".join(
                f"{q} " for q in ("static", "const", "volatile") if q in qualifiers
            )
            text = f"{modifiers}__global {declaration(t, name)}"
            if node.initial_value is not None:
                text += f" = {self._device_initializer(node, t)}"
            lines.append(text + ";")
            kind = "constant" if "const" in qualifiers else "device"
            self.declare(node.name, Symbol(name, t, "__global", kind))
        return lines

    def _collect_resources(self, ast, stage):
        nodes = [
            node
            for node in getattr(ast, "global_variables", None) or []
            if resource_kinds(node) and not self.is_fixed_sampler(node)
        ] + list(getattr(stage, "local_variables", None) or [])
        nodes += entry_resources(getattr(stage, "entry_point", None))
        for node in nodes:
            if self._work_item_input(node):
                continue
            qualifiers = set(getattr(node, "qualifiers", None) or [])
            kinds = resource_kinds(node)
            if not kinds and is_device_variable(node):
                # Named stages can be translated in separate passes and joined afterwards.
                # Give each its own object even when the declarations match byte for byte.
                if stage is None or stage.entry_point is None:
                    refuse("global: a stage device variable needs a compute entry")
                entry = stage.entry_point.name
                name = f"cgl_device_{len(entry)}_{entry}_{cl_name(node.name)}"
                self.device_globals.append((node, name))
                continue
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

    def _collect_private_globals(self):
        for node in self.private_globals:
            if node.name in self.resources:
                refuse(f"resource: '{node.name}' is declared twice")
            t = convert_type(node.var_type, self.structs, self.constant_values)
            if t.kind not in ("value", "struct", "array", "matrix"):
                refuse(
                    f"global: the program-scope variable '{node.name}' is a {t.kind}"
                )
            self.note_declared(t)
            resource = Resource(node.name, "private", t, None)
            resource.initial = node.initial_value
            self.resources[node.name] = resource
            self.resource_order.append(node.name)

    def _private_line(self, resource):
        """The declaration of a private program variable in a kernel, zero where the program gives no value."""
        text = declaration(resource.type, resource.cl)
        if resource.initial is not None:
            return f"{_INDENT}{text} = {self.initializer(resource.initial, resource.type)};"
        if resource.type.is_value:
            zero = "0" if resource.type.is_scalar else f"({spell(resource.type)})(0)"
            return f"{_INDENT}{text} = {zero};"
        return f"{_INDENT}{text} = {{0}};"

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
            if t.kind in ("void", "pointer", "pipe") or (
                t.kind == "array" and t.size is None
            ):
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
        self.place_block(block, block.name, type_name)
        members = {
            source: (member, t)
            for source, member, t in self.struct_fields[type_name]
            if source is not None
        }
        resource = Resource(
            f"{block.name}_values", "cbuffer", block_type, None, members
        )
        resource.parameter = f"{cl_name(type_name)} {resource.cl}"
        self.resources[resource.name] = resource
        self.resource_order.append(resource.name)

    def _resource(self, node, kind, qualifiers):
        if kind == "image":
            t = convert_type(node.var_type, self.structs, self.constant_values)
            names = {a.name for a in getattr(node, "attributes", None) or []}
            t = self.with_access(t, self.image_access(None, node.name), names)
            cl = cl_name(node.name)
            return Resource(node.name, kind, t, declaration(t, cl))
        if kind == "buffer" and structured_buffer(node.var_type) is not None:
            t = None
        else:
            t = convert_type(
                constant_buffer(node.var_type) or node.var_type,
                self.structs,
                self.constant_values,
            )
            self.note_declared(t)
        cl = cl_name(node.name)
        if kind == "buffer":
            structured = structured_buffer(node.var_type)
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
            return buffer_resource(node, element, readonly)
        if kind == "local":
            if t.kind != "pointer" and not (t.kind == "array" and t.size is None):
                refuse(
                    f"resource: the workgroup argument '{node.name}' is neither a pointer nor an array without length"
                )
            pointer = CLType("pointer", element=t.element, space="__local")
            return Resource(node.name, kind, pointer, declaration(pointer, cl))
        if kind == "uniform":
            if t.kind == "pointer":
                self._place_uniform(node, t.element)
                t = CLType("pointer", element=t.element, space="__constant", const=True)
                return Resource(node.name, kind, t, declaration(t, cl))
            if t.kind == "array":
                if t.size is None:
                    refuse(f"resource: the uniform array '{node.name}' has no length")
                self._place_uniform(node, t.element)
                pointer = CLType(
                    "pointer", element=t.element, space="__constant", const=True
                )
                return Resource(node.name, kind, pointer, declaration(pointer, cl))
            if t.kind == "value" and t.is_bool:
                # A kernel argument may not be a bool (section 6.11), so the host passes a uint.
                t = replace(t, stored=value("u", 32, t.lanes))
                return Resource(node.name, kind, t, member_declaration(t, cl))
            if t.kind == "struct":
                self._place_uniform(node, t)
            elif t.kind not in ("value", "matrix"):
                refuse(
                    f"resource: the uniform '{node.name}' has no OpenCL C kernel argument type"
                )
            return Resource(node.name, kind, t, declaration(t, cl))
        if t.kind == "array" and t.size is None:
            refuse(f"resource: the workgroup array '{node.name}' has no length")
        if t.kind not in ("value", "struct", "array", "matrix"):
            refuse(
                f"resource: the workgroup variable '{node.name}' has no OpenCL C type"
            )
        return Resource(node.name, kind, t, None)

    def _place_uniform(self, node, t):
        """Lay the structure of a uniform out by the rules its declaration names."""
        if t.kind == "struct":
            self.place_block(node, node.name, t.name)
        else:
            self._check_buffer_layout(t, node.name)

    def _check_buffer_layout(self, t, name):
        """Pack the 3-lane vectors that buffer elements hold inside structures, and refuse their bools."""
        if t.kind == "pipe":
            refuse(f"resource: the buffer '{name}' cannot contain pipes")
        if t.kind == "array":
            self._check_buffer_layout(t.element, name)
        elif t.kind == "struct":
            if any(
                f.is_value and f.lanes == 3 for _, _, f in self.struct_fields[t.name]
            ):
                self.note_packed_members(t.name)
            elif t.name in self.placed_structs and any(
                source is None or f.packed or f.stored
                for source, _, f in self.struct_fields[t.name]
            ):
                self.note_packed_members(t.name)
            for _source, _, member_type in self.struct_fields[t.name]:
                self._check_buffer_layout(member_type, name)
        elif t.kind == "value" and t.is_bool and t.stored is None:
            refuse(
                f"resource: '{name}' holds bool values, whose size OpenCL C leaves to the implementation"
            )

    # Functions ----------------------------------------------------------------------------------------------------
    def _program_functions(self, ast, stage, entries):
        entry_ids = {id(entry) for entry in entries}
        return [
            node
            for node in list(getattr(ast, "functions", None) or []) + list(
                getattr(stage, "local_functions", None) or []
            )
            if id(node) not in entry_ids
        ]

    def _collect_image_accesses(self, ast, stage, entries):
        functions = {
            id(node): node for node in self._program_functions(ast, stage, entries)
        }
        bodies = list(entries) or [getattr(stage, "entry_point", None)]
        accesses, self.read_write_images = image_accesses(
            functions, [body for body in bodies if body]
        )
        self.image_access = lambda function, name: accesses(
            None if function is None else id(function), name
        )

    def _collect_functions(self, ast, stage, entries=()):
        nodes = self._program_functions(ast, stage, entries)
        self.entry_names = set()
        for entry in entries:
            cl = "compute_main" if entry.name == "main" else cl_name(entry.name)
            if cl in self.entry_names:
                refuse(f"stage: two compute entries are written '{cl}'")
            self.entry_names.add(cl)
        written = {
            resource.cl for resource in self.resources.values()
        } | self.entry_names
        functions = {}
        for node in nodes:
            # A prototype declares the function that a later node defines.
            if node.body is not None or node.name not in functions:
                functions[node.name] = node
        for name, node in functions.items():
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
            cl = cl_name(name)
            if cl in written:
                refuse(f"function: two declarations are written '{cl}'")
            written.add(cl)
            self.functions[name] = node
            self.function_order.append(name)
            self.signatures[name] = self._signature(name, node)

    def _signature(self, name, node):
        return_type = convert_type(node.return_type, self.structs, self.constant_values)
        if return_type.kind in ("pointer", "pipe"):
            refuse(
                f"function: '{node.name}' returns a {return_type.kind}, which C cannot"
            )
        self.note_declared(return_type)
        parameters = []
        for parameter in node.parameters or []:
            qualifiers = list(getattr(parameter, "qualifiers", None) or [])
            modes = [_PARAMETER_MODES[q] for q in qualifiers if q in _PARAMETER_MODES]
            spaces = sorted(
                {ADDRESS_SPACES[q] for q in qualifiers if q in ADDRESS_SPACES}
            )
            unknown = [
                q
                for q in qualifiers
                if q not in _PARAMETER_MODES
                and q not in ADDRESS_SPACES
                and q not in {"readonly", "precise"}
            ]
            # A built-in value names an argument of an entry point. A helper takes what its calls pass.
            attributes = {
                a.name
                for a in getattr(parameter, "attributes", None) or []
                if glsl_builtin_name(a) is None
                and not (a.name in ("precise", "maybe_unused") and not a.arguments)
            }
            if spaces and isinstance(parameter.param_type, A.PointerType):
                unknown = [q for q in unknown if q != "volatile"]
                attributes.discard("volatile")
            if image_kind(parameter.param_type):
                attributes = {a for a in attributes if not is_image_attribute(a)}
            unknown.extend(sorted(attributes))
            if unknown:
                refuse(
                    f"function: the parameter '{parameter.name}' of '{node.name}' has qualifiers {unknown}"
                )
            mode = "in"
            for candidate in modes:
                if candidate != "in":
                    mode = candidate
            t = convert_type(parameter.param_type, self.structs, self.constant_values)
            if t.kind == "pipe" and (mode != "in" or spaces):
                refuse(
                    f"function: pipe parameter '{parameter.name}' must be passed by value"
                )
            if is_image_resource(t):
                if t.kind == "array":
                    refuse(
                        f"function: the parameter '{parameter.name}' of '{node.name}' is an array of textures"
                    )
                if mode != "in":
                    refuse(
                        f"function: the {mode} parameter '{parameter.name}' of '{node.name}' is a texture"
                    )
                t = self.with_access(t, self.image_access(node, parameter.name))
                parameters.append((parameter.name, cl_name(parameter.name), t, mode))
                continue
            if spaces and t.kind in ("value", "struct", "matrix"):
                # A reference to device or constant memory: by value where the function only reads it.
                if len(spaces) != 1:
                    refuse(
                        f"function: the parameter '{parameter.name}' of '{node.name}' names two address spaces"
                    )
                if mode != "in":
                    self.reference_spaces[name, parameter.name] = spaces[0]
            elif spaces:
                if t.kind == "array" and mode == "inout":
                    # Metal's ``threadgroup float mem[8]``, which C reads as a pointer to the first element.
                    t, mode = CLType("pointer", element=t.element), "in"
                t = self._pointer_parameter(
                    node, parameter, t, spaces, mode, qualifiers
                )
            elif t.kind == "pointer":
                if mode != "in" or t.element.kind in ("void", "pointer", "array"):
                    refuse(
                        f"function: the parameter '{parameter.name}' of '{node.name}' is a pointer that OpenCL C "
                        "output does not lower"
                    )
            elif t.kind == "void":
                refuse(
                    f"function: the parameter '{parameter.name}' of '{node.name}' has type {t.kind}"
                )
            if (
                t.kind == "array"
                and mode == "in"
                and writes_name(node.body, parameter.name)
            ):
                mode = "copy"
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
        if mode not in ("in", "inout"):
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
            volatile="volatile" in qualifiers
            or any(a.name == "volatile" for a in parameter.attributes or []),
        )

    def _compute_captures(self):
        direct, calls = {}, {}
        for name in self.function_order:
            # A parameter hides a resource in the whole function. A generated helper can also have locals
            # named after resources, so only capture the workgroup memory its pass identifies.
            names = identifier_names(self.functions[name].body) - {
                parameter[0] for parameter in self.signatures[name][1]
            }
            if is_helper(self.functions[name]):
                names = helper_resource_names(self.functions[name], names)
            own = declared_names(self.functions[name].body)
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
            calls[name] = self._callees(self.functions[name].body)
        # The cycle check has already finished each callee before its callers.
        # Merge the completed capture lists once per edge, preserving binding order.
        order = self._callee_order(calls)
        for name in order:
            needed = direct[name]
            for callee in calls[name]:
                needed.update(self.captures[callee])
            self.captures[name] = [r for r in self.resource_order if r in needed]
        return order

    def _callees(self, body):
        """The program functions that ``body`` calls."""
        return {name for name in called_names(body) if name in self.functions}

    def _callee_order(self, calls):
        """Refuse recursion and return the helpers in callee-first order."""
        order = []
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
            order.append(name)

        for name in self.function_order:
            visit(name)
        return order

    def _prototype(self, name):
        return_type, parameters = self.signatures[name]
        texts = []
        for source, cl, t, mode in parameters:
            if t.kind == "array":
                # A value parameter still decays to a pointer in C. A helper
                # that writes the array changes its private copy, not this input.
                argument = self.array_copy_inputs.get((name, source), cl)
                space = self._array_parameter_space(name, source, mode)
                prefix = (
                    "const "
                    if space or (name, source) in self.constant_array_parameters
                    else ""
                )
                texts.append(f"{space} {prefix}{declaration(t, argument)}".lstrip())
            elif mode != "in":
                space = self.reference_spaces.get((name, source)) or ""
                texts.append(f"{space} {spell(t)}* {cl}".lstrip())
            else:
                texts.append(declaration(t, cl))
        for resource in self.captures[name]:
            texts.append(self.resources[resource].capture_declarator())
        if return_type.kind == "array":
            texts.append(declaration(return_type, RESULT))
            return_type = VOID
        return f"{spell(return_type)} {cl_name(name)}({', '.join(texts) or 'void'})"

    def _body_lines(self, node, declarations):
        # Learn about precise locals while writing the statements, including
        # those in nested blocks. A later function starts a fresh scope.
        self.precise_local = False
        body = self.block_lines(node.body.statements, 1, scoped=False)
        if (
            self.precise_local
            or node.annotations.get(HELPER_MARK) == "libm_binary64"
            or declaration_is_precise(node)
            or any(declaration_is_precise(p) for p in node.parameters or ())
        ):
            # OpenCL C requires the pragma before any declaration or statement.
            # The closing brace restores the previous FP_CONTRACT state.
            declarations.insert(0, f"{_INDENT}#pragma OPENCL FP_CONTRACT OFF")
        return body

    def _function_text(self, name):
        """Emit the body first, so the prototype can reflect the spaces seen at all calls."""
        node = self.functions[name]
        return_type, parameters = self.signatures[name]
        self.current_function = name
        self.pointer_sources = pointer_sources(node)
        self.return_type = return_type
        self.in_compute = True
        self.push_scope()
        for resource in self.captures[name]:
            for source, symbol in self.resources[resource].captured_symbols().items():
                self.declare(source, symbol)
        self.forwarded_array_writes = set()
        for source, cl, t, mode in parameters:
            if mode != "in" and t.kind != "array":
                self.declare(
                    source,
                    Symbol(
                        f"(*{cl})",
                        t,
                        self.reference_spaces.get((name, source), ""),
                        "out",
                    ),
                )
            else:
                # Writes and further calls in a copy-taking helper use the private copy.
                kind = "array_input" if mode == "in" and t.kind == "array" else "param"
                self.declare(source, Symbol(cl, t, "", kind))
        self.temporaries = {}
        copies = []
        lines = self._body_lines(node, copies)
        # Calls reveal indirect writes after scopes and argument types are
        # known. Keep the original mode for address-space checks.
        for source, cl, t, mode in parameters:
            if mode == "copy" or source in self.forwarded_array_writes:
                incoming = f"{cl}_value"
                while (
                    self.lookup(incoming) is not None
                    or incoming in self.functions
                    or incoming in self.structs
                ):
                    incoming += "_"
                self.array_copy_inputs[name, source] = incoming
                copies.append(f"{_INDENT}{declaration(t, cl)};")
                copies += copy_lines(cl, incoming, t, _INDENT)
        copies += self.temporary_lines(_INDENT)
        self.pop_scope()
        self.current_function = None
        return "\n".join(["{", *copies, *lines, "}"])

    # Kernel -------------------------------------------------------------------------------------------------------
    def _kernel_text(self, stage):
        entry = stage.entry_point
        if entry is None or entry.body is None:
            refuse("stage: the compute stage has no entry function")
        for parameter in entry.parameters or []:
            if entry_resource(parameter) is None:
                texture = str(getattr(parameter.param_type, "name", ""))
                if (
                    texture.lower()
                    .lstrip("u")
                    .startswith(("texture", "sampler", "image"))
                ):
                    refuse(f"image: OpenCL C has no '{texture}' ('{parameter.name}')")
                refuse(
                    f"stage: the parameter '{parameter.name}' of the compute entry is neither a resource nor a "
                    "built-in input"
                )
        name = "compute_main" if entry.name == "main" else cl_name(entry.name)
        if name in {cl_name(f) for f in self.functions}:
            refuse(f"stage: the kernel name '{name}' is also a function's")
        self.current_function = None
        self.pointer_sources = pointer_sources(entry)
        self.return_type = VOID
        self.in_compute = True
        self.push_scope()
        parameters, locals_, private = [], [], []
        for resource_name in self.resource_order:
            resource = self.resources[resource_name]
            for source, symbol in resource.symbols().items():
                self.declare(source, symbol)
            if resource.kind == "shared":
                locals_.append(
                    f"{_INDENT}__local {declaration(resource.type, resource.cl)};"
                )
            elif resource.kind == "private":
                private.append(self._private_line(resource))
            else:
                parameters.append(resource.parameter)
        self.kernel_locals = {}
        self.temporaries = {}
        body = self._body_lines(entry, locals_)
        locals_ += self.temporary_lines(_INDENT)
        locals_ += [f"{_INDENT}{line}" for line in self.kernel_locals.values()]
        locals_ += private
        self.kernel_locals = None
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
        self.pointer_sources = pointer_sources(entry)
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
        locals_, private = [], []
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
            elif resource.kind == "private":
                private.append(self._private_line(resource))
            else:
                parameters.append(resource.parameter)
        self.kernel_locals = {}
        self.temporaries = {}
        body = self._body_lines(entry, locals_)
        locals_ += self.temporary_lines(_INDENT)
        locals_ += [f"{_INDENT}{line}" for line in self.kernel_locals.values()]
        locals_ += private
        self.kernel_locals = None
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

    def _place_entry_parameters(self, entry):
        """Fix the layouts of the structures a function-form entry's resources hold, before any body reads one."""
        for parameter in entry.parameters or []:
            qualifiers = set(parameter.resource_qualifiers or []) | set(
                parameter.qualifiers or []
            )
            kinds = {RESOURCE_KINDS[q] for q in qualifiers if q in RESOURCE_KINDS}
            if structured_buffer(parameter.param_type) is not None:
                kinds = {"buffer"}
            if kinds and "shared" not in kinds and len(kinds) == 1:
                node = A.VariableNode(
                    parameter.name,
                    parameter.param_type,
                    attributes=parameter.attributes,
                    qualifiers=sorted(qualifiers),
                )
                self._resource(node, next(iter(kinds)), qualifiers)
            elif not kinds and has_argument_marks(parameter):
                # The host passes the structure as C lays it out: a three-component vector is packed, a bool a byte.
                t = convert_type(
                    parameter.param_type, self.structs, self.constant_values
                )
                if t.kind == "struct":
                    self.note_byte_flags(t)
                    self._check_buffer_layout(t, parameter.name)

    def _entry_parameter(self, entry, parameter):
        """The kernel argument and prelude line of one parameter of a function-form compute entry."""
        structured = structured_buffer(parameter.param_type) is not None
        t = None
        if not structured:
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
            elif (
                attribute.name not in (
                    "group",
                    "binding",
                    "set",
                    "restrict",
                    "buffer_layout",
                    "threadgroup",
                    "maybe_unused",
                )
                and not (
                    attribute.name == "volatile"
                    and is_only_indexed(entry.body, parameter.name)
                )
                and not (
                    image_kind(parameter.param_type)
                    and is_image_attribute(attribute.name)
                )
            ):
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
        kinds = {RESOURCE_KINDS[q] for q in qualifiers if q in RESOURCE_KINDS}
        if len(kinds) > 1 or (
            qualifiers
            - set(RESOURCE_KINDS)
            - {"read", "read_write", "readonly", "write"}
        ):
            refuse(
                f"stage: the parameter '{parameter.name}' of '{entry.name}' has qualifiers {sorted(qualifiers)}"
            )
        kind = next(iter(kinds), None)
        if kind is None and image_kind(parameter.param_type):
            kind = "image"
        if structured:
            kind = "buffer"
        if kind == "shared":
            kind = "local"
        if kind is not None:
            node = A.VariableNode(
                parameter.name,
                parameter.param_type,
                attributes=parameter.attributes,
                qualifiers=sorted(qualifiers),
            )
            resource = self._resource(node, kind, qualifiers)
            self.declare(parameter.name, resource.symbol())
            is_volatile = kind != "buffer" and any(
                a.name == "volatile" for a in parameter.attributes or []
            )
            return f"{'volatile ' if is_volatile else ''}{resource.parameter}", None
        if t.kind in (
            "void",
            "pointer",
            "array",
            "event",
            "reservation",
            "clk_event_t",
            "ndrange_t",
        ):
            refuse(
                f"stage: the parameter '{parameter.name}' of '{entry.name}' has a type an OpenCL C kernel "
                "argument may not have (section 6.11)"
            )
        if t.kind == "struct" and self.holds_flags(t):
            self._check_buffer_layout(t, parameter.name)
        if t.is_value and t.is_bool:
            t = replace(t, stored=value("u", 32, t.lanes))
        self.declare(parameter.name, Symbol(cl, t, "", "uniform"))
        return member_declaration(t, cl), None

    def _resources_reached(self, body, own):
        """The program resources ``body`` reads directly or through the functions it calls."""
        names = identifier_names(body)
        used = {
            r for r in self.resource_order if self.resources[r].names & (names - own)
        }
        for callee in self._callees(body):
            used |= set(self.captures[callee])
        return used

    def _struct_lines(self):
        lines = []
        for name in self.struct_order:
            cl = cl_name(name)
            members = [
                f"{_INDENT}{member_declaration(t, member)};"
                for _, member, t in self.struct_fields[name]
            ]
            if not members:
                # OpenCL C has no structure without members (section 6.3); nothing reads this one.
                members = [f"{_INDENT}uchar cgl_empty;"]
            keyword = (
                self.union_keyword(name) if name in self.union_layouts else "struct"
            )
            lines.append(
                (cl, "\n".join([f"typedef {keyword} {cl} {{", *members, f"}} {cl};"]))
            )
        return lines

    def _header(self, body):
        lines = ["// Generated by CrossTL: OpenCL C 3.0"]
        if self.uses_half:
            # vload_half and vstore_half use half storage on devices without
            # half arithmetic. Enable the optional extension only if advertised.
            lines += [
                "#ifdef cl_khr_fp16",
                "#pragma OPENCL EXTENSION cl_khr_fp16 : enable",
                "#endif",
            ]
        if self.uses_mipmaps:
            lines.append("#pragma OPENCL EXTENSION cl_khr_mipmap_image : enable")
        if self.uses_multisampling:
            lines.append("#pragma OPENCL EXTENSION cl_khr_gl_msaa_sharing : enable")
        if self.uses_double:
            lines.append("#pragma OPENCL EXTENSION cl_khr_fp64 : enable")
        lines += [
            f"#pragma OPENCL EXTENSION {extension} : enable"
            for extension in wide_atomic_extensions(body)
        ]
        return "\n".join(lines)
