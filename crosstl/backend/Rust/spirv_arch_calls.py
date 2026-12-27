"""rust-gpu's ``spirv_std::arch`` functions imported as CrossGL built-in calls.

spirv-std names one function for each SPIR-V instruction and operand kind (crates/spirv-std/src/arch), as
``subgroup_i_add`` and ``subgroup_f_add`` for OpGroupNonUniformIAdd and OpGroupNonUniformFAdd. CrossGL has one
built-in for each operation, and its operand's type selects the instruction, so both become ``WaveActiveSum``.
spirv-std passes scopes, memory semantics, cluster sizes, lanes and stream numbers as constant generic arguments,
``atomic_i_add::<_, { Scope::Device as u32 }, { Semantics::NONE.bits() }>(&mut x, v)``, where CrossGL takes the
constant as an argument or fixes it in the built-in's name.

The mapping is exact or it refuses. CrossGL's atomics are relaxed device-scope atomics (GLSL 4.60 section 8.11),
so an atomic whose memory semantics order other accesses, or whose scope is CrossDevice, is refused. A barrier
becomes the CrossGL barrier the SPIR-V importer gives the same OpMemoryBarrier or OpControlBarrier
(:mod:`crosstl.backend.SPIRV.barrier_import`), which never weakens it; one that needs a sequence of CrossGL
barriers is refused, because a call expression is one call.
"""

from __future__ import annotations

import re

from crosstl.backend.SPIRV.barrier_import import (
    SpirvBarrierUnsupportedError,
    spirv_barrier_statements,
)

from .import_tables import RUST_FUNCTION_MAP
from .RustAst import (
    BinaryOpNode,
    CastNode,
    ConstNode,
    FunctionCallNode,
    MemberAccessNode,
    ReferenceNode,
)

# spirv_std::memory::Scope (crates/spirv-std/src/memory.rs), the SPIR-V Scope values.
SCOPES = {
    "CrossDevice": 0,
    "Device": 1,
    "Workgroup": 2,
    "Subgroup": 3,
    "Invocation": 4,
    "QueueFamily": 5,
    "ShaderCallKHR": 6,
}
# spirv_std::memory::Semantics, the SPIR-V Memory Semantics bits.
SEMANTICS = {
    "NONE": 0x0,
    "ACQUIRE": 0x2,
    "RELEASE": 0x4,
    "ACQUIRE_RELEASE": 0x8,
    "SEQUENTIALLY_CONST": 0x10,
    "UNIFORM_MEMORY": 0x40,
    "SUBGROUP_MEMORY": 0x80,
    "WORKGROUP_MEMORY": 0x100,
    "CROSS_WORKGROUP_MEMORY": 0x200,
    "ATOMIC_COUNTER_MEMORY": 0x400,
    "IMAGE_MEMORY": 0x800,
    "OUTPUT_MEMORY": 0x1000,
    "MAKE_AVAILABLE": 0x2000,
    "MAKE_VISIBLE": 0x4000,
    "VOLATILE": 0x8000,
}
# Semantics that make an atomic more than a relaxed read-modify-write (SPIR-V 1.6 section 3.25): the ordering bits,
# and the availability, visibility and volatile bits of the Vulkan memory model. Storage-class bits without an
# ordering order nothing.
_NON_RELAXED_SEMANTICS = 0x2 | 0x4 | 0x8 | 0x10 | 0x2000 | 0x4000 | 0x8000

# The operation each subgroup arithmetic function performs, its CrossGL wave name, and the operand kinds spirv-std
# spells it for (crates/spirv-std/src/arch/subgroup.rs): ``i_`` and ``f_`` integer and float arithmetic, ``s_``,
# ``u_`` and ``f_`` ordered comparisons, and the bitwise operations, which are logical for ``bool`` operands.
_ARITHMETIC = ("i_", "f_")
_ORDERED = ("s_", "u_", "f_")
_BITWISE = ("", "logical_")
_SUBGROUP_OPERATIONS = {
    "add": ("Sum", _ARITHMETIC),
    "mul": ("Product", _ARITHMETIC),
    "min": ("Min", _ORDERED),
    "max": ("Max", _ORDERED),
    "and": ("BitAnd", _BITWISE),
    "or": ("BitOr", _BITWISE),
    "xor": ("BitXor", _BITWISE),
}
# A reduction, an inclusive scan and an exclusive scan. HLSL names the exclusive sum and product WavePrefixSum and
# WavePrefixProduct.
_SCANS = {
    "": lambda operation: "WaveActive",
    "inclusive_": lambda operation: "WavePrefixInclusive",
    "exclusive_": lambda operation: (
        "WavePrefix" if operation in ("add", "mul") else "WavePrefixExclusive"
    ),
}
SUBGROUP_REDUCTIONS = {
    f"subgroup_{scan}{kind}{operation}": prefix(operation) + wave
    for operation, (wave, kinds) in _SUBGROUP_OPERATIONS.items()
    for kind in kinds
    for scan, prefix in _SCANS.items()
}
# Clustered reductions take the cluster size as their first constant generic argument, which CrossGL passes last.
SUBGROUP_CLUSTERED = {
    f"subgroup_clustered_{kind}{operation}": f"WaveClustered{wave}"
    for operation, (wave, kinds) in _SUBGROUP_OPERATIONS.items()
    for kind in kinds
}

# Functions whose CrossGL built-in takes the same arguments. spirv-std documents signed_max and friends as
# GLSL.std.450 SMax, SMin, UMax and UMin, which CrossGL's max and min select by type. Its named barriers are
# RUST_FUNCTION_MAP's, which a barrier statement's fence sequence (BARRIER_SEQUENCES) also reads.
RENAMES = {
    "ddx": "dFdx",
    "ddx_fine": "dFdxFine",
    "ddx_coarse": "dFdxCoarse",
    "ddy": "dFdy",
    "ddy_fine": "dFdyFine",
    "ddy_coarse": "dFdyCoarse",
    "fwidth": "fwidth",
    "fwidth_fine": "fwidthFine",
    "fwidth_coarse": "fwidthCoarse",
    **SUBGROUP_REDUCTIONS,
    "signed_max": "max",
    "signed_min": "min",
    "unsigned_max": "max",
    "unsigned_min": "min",
    "subgroup_all": "allInvocations",
    "subgroup_any": "anyInvocation",
    "subgroup_all_equal": "allInvocationsEqual",
    "subgroup_elect": "WaveIsFirstLane",
    "subgroup_broadcast": "subgroupBroadcast",
    "subgroup_broadcast_first": "WaveReadLaneFirst",
    "subgroup_shuffle": "WaveReadLaneAt",
    "subgroup_shuffle_xor": "WaveShuffleXor",
    "subgroup_shuffle_up": "WaveShuffleUp",
    "subgroup_shuffle_down": "WaveShuffleDown",
    "subgroup_quad_broadcast": "QuadReadLaneAt",
    "subgroup_ballot": "WaveActiveBallot",
    "subgroup_inverse_ballot": "WaveInverseBallot",
    "subgroup_ballot_bit_extract": "WaveBallotBitExtract",
    "subgroup_ballot_bit_count": "WaveBallotBitCount",
    "subgroup_ballot_inclusive_bit_count": "WaveBallotInclusiveBitCount",
    "subgroup_ballot_exclusive_bit_count": "WaveBallotExclusiveBitCount",
    "subgroup_ballot_find_lsb": "WaveBallotFindLSB",
    "subgroup_ballot_find_msb": "WaveBallotFindMSB",
    "is_helper_invocation": "IsHelperLane",
    "emit_vertex": "EmitVertex",
    "end_primitive": "EndPrimitive",
    # OpReportIntersectionKHR, OpIgnoreIntersectionKHR and OpTerminateRayKHR, and the mesh shading instructions,
    # as GL_EXT_ray_tracing and GL_EXT_mesh_shader name them.
    "report_intersection": "ReportHit",
    "ignore_intersection": "IgnoreHit",
    "terminate_ray": "AcceptHitAndEndSearch",
    "emit_mesh_tasks_ext": "DispatchMesh",
    "set_mesh_outputs_ext": "SetMeshOutputCounts",
    # OpEmitMeshTasksEXT with a payload operand is DXR's DispatchMesh, which takes the payload last too.
    "emit_mesh_tasks_ext_payload": "DispatchMesh",
}
# The scopes and semantics of spirv-std's named barriers (crates/spirv-std/src/arch/barrier.rs), so that a
# memory_barrier or control_barrier written with them reads as the named barrier does.
_ACQUIRE_RELEASE = SEMANTICS["ACQUIRE_RELEASE"]
_WORKGROUP_MEMORY = SEMANTICS["WORKGROUP_MEMORY"]
_DEVICE_MEMORY = SEMANTICS["UNIFORM_MEMORY"] | SEMANTICS["IMAGE_MEMORY"]
NAMED_BARRIERS = {
    (
        "memory_barrier",
        (2, _ACQUIRE_RELEASE | _WORKGROUP_MEMORY),
    ): "workgroup_memory_barrier",
    ("memory_barrier", (1, _ACQUIRE_RELEASE | _DEVICE_MEMORY)): "device_memory_barrier",
    (
        "memory_barrier",
        (1, _ACQUIRE_RELEASE | _DEVICE_MEMORY | _WORKGROUP_MEMORY),
    ): "all_memory_barrier",
    (
        "control_barrier",
        (2, 2, _ACQUIRE_RELEASE | _WORKGROUP_MEMORY),
    ): "workgroup_memory_barrier_with_group_sync",
    (
        "control_barrier",
        (2, 1, _ACQUIRE_RELEASE | _DEVICE_MEMORY),
    ): "device_memory_barrier_with_group_sync",
    (
        "control_barrier",
        (2, 1, _ACQUIRE_RELEASE | _DEVICE_MEMORY | _WORKGROUP_MEMORY),
    ): "all_memory_barrier_with_group_sync",
}
# OpGroupNonUniformQuadSwap's direction (SPIR-V 1.6 section 3.42.24): horizontal, vertical or diagonal.
QUAD_SWAPS = ("QuadReadAcrossX", "QuadReadAcrossY", "QuadReadAcrossDiagonal")
# OpReadClockKHR at subgroup scope is GL_ARB_shader_clock's clock, at device scope GL_EXT_shader_realtime_clock's.
CLOCKS = {
    "read_clock_khr": {"Subgroup": "clockARB", "Device": "clockRealtimeEXT"},
    "read_clock_uvec2_khr": {
        "Subgroup": "clock2x32ARB",
        "Device": "clockRealtime2x32EXT",
    },
}
# Atomics whose CrossGL built-in takes the same operands: the location, and the value unless it is a load.
ATOMICS = {
    "atomic_load": "atomicLoad",
    "atomic_store": "atomicStore",
    "atomic_i_add": "atomicAdd",
    "atomic_f_add": "atomicAdd",
    "atomic_s_min": "atomicMin",
    "atomic_u_min": "atomicMin",
    "atomic_f_min": "atomicMin",
    "atomic_s_max": "atomicMax",
    "atomic_u_max": "atomicMax",
    "atomic_f_max": "atomicMax",
    "atomic_and": "atomicAnd",
    "atomic_or": "atomicOr",
    "atomic_xor": "atomicXor",
    "atomic_exchange": "atomicExchange",
}
# OpAtomicIIncrement, OpAtomicIDecrement and OpAtomicISub return the original value, as OpAtomicIAdd does, of
# adding 1, -1 and the negated value.
ATOMIC_ADDENDS = {"atomic_i_increment", "atomic_i_decrement", "atomic_i_sub"}
# What a function returns when it is not the type of an operand (crates/spirv-std/src/arch).
_VALUE_TYPES = {
    **dict.fromkeys(
        (
            "subgroup_all",
            "subgroup_any",
            "subgroup_all_equal",
            "subgroup_elect",
            "subgroup_inverse_ballot",
            "subgroup_ballot_bit_extract",
            "is_helper_invocation",
            "report_intersection",
        ),
        "bool",
    ),
    **dict.fromkeys(
        (
            "subgroup_ballot_bit_count",
            "subgroup_ballot_inclusive_bit_count",
            "subgroup_ballot_exclusive_bit_count",
            "subgroup_ballot_find_lsb",
            "subgroup_ballot_find_msb",
        ),
        "u32",
    ),
    "subgroup_ballot": "UVec4",
    "read_clock_khr": "u64",
    "read_clock_uvec2_khr": "UVec2",
    "atomic_store": None,
}
_COMPONENT_TYPES = {"": "f32", "i": "i32", "u": "u32", "b": "bool", "d": "f64"}
_KNOWN = (
    set(RENAMES)
    | set(SUBGROUP_CLUSTERED)
    | set(CLOCKS)
    | set(ATOMICS)
    | ATOMIC_ADDENDS
    | {
        "memory_barrier",
        "control_barrier",
        "subgroup_broadcast_const",
        "subgroup_quad_swap",
        "execute_callable",
        "emit_stream_vertex",
        "end_stream_primitive",
        "vector_extract_dynamic",
        "vector_insert_dynamic",
        "atomic_compare_exchange",
    }
)
# The module paths spirv-std's arch functions are reached through.
_ARCH_QUALIFIERS = {("spirv_std", "arch"), ("arch",), ("crate", "arch")}
_MEMORY_PREFIX = re.compile(r"^(?:::)?(?:(?:crate|spirv_std)::)?(?:memory::)?")
_INTEGER = re.compile(
    r"^(0[xX][0-9a-fA-F_]+|0[bB][01_]+|[0-9][0-9_]*)(?:u32|i32|usize)?$"
)


def constant_generic_value(text, constants=None):
    """The value of a scope or semantics constant generic argument, or ``None`` when it is not one.

    It accepts what spirv-std's own functions write, ``{ Scope::Device as u32 }`` and
    ``{ Semantics::ACQUIRE_RELEASE.bits() | Semantics::UNIFORM_MEMORY.bits() }``, the typed ``Scope::Device`` and
    ``Semantics::NONE`` of the nightly API, integer literals, and the names of ``constants``.
    """
    text = text.strip()
    while text.startswith("{") and text.endswith("}"):
        text = text[1:-1].strip()
    if not text:
        return None
    value = 0
    for term in text.split("|"):
        term = _MEMORY_PREFIX.sub("", term.strip())
        while term.startswith("(") and term.endswith(")"):
            term = term[1:-1].strip()
        term = re.sub(r"\s+as\s+u32$", "", term)
        term = re.sub(r"\.bits\(\)$", "", term)
        integer = _INTEGER.match(term)
        if integer is not None:
            value |= int(integer.group(1).replace("_", ""), 0)
            continue
        if constants and term in constants:
            value |= constants[term]
            continue
        kind, _, name = term.partition("::")
        table = {"Scope": SCOPES, "Semantics": SEMANTICS}.get(kind)
        if table is None or name not in table:
            return None
        value |= table[name]
    return value


class RustSpirvArchCallMixin:
    """Write calls of ``spirv_std::arch`` functions as CrossGL built-in calls."""

    # The program's integer, scope and memory semantics constants, which a constant generic argument may name.
    spirv_memory_constants = {}

    def register_spirv_memory_constants(self, ast):
        self.spirv_memory_constants = {}
        declared = {
            getattr(item, "name", None)
            for item in [*ast.structs, *(getattr(ast, "enums", None) or [])]
        }
        if declared & {"Scope", "Semantics"}:
            return
        for variable in ast.global_variables:
            if isinstance(variable, ConstNode):
                value = self.spirv_memory_constant_value(variable.value)
                if value is not None:
                    self.spirv_memory_constants[variable.name] = value

    def spirv_memory_constant_value(self, node):
        """The value of a constant's initializer made of scopes, semantics, integers and ``|``, or ``None``."""
        if isinstance(node, str):
            return constant_generic_value(node, self.spirv_memory_constants)
        if isinstance(node, CastNode):
            return self.spirv_memory_constant_value(node.expression)
        if isinstance(node, FunctionCallNode) and not node.args:
            if isinstance(node.name, MemberAccessNode) and node.name.member == "bits":
                return self.spirv_memory_constant_value(node.name.object)
        if isinstance(node, BinaryOpNode) and node.op == "|":
            left = self.spirv_memory_constant_value(node.left)
            right = self.spirv_memory_constant_value(node.right)
            return None if left is None or right is None else left | right
        return None

    def format_spirv_memory_constant(self, node):
        """``const SCOPE: u32 = Scope::Device as u32`` by its value, or ``None`` for any other constant."""
        if node.name not in self.spirv_memory_constants:
            return None
        if not re.search(r"\b(?:Scope|Semantics)::", repr(node.value)):
            return None
        return f"const uint {node.name} = {self.spirv_memory_constants[node.name]}u;"

    def spirv_arch_function_name(self, function_name):
        """The spirv-std arch function ``function_name`` calls and its generic arguments, or ``(None, [])``."""
        if not isinstance(function_name, str):
            return None, []
        stripped, generic_args = self.split_function_type_arguments(function_name)
        if not isinstance(stripped, str):
            return None, []
        resolved = self.resolve_imported_module_path(stripped)
        segments = resolved.split("::")
        name = segments[-1]
        if name not in _KNOWN:
            return None, []
        if len(segments) == 1:
            if self.is_user_defined_function(name):
                return None, []
            if self.lookup_local_callable_name(name) is not None:
                return None, []
        elif tuple(segments[:-1]) not in _ARCH_QUALIFIERS:
            return None, []
        return name, list(generic_args)

    def format_spirv_arch_call(self, function_name, args, arg_nodes=None):
        """CrossGL for a call of a ``spirv_std::arch`` function, or ``None`` when ``function_name`` is not one."""
        name, generic_args = self.spirv_arch_function_name(function_name)
        if name is None:
            return None
        if name == "report_intersection":
            args = self.report_intersection_arguments(args)
        if name == "vector_insert_dynamic":
            vector = arg_nodes and self.glam_library_type(
                self.infer_value_type(arg_nodes[0])
            )
            inserted = self._glam_function(vector, "insert_dynamic", args, arg_nodes)
            if inserted is None:
                return self.refuse_spirv_arch_call(
                    name, "its vector's type is not known"
                )
            return self._glam_call(inserted)
        if name in RENAMES:
            return f"{RENAMES[name]}({', '.join(args)})"
        if (
            name in ATOMICS
            or name in ATOMIC_ADDENDS
            or name == "atomic_compare_exchange"
        ):
            return self.format_spirv_atomic_call(name, generic_args, args, arg_nodes)
        if name in ("memory_barrier", "control_barrier"):
            return self.format_spirv_barrier_call(name, generic_args, args)
        if name in CLOCKS:
            scope = self.spirv_arch_constant(generic_args, 0)
            scope_name = next(
                (key for key, value in SCOPES.items() if value == scope), None
            )
            builtin = CLOCKS[name].get(scope_name)
            if builtin is None or args:
                return self.refuse_spirv_arch_call(
                    name,
                    "CrossGL reads the shader clock at subgroup or device scope only",
                )
            return f"{builtin}()"
        return self.format_spirv_constant_operand_call(name, generic_args, args)

    def infer_spirv_arch_return_type(self, function_name, arg_nodes):
        """The Rust type a ``spirv_std::arch`` call returns, or ``None``.

        The functions without a type of their own return a value of their operand's type: an atomic the value at
        its location, a subgroup operation the type it reduces, scans or moves.
        """
        name, _generic_args = self.spirv_arch_function_name(function_name)
        if name is None or not arg_nodes:
            return _VALUE_TYPES.get(name)
        if name in _VALUE_TYPES:
            return _VALUE_TYPES[name]
        operand = arg_nodes[0]
        if isinstance(operand, ReferenceNode):
            operand = operand.expression
        operand_type = self.infer_value_type(operand)
        if name == "vector_extract_dynamic":
            vector = re.fullmatch(
                r"([iubd]?)vec[234]", str(self.map_type(operand_type))
            )
            return _COMPONENT_TYPES[vector.group(1)] if vector else None
        return operand_type

    def format_spirv_constant_operand_call(self, name, generic_args, args):
        """The arch calls whose constant generic argument CrossGL passes as an operand or names."""
        if name in SUBGROUP_CLUSTERED:
            size = self.spirv_arch_constant(generic_args, 0)
            if size is None or len(args) != 1:
                return self.refuse_spirv_arch_call(
                    name, "its cluster size is not a constant"
                )
            return f"{SUBGROUP_CLUSTERED[name]}({args[0]}, {size}u)"
        if name == "subgroup_broadcast_const":
            lane = self.spirv_arch_constant(generic_args, 1)
            if lane is None or len(args) != 1:
                return self.refuse_spirv_arch_call(name, "its lane is not a constant")
            return f"subgroupBroadcast({args[0]}, {lane}u)"
        if name == "subgroup_quad_swap":
            direction = self.spirv_arch_constant(generic_args, 0)
            if direction not in range(len(QUAD_SWAPS)) or len(args) != 1:
                return self.refuse_spirv_arch_call(
                    name, "its direction is not the constant 0, 1 or 2"
                )
            return f"{QUAD_SWAPS[direction]}({args[0]})"
        if name == "execute_callable":
            index = self.spirv_arch_constant(generic_args, 1)
            if index is None or len(args) != 1:
                return self.refuse_spirv_arch_call(
                    name, "its shader binding table index is not a constant"
                )
            # OpExecuteCallableKHR is DXR's CallShader, which takes the shader index first.
            return f"CallShader({index}u, {args[0]})"
        if name in ("emit_stream_vertex", "end_stream_primitive"):
            stream = self.spirv_arch_constant(generic_args, 0)
            if stream is None or args:
                return self.refuse_spirv_arch_call(name, "its stream is not a constant")
            builtin = (
                "EmitStreamVertex"
                if name == "emit_stream_vertex"
                else "EndStreamPrimitive"
            )
            return f"{builtin}({stream})"
        # vector_extract_dynamic is OpVectorExtractDynamic, a vector indexed by a value.
        if len(args) != 2:
            return self.refuse_spirv_arch_call(name, "it takes a vector and an index")
        return f"{args[0]}[{args[1]}]"

    def spirv_arch_constant(self, generic_args, position):
        if position >= len(generic_args):
            return None
        return constant_generic_value(
            generic_args[position], self.spirv_memory_constants
        )

    def format_spirv_atomic_call(self, name, generic_args, args, arg_nodes):
        """An atomic read-modify-write as CrossGL's relaxed device-scope atomic, or a refusal."""
        semantics_count = 2 if name == "atomic_compare_exchange" else 1
        scope = self.spirv_arch_constant(generic_args, 1)
        semantics = [
            self.spirv_arch_constant(generic_args, 2 + offset)
            for offset in range(semantics_count)
        ]
        if scope is None or None in semantics:
            return self.refuse_spirv_arch_call(
                name, "its scope and memory semantics are not constants"
            )
        if scope == SCOPES["CrossDevice"]:
            return self.refuse_spirv_arch_call(
                name,
                "its CrossDevice scope is wider than CrossGL's device-scope atomics",
            )
        if any(value & _NON_RELAXED_SEMANTICS for value in semantics):
            return self.refuse_spirv_arch_call(
                name,
                "its memory semantics order other memory accesses, and CrossGL's atomics are relaxed",
            )
        if name in ATOMICS:
            if len(args) != (1 if name == "atomic_load" else 2):
                return self.refuse_spirv_arch_call(
                    name, "it takes a location and a value"
                )
            return f"{ATOMICS[name]}({', '.join(args)})"
        if name == "atomic_compare_exchange":
            if len(args) != 3:
                return self.refuse_spirv_arch_call(
                    name, "it takes a location, a value and a comparator"
                )
            # spirv-std passes the new value before the comparator; CrossGL, like GLSL, takes the comparator
            # first. Both return the original value.
            return f"atomicCompareExchange({args[0]}, {args[2]}, {args[1]})"
        return self.format_spirv_atomic_addend(name, args, arg_nodes)

    def format_spirv_atomic_addend(self, name, args, arg_nodes):
        expected = 2 if name == "atomic_i_sub" else 1
        if len(args) != expected:
            return self.refuse_spirv_arch_call(name, "it takes a location and a value")
        location_type = self.spirv_atomic_location_type(arg_nodes)
        if location_type is None:
            return self.refuse_spirv_arch_call(
                name, "its location is not a 32-bit integer CrossGL can type"
            )
        if name == "atomic_i_sub":
            return f"atomicAdd({args[0]}, -({args[1]}))"
        if name == "atomic_i_increment":
            one = "1u" if location_type == "uint" else "1"
            return f"atomicAdd({args[0]}, {one})"
        # -1 in a uint location is its largest value, which adds -1 modulo 2^32.
        minus_one = "4294967295u" if location_type == "uint" else "-1"
        return f"atomicAdd({args[0]}, {minus_one})"

    def spirv_atomic_location_type(self, arg_nodes):
        """``int`` or ``uint``, the type of the location an atomic updates, or ``None`` for any other type."""
        if not arg_nodes:
            return None
        location = arg_nodes[0]
        if isinstance(location, ReferenceNode):
            location = location.expression
        location_type = self.infer_call_argument_type(location)
        if not isinstance(location_type, str):
            return None
        location_type = (
            location_type.strip().removeprefix("&").removeprefix("mut ").strip()
        )
        integer_types = {"u32": "uint", "uint": "uint", "i32": "int", "int": "int"}
        return integer_types.get(location_type)

    def format_spirv_barrier_call(self, name, generic_args, args):
        """OpMemoryBarrier and OpControlBarrier as the CrossGL barrier SPIR-V's importer gives them."""
        operand_count = 2 if name == "memory_barrier" else 3
        values = [
            self.spirv_arch_constant(generic_args, position)
            for position in range(operand_count)
        ]
        if args or len(generic_args) != operand_count or None in values:
            return self.refuse_spirv_arch_call(
                name, "its scopes and memory semantics are not constants"
            )
        exact = NAMED_BARRIERS.get((name, tuple(values)))
        if exact is not None:
            return f"{RUST_FUNCTION_MAP[exact]}()"
        opcode = "OpMemoryBarrier" if name == "memory_barrier" else "OpControlBarrier"
        try:
            statements = spirv_barrier_statements(opcode, values, ())
        except SpirvBarrierUnsupportedError as error:
            return self.refuse_spirv_arch_call(name, str(error))
        if not statements:
            return self.refuse_spirv_arch_call(
                name, "a memory barrier without storage classes orders nothing"
            )
        if len(statements) != 1:
            return self.refuse_spirv_arch_call(
                name,
                "CrossGL writes it as a sequence of barriers, which is not one call",
            )
        return f"{statements[0].name}()"

    def refuse_spirv_arch_call(self, name, reason):
        return self.refuse_import(
            f"spirv_std::arch::{name} has no CrossGL translation: {reason}",
            placeholder="0",
        )
