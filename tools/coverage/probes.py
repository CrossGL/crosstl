"""Minimal probe programs: one call of one feature inside a compute kernel, or a shader of the one stage that has the
feature.

Arguments are read from input buffers, so no call folds to a constant, and the result is written to an output
buffer, so no call is dead code. Output probes are CrossGL (:mod:`.crossgl`); input probes are written in the source
language. A *baseline* probe reads the same arguments but makes no call; :mod:`.semantic` subtracts it to find the
instructions the call itself lowers to. Where the language's compiler removes values nothing uses, the baseline keeps
its boolean arguments in use, so the comparisons that make them are subtracted too (:meth:`.Dialect.retain`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial

from . import (
    atomic_results,
    constructs,
    execution,
    extended_arithmetic,
    float_predicates,
    float_results,
    glam_arrays,
    lanes,
    opencl_atomics,
    opencl_results,
    optix,
    ray_addresses,
    uniform_probes,
)
from .dialect import Buffer, Dialect, NoSpelling, ProbeError
from .features.spirv import STRUCT_FORMS
from .languages import DIALECTS
from .model import (
    ATOMIC_OPERANDS,
    POINTER_SIZED,
    RAYTRACING_STAGES,
    SCHEDULE_MASK,
    STRING,
    VOID,
    Feature,
    Param,
    Signature,
    Type,
    tuple_element,
    tuple_of,
)
from .objects import Receiver, Uniform, Uniforms, local_object
from .rust_rotations import EXPRESSIONS as ROTATIONS
from .rust_rotations import kernel as rotation_kernel
from .rustgpu import SLICE_COPY

__all__ = ["DIALECTS", "NoSpelling", "Probe", "ProbeError", "build", "spell"]
_AMD_SCHEDULE_GROUP = Signature(
    VOID, (Param(Type.other(SCHEDULE_MASK)), Param(Type("int")), Param(Type("int")))
)
_BUFFERS = {"float": "fin", "int": "iin", "uint": "uin"}
# Fragment-shader functions whose first argument must be a shader input itself, not a value computed from one.
_INTERPOLANTS = frozenset(
    "interpolateAtCentroid interpolateAtOffset interpolateAtSample InterpolateAtCentroid InterpolateAtOffset "
    "InterpolateAtSample EvaluateAttributeAtCentroid EvaluateAttributeAtSample EvaluateAttributeCentroid "
    "EvaluateAttributeSnapped GetAttributeAtVertex".split()
)
# Those whose input must not be interpolated, because the function reads one vertex's value.
_FLAT = frozenset({"GetAttributeAtVertex"})
# Stages whose probe is one dialect method, which takes the buffers, the body and the declarations.
_STAGE_PROGRAMS = {
    "geometry": "geometry",
    "tessellation-control": "tessellation_control",
    "mesh": "mesh",
    "task": "task",
    "node": "node",
}
# Stages whose probe declares a payload, which a parameter of a user-defined or by-reference type takes: the task
# payload a task shader hands to its mesh workgroups, the ray payload a hit shader receives and can trace with, and
# the data a callable shader receives and can pass to another.
_PAYLOAD_STAGES = frozenset({"task", "any-hit", "closest-hit", "callable"})
# The stage that starts rays: its probe passes a user-defined inout parameter a ray payload it declares as a local.
_TRACING_STAGE = "ray-generation"
# A ray descriptor, as the HLSL and Slang feature lists spell its type. A probe fills one in field by field.
_RAY_DESCRIPTIONS = frozenset({"ray_desc", "RayDesc"})
# The hit attributes a probe passes for a user-defined type outside the payload stages: those ``ReportHit`` reports
# from an intersection shader and a hit object hands back. HLSL, Slang and CrossGL spell the triangle attributes alike.
_HIT_ATTRIBUTES = "BuiltInTriangleIntersectionAttributes"
# Languages whose runtime may round a float converted to a 16-bit float toward zero, where CrossGL rounds it to
# nearest: Direct3D does ("Round-to-zero must be used during conversion to another float format", D3D11.3 functional
# specification, section 3.2.2). Their features' probes, native and CrossGL, convert a 16-bit float argument from a
# float input on a grid of 2^-8, which every input of magnitude below 4 keeps exact in binary16, so the probe of a
# 16-bit operation does not depend on the rounding of the conversion that makes its argument.
_TOWARD_ZERO = frozenset({"hlsl"})
_HALF_GRID = ("256.0", "0.00390625")
# Languages whose native probes declare the output as an HLSL structured buffer, whose element of 3 components is 12
# bytes in DXIL. CrossGL's default layout, std430, makes it 16 (GLSL 4.60 section 7.6.2.2), so the CrossGL probe of a
# feature of theirs marks a 3-component output with the layout the native probe has.
_STRUCTURED = {"hlsl": "hlsl_structured"}

# RWByteAddressBuffer exchange methods return the original value through
# their final out parameter. Keep this separate from their storage effects.
_EXCHANGE_RESULTS = {
    "InterlockedExchange": "uint",
    "InterlockedCompareExchange": "uint",
    "InterlockedExchangeFloat": "float",
    "InterlockedCompareExchangeFloatBitwise": "float",
    "InterlockedExchange64": "int64",
    "InterlockedCompareExchange64": "int64",
}


@dataclass(frozen=True)
class Probe:
    """A probe's source, entry point and file suffix. ``reads`` is what a compute probe of a function computes from:
    the scalar type of each input element its call reads, in order, and then its output buffer's element. Two probes with
    equal ``reads`` call their functions on the same input elements and store the same kind of result, so
    :mod:`.runner` runs a CrossGL probe that calls a counterpart overload against the native probe only when they are
    equal. It is empty for every other probe.
    """

    language: str
    source: str
    entry: str
    suffix: str
    reads: tuple[str, ...] = ()
    # The GLSL input of an unmodified SPIR-V construct, used to bound dispatch.
    glsl_source: str = field(default="", kw_only=True, compare=False, repr=False)


def spell(kind: Type, language: str) -> str:
    return DIALECTS[language].type(kind)


# Scalars no input or output buffer holds: they are read from, and stored as, a 32-bit buffer element.
_STORAGE = {
    "bool": "float",
    "double": "float",
    "half": "float",
    "int8": "int",
    "int16": "int",
    "int64": "int",
    "uint8": "uint",
    "uint16": "uint",
    "uint64": "uint",
    "int8x4_packed": "uint",
    "uint8x4_packed": "uint",
    "usize": "uint",
}

_SIGNED_BIT_QUERIES = {"bitCount", "findLSB", "findMSB"}
_UNSIGNED_BIT_QUERIES = {"countbits", "firstbithigh", "firstbitlow"}
_BIT_QUERIES = {
    "glsl": _SIGNED_BIT_QUERIES,
    "gles": _SIGNED_BIT_QUERIES,
    "hlsl": _UNSIGNED_BIT_QUERIES,
    "slang": _UNSIGNED_BIT_QUERIES,
}


def _storage(scalar: str) -> str:
    return _STORAGE.get(scalar, scalar)


class _Builder:
    def __init__(
        self,
        dialect: Dialect,
        receiver: Receiver | None = None,
        interpolant: str = "",
        payload: bool = False,
        tracing: bool = False,
        half_grid: bool = False,
        paired_output: bool = False,
    ):
        self.dialect = dialect
        # Whether a 16-bit float argument is converted from a float input on :data:`_HALF_GRID`.
        self.half_grid = half_grid
        self.paired_output = paired_output
        self.receiver = receiver
        self.interpolant = interpolant
        # Whether the probe declares a payload (:data:`_PAYLOAD_STAGES`).
        self.payload = payload
        # Whether the probe can declare a payload local (:data:`_TRACING_STAGE`), and whether a call passes one.
        self.tracing = tracing
        self.traced = False
        self.uniforms = Uniforms(dialect)
        self.offsets: dict[str, int] = {}
        # The scalar type of each input element the call reads, in order, and a buffer's storage and ``[]`` for one it
        # passes whole.
        self.reads: list[str] = []
        self.lines: list[str] = list(receiver.locals) if receiver else []
        # Variables the compute workgroup shares, for a parameter that takes one.
        self.shared: list[str] = []
        # Uniforms that hold pointers to device memory, for a parameter that takes one.
        self.pointers: list[str] = []
        self.word_references: list[str] = []
        # Variables in constant memory, for a parameter that takes the address of one.
        self.constants: list[str] = []
        # What the arguments the dialect makes itself declare before the entry point (Dialect.handle).
        self.handles: list[str] = []
        # Fragment-shader inputs as ``(type spelling, name)``.
        self.inputs: list[Buffer] = []
        # Boolean scalar and vector argument locals, which a baseline probe keeps in use (Dialect.retain).
        self.conditions: list[tuple[Type, str]] = []
        # The receiver a method changes in place, as ``(type, local)``; a call that returns nothing stores it.
        self.mutated: tuple[Type, str] | None = None

    def element(self, scalar: str) -> str:
        storage = _storage(scalar)
        offset = self.offsets.get(storage, 0)
        self.offsets[storage] = offset + 1
        self.reads.append(scalar)
        read = self.dialect.read(_BUFFERS[storage], offset)
        if scalar == "bool":
            return self.dialect.positive(read)
        if scalar == "half" and self.half_grid:
            scale, step = _HALF_GRID
            whole = self.dialect.cast(Type("int"), f"({read} * {scale})")
            read = f"({self.dialect.cast(Type(storage), whole)} * {step})"
        if scalar != storage:
            return self.dialect.cast(Type(scalar), read)
        return read

    def value(self, kind: Type) -> str:
        if kind.count:
            parts = [self.value(kind.element) for _ in range(kind.count)]
            return self.dialect.array(kind, parts)
        held = tuple_element(kind.opaque)
        if held:
            element, length = held
            parts = [self.element(element.scalar) for _ in range(length)]
            return self.dialect.construct(kind, parts)
        if not kind.shape:
            return self.element(kind.scalar)
        if len(kind.shape) == 1:
            parts = [self.element(kind.scalar) for _ in range(kind.shape[0])]
            return self.dialect.construct(kind, parts)
        columns, rows = kind.shape
        count, size = (rows, columns) if self.dialect.rows_first else (columns, rows)
        inner = Type(kind.scalar, (size,))
        return self.dialect.construct(kind, [self.value(inner) for _ in range(count)])

    @property
    def declarations(self) -> list[str]:
        """The resources the probe declares before its entry point."""
        objects = self.receiver.declarations if self.receiver else []
        return (
            objects
            + self.uniforms.declarations
            + self.shared
            + self.pointers
            + self.constants
            + self.handles
        )

    def _resource(self, kind: Type) -> bool:
        if (self.payload or self.tracing) and kind.opaque == "udt":
            return True
        if kind.opaque in _RAY_DESCRIPTIONS or local_object(kind, self.dialect):
            return True
        return (
            bool(self.receiver and self.receiver.takes(kind))
            or self.uniforms.takes(kind)
            or self.dialect.handle(kind, "") is not None
            or self.dialect.making(kind.opaque) is not None
        )

    def _attributes(self, param: Param) -> bool:
        """Whether ``param`` takes hit attributes: a user-defined ``in`` or ``out`` parameter outside a payload stage.
        A user-defined ``inout`` parameter there is a payload, which such a probe does not declare.
        """
        return (
            not self.payload
            and param.type.opaque == "udt"
            and param.direction in ("in", "out")
        )

    def _hit_attributes(self, name: str, filled: bool) -> list[str]:
        """Triangle hit attributes ``name``, with barycentrics the input buffers give when ``filled``."""
        lines = [f"{_HIT_ATTRIBUTES} {name};"]
        if filled:
            lines.append(f"{name}.barycentrics = {self.value(Type('float', (2,)))};")
        return lines

    def _ray(self, name: str) -> list[str]:
        """A ray descriptor ``name`` whose origin and direction the input buffers give."""
        vector = Type("float", (3,))
        return [
            f"RayDesc {name};",
            f"{name}.Origin = {self.value(vector)};",
            f"{name}.TMin = 0.0;",
            f"{name}.Direction = {self.value(vector)};",
            f"{name}.TMax = 1.0;",
        ]

    def _arguments(
        self, signature: Signature, *, array_result: bool = False
    ) -> tuple[list[str], Type | None]:
        dialect, arguments, output = self.dialect, [], None
        receiver = self.receiver
        result = signature.result
        read = array_result or bool(
            result.opaque
            and (dialect.reading(result.opaque) or dialect.holding(result.opaque))
        )
        # LLVM's AMD scheduling group takes three immediates. The mask for all
        # ALU instructions is 1, followed by a single instruction in group 0.
        if signature == _AMD_SCHEDULE_GROUP:
            if dialect.language == "crossgl":
                return ["1", "1", "0"], None
            if dialect.language == "mojo":
                mask = dialect.handle(Type.other(SCHEDULE_MASK), "a0")
                self.handles += mask.declarations
                return [mask.argument, "1", "0"], None
        params = [p.type for p in signature.params if not self._attributes(p)]
        for kind in ([] if read else [result]) + params:
            if not self._resource(kind):
                # Raises ProbeError for what the language cannot spell.
                dialect.type(kind.element)
        for index, param in enumerate(signature.params):
            local = f"a{index}"
            if self.payload and (
                param.type.opaque == "udt" or param.direction == "inout"
            ):
                arguments.append(dialect.payload)
            elif (
                self.tracing
                and param.type.opaque == "udt"
                and param.direction == "inout"
            ):
                self.traced = True
                arguments.append(dialect.payload)
            elif local_object(param.type, dialect):
                self.lines += local_object(param.type, dialect, local)
                arguments.append(local)
            elif self._attributes(param):
                self.lines += self._hit_attributes(local, param.direction == "in")
                arguments.append(
                    local if param.direction == "in" else dialect.out_argument(local)
                )
            elif receiver and receiver.takes(param.type):
                arguments.append(receiver.argument(param.type))
            elif self.uniforms.takes(param.type):
                arguments.append(self.uniforms.argument(param.type))
            elif handle := dialect.handle(param.type, local):
                self.lines += handle.lines
                self.handles += handle.declarations
                arguments.append(handle.argument)
            elif made := dialect.making(param.type.opaque):
                kind, make = made
                self.lines.append(dialect.declare(kind, local, self.value(kind)))
                argument = make.format(local)
                if param.direction == "address":
                    argument = dialect.address(argument)
                arguments.append(argument)
            elif param.type.opaque in _RAY_DESCRIPTIONS:
                self.lines += self._ray(local)
                arguments.append(local)
            elif index == 0 and self.interpolant:
                kind = dialect.type(param.type)
                if self.interpolant == "flat":
                    kind = dialect.flat(kind)
                self.inputs.append((kind, local))
                arguments.append(dialect.stage_input(local))
            elif param.direction in ATOMIC_OPERANDS:
                if output is not None:
                    raise ProbeError("more than one inout parameter")
                if param.direction == "atomic":
                    arguments.append(dialect.atomic_argument(param.type))
                else:
                    arguments.append(dialect.inout_argument())
                output = param.type
            elif param.direction == "buffer":
                storage = _storage(param.type.scalar)
                if param.type.shape or storage not in _BUFFERS:
                    raise ProbeError(f"no probe buffer holds {param.type.scalar}")
                self.offsets.setdefault(storage, 0)
                self.reads.append(f"{storage}[]")
                arguments.append(dialect.buffer_argument(_BUFFERS[storage]))
            elif param.direction == "slice output":
                if output is not None or dialect.language not in ("rust", "crossgl"):
                    raise ProbeError("expected a single Rust or CrossGL output slice")
                # A slice write always starts at index zero. Only the first invocation can write it,
                # and the probe must keep those stores instead of overwriting them with a dummy value.
                guard = (
                    "if i != 0 { return; }"
                    if dialect.language == "rust"
                    else "if (i != 0u) { return; }"
                )
                self.lines.insert(0, guard)
                arguments.append("outp")
                output = param.type.element
            elif param.direction == "out":
                self.lines.append(dialect.declare(param.type, local))
                arguments.append(dialect.out_argument(local))
            elif param.direction == "const" and param.type.count:
                self.lines.append(dialect.constant_array(param.type, local))
                arguments.append(local)
            elif param.direction == "const":
                arguments.append(dialect.constant(param.type))
            elif param.direction == "cluster":
                arguments.append("4u")
            elif param.direction == "first lane":
                arguments.append("0u")
            elif param.direction == "delta":
                arguments.append("1")
            elif param.direction == "condition":
                arguments.append(dialect.true)
            elif param.direction == "address":
                value = self.value(param.type)
                self.lines.append(dialect.declare(param.type, local, value))
                arguments.append(dialect.address(local))
            elif param.direction == "elements":
                value = self.value(param.type.element)
                self.lines.append(dialect.declare_elements(param.type, local, value))
                arguments.append(local)
            elif param.direction == "workgroup":
                self.shared.append(dialect.workgroup(param.type, local))
                if param.type.count:
                    element = param.type.element
                    self.lines += [
                        f"{local}[{n}] = {self.value(element)};"
                        for n in range(param.type.count)
                    ]
                else:
                    self.lines.append(f"{local} = {self.value(param.type)};")
                arguments.append(dialect.workgroup_argument(local))
            elif param.direction == "workgroup address":
                shared = dialect.shared_pointer(
                    param.type, local, self.value(param.type)
                )
                self.shared += shared.declarations
                self.lines += shared.lines
                arguments.append(shared.argument)
            elif param.direction == "constant address":
                self.constants.append(dialect.constant_memory(param.type, local))
                arguments.append(dialect.address(local))
            elif param.direction == "word reference":
                self.word_references.append(local)
                arguments.append(local)
            elif param.direction == "pointer":
                self.pointers.append(dialect.pointer(param.type, local))
                arguments.append(local)
            elif param.direction == "mutable":
                value = self.value(param.type)
                self.lines.append(dialect.declare_mutable(param.type, local, value))
                arguments.append(local)
                self.mutated = (param.type, local)
            else:
                value = self.value(param.type)
                if bound := _index_bound(signature, param):
                    value = f"({value}) % {bound}"
                self.lines.append(dialect.declare(param.type, local, value))
                arguments.append(local)
                kind = param.type
                if kind.scalar == "bool" and not (kind.count or kind.opaque):
                    self.conditions.append((kind, local))
        return arguments, output

    def _vector_memory(self, name, signature, arguments):
        """Bound the vector offset in the local array and expose every stored lane."""
        element = signature.params[-1].type
        store = signature.result == VOID
        vector = signature.params[0].type if store else signature.result
        lanes = vector.shape[0] if vector.shape else 1
        aligned = name.startswith(("vloada_", "vstorea_"))
        stride = 4 if aligned and lanes == 3 else lanes
        offset, array = arguments[-2:]
        self.lines.append(f"{offset} = {offset} % {element.count // stride}u;")
        start = f"{offset} * {stride}u"
        items = [f"{array}[{start}]"]
        items += [f"{array}[{start} + {i}u]" for i in range(1, lanes)]
        if store:
            kind = Type(element.scalar, vector.shape)
            result = self.dialect.construct(kind, items) if vector.shape else items[0]
            self.mutated = (kind, result)
        else:
            # The array initializer holds the first input. Copy it to the selected offset.
            self.lines.append(f"{items[0]} = {array}[0];")
            for item in items[1:]:
                self.lines.append(f"{item} = {self.value(element.element)};")

    def body(
        self,
        name: str,
        signature: Signature,
        baseline: bool = False,
        *,
        atomic_result: str = "",
        address_query: bool = False,
        keep_high_word: bool = False,
        webgl_draw: bool = False,
        keep_webgl_arguments: bool = False,
        array_shape: tuple[int, ...] = (),
        check_bit_result: bool = False,
        vector_mask: bool = False,
        paired_stores=None,
    ) -> tuple[list[str], Type]:
        """Statements that exercise ``name``, and the element type of the output buffer."""
        dialect = self.dialect
        arguments, output = self._arguments(signature, array_result=bool(array_shape))
        if keep_webgl_arguments:
            webgl_draw = False
        if webgl_draw and name.endswith("Offset"):
            if not signature.params or signature.params[-1] != Param(
                Type("int", (2,)), "const"
            ):
                raise ProbeError("expected a constant two-component texel offset")
            # A dropped offset must affect the WebGL fragment readback.
            arguments[-1] = dialect.construct(signature.params[-1].type, ["1", "-1"])
        if webgl_draw and name in {"dFdx", "dFdy", "fwidth"}:
            if signature.params != (Param(Type("float", (3,))),):
                raise ProbeError("expected a vec3 derivative input")
            # A derivative of a uniform alone is always zero. Give each pixel
            # a different position on a plane with two independent slopes.
            from .webgl_vectors import gradient

            arguments[0] = gradient(arguments[0])
        if (
            name.startswith(("vload", "vstore"))
            and len(signature.params) >= 2
            and signature.params[-1].direction == "elements"
        ):
            self._vector_memory(name, signature, arguments)
        atomic = output is not None and signature.atomic
        dimensions = self.receiver is not None and name == "GetDimensions"
        exchange = (
            _EXCHANGE_RESULTS.get(name)
            if self.receiver is not None
            and self.receiver.owner == "RWByteAddressBuffer"
            else None
        )
        if self.receiver:
            name = self.receiver.call(name)
        result = signature.result
        if name == "getStringHash" and signature.params == (Param(STRING, "const"),):
            # Slang folds the hash at compile time. The empty literal hashes
            # to zero, which would also pass for a dropped call.
            arguments = ['"CrossGL"']
        assigned = dialect.assignment(name, result, arguments)
        # A CrossGL assignment computes the operation itself. Keep it out of the
        # baseline, unlike native setup such as an OpenCL pipe reservation.
        if assigned and (not baseline or dialect.language != "crossgl"):
            self.lines += assigned[0]
        call = assigned[1] if assigned else dialect.call(name, arguments)
        if paired_stores:
            output, stores = paired_stores(
                dialect, arguments, signature, call, baseline
            )
            return self.lines + stores, output
        if (
            name == "concat"
            and result == tuple_of("int", 2)
            and signature.params == (Param(tuple_of("int", 1)),) * 2
        ):
            # Read both members. The baseline reads the same two input
            # elements so its index addition is not credited to concat.
            if baseline:
                pair = [f"{arg}._0" for arg in arguments]
            else:
                self.lines.append(dialect.declare(result, "joined", call))
                pair = ["joined._0", "joined._1"]
            vector = Type("int", (2,))
            output, stores = self._stored(vector, dialect.construct(vector, pair))
            return self.lines + stores, output
        reading = dialect.call_reading(name, result.opaque) if result.opaque else None
        held = dialect.holding(result.opaque) if result.opaque else ""
        if address_query:
            setup, consume = ray_addresses.query(dialect.language, call)
            output, stores = self._kept(Type("bool"), consume)
            stores = setup + stores
        elif array_shape:
            output, stores = glam_arrays.stores(dialect.language, array_shape, call)
        elif name == ".col_mut" and result.opaque == "&mut Vec4":
            # Verify that changing the returned reference updates the original matrix.
            output, kept = self._updated(signature.params[0].type, arguments[0])
            stores = [f"let column = {call};", "*column = -*column;", *kept]
        elif output is None and reading:
            kind, read = reading
            output, stores = self._stored(kind, read.format(call))
        elif self.paired_output:
            # Keep both vec2s of GLSL.std.450 FrexpStruct and ModfStruct, or
            # both scalar results of the OpenCL math call. Read the local that
            # OpenCL passed by address after the call has written it.
            output = Type("float", (4 if result.shape else 2,))
            second = dialect.cast(result, arguments[-1].removeprefix("&"))
            stores = [
                dialect.declare(result, "r", call),
                dialect.store(dialect.construct(output, ["r", second])),
            ]
        elif output is None and held:
            output = Type("uint")
            stores = [f"{held} r = {call};", dialect.store(dialect.literal(output))]
        elif output is None and result == VOID and self.mutated:
            # A method that changes its receiver in place returns nothing, so the probe stores the receiver.
            kind, local = self.mutated
            output, kept = self._updated(kind, local)
            stores = [dialect.statement(call), *kept]
        elif (
            dimensions
            and result == VOID
            and 1 <= len(arguments) <= 4
            and all(param == Param(Type("uint"), "out") for param in signature.params)
        ):
            # GetDimensions returns its dimensions (and, for structured buffers, stride) through
            # out parameters. A constant store lets DXC drop the query and the resource it reads.
            width = len(arguments)
            output = Type("uint", (width,)) if width > 1 else Type("uint")
            value = dialect.construct(output, arguments) if width > 1 else arguments[0]
            stores = [dialect.statement(call), dialect.store(value)]
        elif (
            exchange
            and result == VOID
            and signature.params
            and signature.params[-1] == Param(Type(exchange), "out")
        ):
            # The original word is observable independently of the write. A failed
            # compare-exchange must return it even when the buffer is unchanged.
            output, previous = Type(exchange), arguments[-1]
            if exchange == "int64":
                # A scalar buffer store would narrow away the high word.
                output = Type("uint", (2,))
                previous = dialect.construct(
                    output,
                    [
                        dialect.cast(Type("uint"), previous),
                        dialect.cast(Type("uint"), f"({previous} >> 32)"),
                    ],
                )
            stores = [dialect.statement(call), dialect.store(previous)]
        elif name in {"InterlockedAddF16Emulated", "InterlockedAddF16x2"}:
            # The pointer update is a side effect. Observe the previous value separately,
            # including both lanes of the vector add.
            output, previous = self._stored(signature.params[-1].type, arguments[-1])
            stores = [dialect.statement(call), *previous]
        elif atomic_result:
            stores = opencl_atomics.stores(
                atomic_result, dialect.language, call, baseline, execution.THREADS
            )
            return self.lines + stores, output
        elif output is not None or result.opaque:
            # Atomic calls and slice stores update the output buffer directly. Drop any return value.
            dropped = output is not None and result != VOID
            stores = [dialect.discard(call) if dropped else dialect.statement(call)]
            if output is None:
                output = Type("uint")
                stores.append(dialect.store(dialect.literal(output)))
        elif check_bit_result:
            output, stores = self._bit_query(result, call)
        elif keep_high_word:
            output = Type("uint", (2,))
            pieces = [dialect.cast(Type("uint"), expr) for expr in ("r", "(r >> 32)")]
            stores = [
                dialect.declare(result, "r", call),
                dialect.store(dialect.construct(output, pieces)),
            ]
        else:
            output, stores = self._kept(result, call)
        if vector_mask:
            # Keep the same index arithmetic and bounds checks in the baseline.
            # Reading outp[i] back would add a bounds check of its own in Rust.
            if baseline:
                stores = [dialect.store("0")]
            # ES requires both operands of the index addition to be unsigned.
            suffix = "u" if dialect.language == "gles" else ""
            for index, axis in enumerate("yz"[: result.shape[0] - 1], 1):
                value = "0" if baseline else dialect.to_int(f"r.{axis}")
                stores.append(
                    f"outp[i + {index * execution.THREADS}{suffix}] = {value};"
                )
        elif baseline:
            keep = dialect.keep(atomic)
            stores = []
            if keep:
                for kind, local in self.conditions:
                    stores += dialect.retain(kind, local, keep)
                stores.append(keep)
        return self.lines + stores, output

    def _bit_query(self, kind: Type, call: str) -> tuple[Type, list[str]]:
        """Check the signedness of a bit query before assignment can convert its result."""
        dialect = self.dialect
        # CrossGL and GLSL return signed integers. The HLSL and Slang rows still
        # store unsigned words when their CrossGL probes exercise the same call.
        local = "r"
        if dialect.language == "crossgl" and kind.scalar == "uint":
            local = dialect.cast(kind.with_scalar("int"), local)
        # These pure queries can be repeated. Complementing a small positive count
        # sets its high bit, so a logical and an arithmetic shift disagree. On a
        # correct translation the two shifts cancel and every original bit survives.
        stored = dialect.type(kind)
        nested = f"{stored}((~{call}) >> 1)"
        assigned = f"{stored}((~{local}) >> 1)"
        return kind, [
            dialect.declare(kind, "r", call),
            dialect.store(f"r ^ ({nested} ^ {assigned})"),
        ]

    def _updated(self, kind: Type, local: str) -> tuple[Type, list[str]]:
        """Observe every component of a changed receiver, including those the method should preserve."""
        dialect = self.dialect
        if kind.scalar == "bool" and len(kind.shape) == 1:
            output = Type("int")
            values = [
                dialect.to_int(f"{local}.{axis}") for axis in "xyzw"[: kind.shape[0]]
            ]
        elif kind == Type("float", (4, 4)):
            output = Type("float", (4,))
            values = [dialect.part(local, i) for i in range(4)]
        else:
            return self._kept(kind, local)
        return output, [
            f"outp[i * {len(values)} + {i}] = {value};"
            for i, value in enumerate(values)
        ]

    def _kept(self, kind: Type, value: str) -> tuple[Type, list[str]]:
        """Statements that store ``value``, of type ``kind``, and the output buffer's element type: a boolean as an
        integer, from its first component, and any other value as :meth:`_stored` does.
        """
        if kind.scalar != "bool":
            return self._stored(kind, value)
        dialect = self.dialect
        flag = dialect.first("r") if kind.shape else "r"
        return Type("int"), [
            dialect.declare(kind, "r", value),
            dialect.store(dialect.to_int(flag)),
        ]

    def _stored(self, kind: Type, value: str) -> tuple[Type, list[str]]:
        """Statements that keep ``value``, of type ``kind``, in a local and store it, and the output buffer's element
        type: an array's first element, a matrix's first column or row, and a scalar the buffers cannot hold widened
        or narrowed.
        """
        dialect = self.dialect
        output, stored = kind, "r"
        if kind.count:
            output, stored = kind.element, "r[0]"
        if len(output.shape) == 2:
            columns, rows = output.shape
            output = Type(output.scalar, (columns if dialect.rows_first else rows,))
            stored = dialect.part(stored)
        if _storage(kind.scalar) != kind.scalar:
            output = output.with_scalar(_storage(kind.scalar))
            stored = dialect.cast(output, stored)
        return output, [
            dialect.declare(kind, "r", value),
            dialect.store(dialect.stored(output, stored)),
        ]


# glam's types of 3-vectors aligned to 16 bytes, which have no CrossGL type of their own.
_ALIGNED = frozenset({"Vec3A", "Mat3A"})


def _index_bound(signature: Signature, param: Param) -> int | None:
    """The number of values ``param`` may take when it is the index that a method of glam's vectors and matrices takes
    as a ``usize``, and ``None`` for another parameter.

    glam panics for a larger index, so a probe that passed any word would stop before it stored its result.
    """
    if param.type.scalar not in POINTER_SIZED or param.type.shape or param.type.opaque:
        return None
    receiver = signature.params[0].type
    if receiver.opaque in _ALIGNED:
        return 3
    return receiver.shape[-1] if receiver.shape and not receiver.count else None


def build(
    feature: Feature,
    language: str,
    *,
    baseline: bool = False,
    uniforms: bool = False,
    keep_webgl_arguments: bool = False,
    fragment_color: str = "",
    keep_high_word: bool = False,
) -> Probe:
    """The probe for ``feature`` in ``language``, a key of :data:`DIALECTS`: CrossGL (``crossgl``, or for WebGL
    ``crossgl-es``) for the output direction, the feature's own language for input and for lowering to SPIR-V.

    With ``uniforms``, the probe of a function or a method is uniform-shaped (:mod:`.uniform_probes`).
    Set ``keep_webgl_arguments`` for a projection that preserves the original arguments.
    The WebGL row passes ``fragment_color`` to make local results observable in a draw.
    The OpenCL row uses ``keep_high_word`` to observe the entire 64-bit result.
    """
    dialect = DIALECTS[language]
    if uniforms:
        if constructs.is_construct(feature) or feature.stage != uniform_probes.STAGE:
            raise ProbeError(
                f"a uniform-shaped probe is a {uniform_probes.STAGE} shader of a function or a method"
            )
        if language not in uniform_probes.DIALECTS:
            raise ProbeError(f"no uniform-shaped {language} probe yet")
        dialect = uniform_probes.DIALECTS[language]
    crossgl = dialect.language == "crossgl"
    if constructs.is_construct(feature):
        if baseline:
            raise ProbeError("language-level features have no baseline probe")
        source, entry, suffix = constructs.build(
            feature, dialect, fragment_color=fragment_color
        )
        return Probe(language, source, entry, suffix)
    if feature.language == "slang" and feature.target == "optix":
        if baseline:
            raise ProbeError("OptiX traversal needs an active ray")
        return Probe(
            language, optix.probe(feature, dialect), dialect.entry, dialect.suffix
        )
    # A counterpart stands in for a signature the probes cannot spell, but only in the CrossGL probe.
    if feature.signature is None and not (crossgl and feature.counterpart):
        raise ProbeError(feature.note or "the feature list gives no signature")
    if feature.stage not in (
        "compute",
        "fragment",
        *_STAGE_PROGRAMS,
        *RAYTRACING_STAGES,
    ):
        raise ProbeError(f"no {feature.stage}-stage probe yet")
    absent = dialect.absent(feature.stage)
    if absent:
        raise NoSpelling(absent)
    if feature.language == "rust" and feature.name in ROTATIONS:
        if crossgl and not feature.crossgl:
            raise NoSpelling("no CrossGL rotation expression")
        source, reads = rotation_kernel(feature, dialect, baseline)
        return Probe(language, source, dialect.entry, dialect.suffix, reads)
    # A probe variant can override the native spelling after feature discovery.
    # The execution-only counterpart is valid only for MAX's default call.
    if (
        crossgl
        and feature.language == "mojo"
        and feature.name == "s_waitcnt_barrier"
        and (feature.spelling or feature.signature != Signature(VOID, ()))
    ):
        raise NoSpelling("CrossGL cannot express explicit AMD wait counts")
    name = feature.crossgl if crossgl else feature.spelling or feature.name
    if feature.language == "opencl" and name == feature.name:
        from .opencl import special_kernel

        special = special_kernel(dialect, feature, baseline)
        if special is not None:
            source, reads = special
            return Probe(language, source, dialect.entry, dialect.suffix, reads)
    if not name:
        raise NoSpelling(
            "CrossGL has no spelling for this operation"
            + (f": {feature.note}" if feature.note else "")
        )
    if feature.language == "slang" and feature.name == "createDynamicObject":
        from . import slang_dynamic

        if (
            language not in ("crossgl", "slang")
            or name != slang_dynamic.CALL
            or feature.signature != slang_dynamic.SIGNATURE
        ):
            raise ProbeError("expected the Slang dynamic interface and typed payload")
        source = slang_dynamic.kernel(dialect, baseline)
        reads = ("int", f"-> {Type('int')!r}")
        return Probe(language, source, dialect.entry, dialect.suffix, reads)
    if feature.language == "rust" and feature.group == "byte_addressable_buffer":
        from . import rust_byte_buffers

        source = rust_byte_buffers.kernel(feature, dialect, baseline)
        reads = ("uint[]", f"-> {Type('uint')!r}")
        return Probe(language, source, dialect.entry, dialect.suffix, reads)
    # A method is called on an object of its type, which the feature's group names.
    receiver = (
        Receiver(feature.group, dialect, feature.spelling)
        if feature.category == "method"
        else None
    )
    if feature.language == "rust" and feature.stage == "compute" and receiver is None:
        from . import rust_scalars

        scalar = rust_scalars.kernel(feature, dialect, name, baseline)
        if scalar is not None:
            source, reads = scalar
            return Probe(language, source, dialect.entry, dialect.suffix, reads)
    interpolant = feature.name in _INTERPOLANTS and (
        "flat" if feature.name in _FLAT else "smooth"
    )
    if (
        lanes.glsl_collective(feature) or lanes.checked_group_barrier(feature)
    ) and dialect.language in {
        feature.language,
        "crossgl",
    }:
        source, reads = lanes.collective_kernel(
            feature, dialect, execution.THREADS, baseline
        )
        return Probe(language, source, dialect.entry, dialect.suffix, reads)
    if lanes.rust_group_barrier(feature) and dialect.language in {"rust", "crossgl"}:
        from . import rust_sync

        source, reads = rust_sync.kernel(feature.name, dialect, name, baseline)
        return Probe(language, source, dialect.entry, dialect.suffix, reads)
    builder = _Builder(
        dialect,
        receiver,
        interpolant or "",
        feature.stage in _PAYLOAD_STAGES,
        feature.stage == _TRACING_STAGE,
        feature.language in _TOWARD_ZERO,
        paired_output=(
            feature.group == "glsl-std-450"
            and feature.name in STRUCT_FORMS
            or not uniforms
            and language in ("opencl", "crossgl")
            and opencl_results.accepts(feature)
        ),
    )
    if feature.language == language == "gles":
        from . import gles_image_functions

        # ES requires a memory qualifier for RGBA32F. Match the direct
        # CrossGL image so a load or a store can exercise all four channels.
        if gles_image_functions.accepts(feature):
            access = gles_image_functions.access(feature.name)
            builder.uniforms.table = {
                **builder.uniforms.table,
                "image2D": Uniform(f"{access} image2D", "rgba32f"),
            }
    if (
        feature.language == "rust"
        and feature.stage == "compute"
        and feature.group == "image"
    ):
        from . import rust_images

        query = rust_images.kernel(feature, dialect, name, baseline)
        if query is not None:
            source, reads = query
            return Probe(language, source, dialect.entry, dialect.suffix, reads)
    signature = feature.signature
    if crossgl and feature.counterpart:
        signature = feature.counterpart
    paired = None
    if not uniforms:
        if language in ("rust", "crossgl") and glam_arrays.matrix_result(
            feature, execution.WORDS
        ):
            paired = glam_arrays.matrix_stores
        elif language in ("glsl", "gles", "crossgl") and extended_arithmetic.accepts(
            feature, building=True
        ):
            paired = extended_arithmetic.stores
        elif language in (feature.language, "crossgl") and float_results.accepts(
            feature, building=True
        ):
            paired = float_results.stores
        elif language in (feature.language, "crossgl") and atomic_results.accepts(
            feature, building=language == "glsl"
        ):
            paired = partial(atomic_results.stores, source=feature.language)
    body, output = builder.body(
        name,
        signature,
        baseline,
        keep_high_word=keep_high_word,
        webgl_draw=bool(fragment_color and feature.language == "webgl"),
        atomic_result=(
            opencl_atomics.result_store(feature)
            if not uniforms and language in ("opencl", "crossgl")
            else ""
        ),
        array_shape=(
            glam_arrays.dimensions(signature.result, execution.WORDS)
            if feature.language == "rust" and dialect.language in {"rust", "crossgl"}
            else ()
        ),
        keep_webgl_arguments=keep_webgl_arguments,
        address_query=(
            dialect.language in {"rust", "crossgl"}
            and ray_addresses.synthetic_address(feature)
        ),
        check_bit_result=(
            not uniforms
            and not baseline
            and feature.stage == "compute"
            and feature.category == "function"
            and feature.name in _BIT_QUERIES.get(feature.language, ())
            and language in (feature.language, "crossgl")
        ),
        vector_mask=not uniforms
        and language in (feature.language, "crossgl")
        and float_predicates.vector_mask(feature),
        paired_stores=paired,
    )
    buffers = [
        (dialect.type(Type(scalar)), _BUFFERS[scalar])
        for scalar in ("float", "int", "uint")
        if scalar in builder.offsets
    ]
    # The conformance harness binds an input buffer at slot 0 and the output at slot 1, so a compute probe whose
    # call reads no argument still declares an input, unread, for :mod:`.execution` to run it.
    if (
        not buffers
        and feature.stage == "compute"
        and execution.reserves_input_slot(feature.language)
    ):
        buffers.append((dialect.type(Type("float")), _BUFFERS["float"]))
    atomic = signature.atomic
    buffers.append((dialect.buffer_element(output, atomic), "outp"))
    declarations = builder.declarations
    extra = {"prelude": dialect.enable(feature.extension)} if feature.extension else {}
    if (
        language == "slang"
        and feature.stage == "compute"
        and not builder.offsets
        and not declarations
    ):
        # slangc assigns implicit slots before removing unused buffers. A translation
        # that drops the unread input earlier must still put the output at slot 1.
        extra["vk_bindings"] = True
    if dialect.language == "rust" and feature.target == SLICE_COPY:
        # The fixed storage extent lets rust-gpu retain the destination array type.
        count = next(
            (p.type.count for p in signature.params if p.direction == "slice output"), 0
        )
        if not count:
            raise ProbeError(
                "the Rust slice copy profile requires a fixed output extent"
            )
        extra["output_count"] = count
    if fragment_color:
        extra["fragment_color"] = fragment_color
    if builder.word_references:
        extra["word_references"] = builder.word_references
    if crossgl and builder.pointers and feature.language == "slang":
        extra["device_pointers"] = True
    if crossgl and feature.language in _STRUCTURED and output.shape == (3,):
        extra["layouts"] = {"outp": _STRUCTURED[feature.language]}
    if feature.stage == "fragment":
        source = dialect.fragment(
            buffers, body, declarations=declarations, inputs=builder.inputs, **extra
        )
        return Probe(
            language, source, dialect.entry, dialect.fragment_suffix or dialect.suffix
        )
    if feature.stage in _STAGE_PROGRAMS:
        program = getattr(dialect, _STAGE_PROGRAMS[feature.stage])
        if receiver and receiver.parameter:
            source = program(
                buffers, body, declarations=declarations, parameter=receiver.parameter
            )
        else:
            source = program(buffers, body, declarations=declarations)
        suffix = dialect.geometry_suffix if feature.stage == "geometry" else ""
        return Probe(language, source, dialect.entry, suffix or dialect.suffix)
    if feature.stage in RAYTRACING_STAGES:
        source = dialect.raytracing(
            feature.stage,
            buffers,
            body,
            declarations=declarations,
            traced=builder.traced,
            forwards_payload=(
                feature.language == language == "hlsl"
                and feature.name == "CallShader"
                and feature.stage == "closest-hit"
            ),
        )
        return Probe(language, source, dialect.entry, dialect.suffix)
    if feature.language == "mojo" and feature.name in {
        "named_barrier",
        "named_barrier_arrive",
    }:
        # All participants must reach this barrier, even for a void probe.
        extra["lanes"] = execution.THREADS
    elif lanes.cooperative(feature):
        extra["lanes"] = execution.THREADS
        if lanes.divergent(feature):
            body = dialect.active(body, lanes.SKIPPED)
    source = dialect.kernel(buffers, body, declarations=declarations, **extra)
    reads = (*builder.reads, f"-> {'atomic ' if atomic else ''}{output!r}")
    return Probe(language, source, dialect.entry, dialect.suffix, reads)
