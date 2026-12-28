"""The OpenCL C dialect used by the native probes of both directions."""

from __future__ import annotations

import re

from .dialect import Buffer, Dialect, Handle, ProbeError
from .model import OPENCL_ATOMICS as ATOMIC_TYPES
from .model import OPENCL_ENUMERATIONS as ENUMERATIONS
from .model import (
    OPENCL_EVENT_FUNCTIONS,
    OPENCL_FENCE_ARGUMENTS,
    OPENCL_PIPE_FUNCTIONS,
    OPENCL_POINTER_FUNCTIONS,
    STRING,
    VOID,
    Feature,
    Param,
    Signature,
    Type,
)
from .opencl_enqueue import ENQUEUE_SIGNATURES, enqueue_kernel

# An event_t is zero when no copy made it. Device enqueue has its own
# probes with explicit event ownership and child blocks.
_HANDLES = {"event_t": "0"}
# A pointer into one named address space, a generic pointer, and a constant array, as the header spells them.
_SPACE_POINTER = re.compile(r"(?:const )?(__local|__global) (\w+) ?\*")
_POINTER = re.compile(r"(?:const )?(\w+) ?\*")
_ARRAY = re.compile(r"const (\w+)\[(\d+)\]")


class OpenCL(Dialect):
    """An OpenCL C kernel: buffers are ``__global`` pointer arguments and ``get_global_id`` gives the invocation's
    index. OpenCL C has C's casts and vector literals rather than constructors, and no references, so an out argument
    is the address of a private local."""

    language = "opencl"
    suffix = ".cl"
    entry = "probe"
    wide_integers = True
    narrow_scalars = True
    byte_scalars = True
    _SCALARS = {
        "int8": "char",
        "uint8": "uchar",
        "int16": "short",
        "uint16": "ushort",
        "int64": "long",
        "uint64": "ulong",
    }
    _HALF = re.compile(r"\bhalf\d*\b")
    _FP16 = "#pragma OPENCL EXTENSION cl_khr_fp16 : enable"
    # An image is a kernel argument, declared with its access qualifier.
    _IMAGE = re.compile(r"(?:read_only|write_only|read_write) image")
    # A sampler every image read accepts: integer and floating-point coordinates, and integer image formats.
    _SAMPLER = (
        "CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST"
    )
    # printf's format is the one string a built-in takes; it converts the float a probe passes as its variable
    # arguments.
    string = "__constant char*"
    _FORMAT = '"%f\\n"'

    def type(self, kind: Type) -> str:
        if kind.opaque in ENUMERATIONS:
            return kind.opaque
        if kind.opaque in ATOMIC_TYPES:
            return kind.opaque
        return super().type(kind)

    def uniform(self, spelling: str, name: str, binding: int, qualifier: str) -> str:
        if spelling == "sampler_t":
            return f"__constant sampler_t {name} = {self._SAMPLER};"
        return f"{spelling} {name};"

    def scalar(self, scalar: str) -> str:
        return self._SCALARS.get(scalar, scalar)

    def vector(self, scalar: str, size: int) -> str:
        if scalar == "bool":
            raise ProbeError("OpenCL C has no bool vectors")
        return f"{self.scalar(scalar)}{size}"

    def matrix(self, scalar: str, columns: int, rows: int) -> str:
        raise ProbeError("OpenCL C has no matrix types")

    def literal(self, kind: Type) -> str:
        if kind.opaque in ENUMERATIONS:
            return ENUMERATIONS[kind.opaque]
        if kind == STRING:
            return self._FORMAT
        if kind.scalar == "float" and not kind.shape:
            return "0.0f"
        return super().literal(kind)

    def call(self, name: str, arguments: list[str]) -> str:
        if name == "atomic_work_item_fence" and len(arguments) == 3:
            arguments = list(OPENCL_FENCE_ARGUMENTS)
        return super().call(name, arguments)

    def constant(self, kind: Type) -> str:
        if kind.opaque in ENUMERATIONS:
            return ENUMERATIONS[kind.opaque]
        return super().constant(kind)

    def construct(self, kind: Type, parts: list[str]) -> str:
        return f"({self.type(kind)})({', '.join(parts)})"

    def cast(self, kind: Type, value: str) -> str:
        # A C cast converts a scalar; OpenCL C converts a vector only through convert_<type>.
        if kind.shape:
            return f"convert_{self.type(kind)}({value})"
        return f"({self.type(kind)}){value}"

    def positive(self, value: str) -> str:
        return f"({value} > 0.0f)"

    def declare_elements(self, kind: Type, name: str, value: str) -> str:
        declaration = super().declare_elements(kind, name, value)
        # The catalog uses up to half4, requiring 8-byte alignment for the aligned overloads.
        if kind.scalar == "half":
            return "__attribute__((aligned(8))) " + declaration
        return declaration

    def out_argument(self, name: str) -> str:
        return f"&{name}"

    def address(self, name: str) -> str:
        return f"&{name}"

    def inout_argument(self) -> str:
        return "&outp[i]"

    def workgroup(self, kind: Type, name: str) -> str:
        count = f"[{kind.count}]" if kind.count else ""
        return f"__local {self.type(kind.element)} {name}{count};"

    def holding(self, opaque: str) -> str:
        return opaque if opaque in _HANDLES else ""

    def reading(self, opaque: str) -> tuple[Type, str] | None:
        # An enumeration is an unsigned integer: get_fence returns the cl_mem_fence_flags of a pointer.
        if opaque in ENUMERATIONS:
            return Type("uint"), "(uint){}"
        # A pointer to_global, to_local or to_private returns is read as whether it is null: the probe's pointer is
        # to a private local, so only to_private returns it.
        if opaque.endswith("*"):
            return Type("uint"), "(uint)({} != 0)"
        return None

    def handle(self, kind: Type, name: str) -> Handle | None:
        """A handle the built-in that makes it returns; an image the kernel takes; a ``__local`` pointer
        to a work-group array, or a ``__global`` one into the output buffer; a generic pointer to a handle; and a
        constant array of ones."""
        spelling = kind.opaque
        if kind.scalar or not spelling:
            return None
        if spelling in _HANDLES:
            return Handle(name, (f"{spelling} {name} = {_HANDLES[spelling]};",))
        if self._IMAGE.match(spelling):
            return Handle(name, declarations=(f"{spelling} {name};",))
        space = _SPACE_POINTER.fullmatch(spelling)
        if space and space.group(1) == "__local":
            return Handle(name, declarations=(f"__local {space.group(2)} {name}[1];",))
        if space:
            return Handle(f"({spelling})outp")
        pointer = _POINTER.fullmatch(spelling)
        if pointer and pointer.group(1) == "void":
            return Handle("outp")
        if pointer and pointer.group(1) in _HANDLES:
            pointee = pointer.group(1)
            return Handle(f"&{name}", (f"{pointee} {name} = {_HANDLES[pointee]};",))
        array = _ARRAY.fullmatch(spelling)
        if array:
            element, count = array.group(1), int(array.group(2))
            ones = ", ".join(["1"] * count)
            return Handle(name, (f"{element} {name}[{count}] = {{{ones}}};",))
        return None

    def kernel(self, buffers: list[Buffer], body: list[str], **parts) -> str:
        # OpenCL C declares a __local variable in the kernel's own scope, not at program scope.
        declarations = list(parts.get("declarations", ()))
        shared = [line for line in declarations if line.startswith("__local ")]
        images = [line for line in declarations if self._IMAGE.match(line)]
        read_only = parts.get("read_only", ())
        params = [
            (
                f"__global const {kind}* restrict {name}"
                if name in read_only
                else f"__global {kind}* {name}"
            )
            for kind, name in buffers
        ]
        params += [line.rstrip(";") for line in images]
        params += parts.get("params", ())
        size = parts.get("lanes", 1)
        group = f"__attribute__((reqd_work_group_size({size}, 1, 1)))"
        lines = [
            *parts.get("prelude", ()),
            *(line for line in declarations if line not in shared + images),
            f"__kernel {group} void probe({', '.join(params)}) {{",
            "    uint i = get_global_id(0);",
        ]
        lines += [f"    {line}" for line in [*shared, *body]]
        source = "\n".join(lines + ["}"]) + "\n"
        if self._HALF.search(source) and self._FP16 not in source:
            source = f"{self._FP16}\n{source}"
        return source


def special_kernel(dialect: Dialect, feature: Feature, baseline: bool):
    """Build probes needing addressable storage or an explicit event or reservation lifetime."""
    if feature.stage != "compute" or dialect.language not in {"opencl", "crossgl"}:
        return None
    name = feature.name
    if name in ENQUEUE_SIGNATURES:
        kernel = enqueue_kernel
    elif name in OPENCL_PIPE_FUNCTIONS:
        kernel = pipe_kernel
    elif name in OPENCL_EVENT_FUNCTIONS:
        kernel = event_kernel
    elif name in OPENCL_POINTER_FUNCTIONS:
        kernel = pointer_kernel
    else:
        return None
    return kernel(dialect, name, feature.signature, baseline)


def pointer_kernel(dialect: Dialect, name: str, signature: Signature, baseline: bool):
    """Use a live pointer of the requested space, with one input and one output per invocation."""
    before = []
    shared = []
    scalar = result = "int"
    source = "iin"
    expression = "iin[i]"
    if name == "prefetch":
        expected = Signature(
            VOID, (Param(Type.other("const __global float *")), Param(Type("uint64")))
        )
        scalar = result = "float"
        source, expression = "fin", "fin[i]"
        if not baseline:
            before.append("prefetch(&fin[i], 1u);")
    elif name == "get_fence":
        expected = Signature(
            Type("uint", opaque="cl_mem_fence_flags"),
            (Param(Type.other("const void *")),),
        )
        result = "uint"
        expression = "0u" if baseline else "get_fence(&iin[i])"
    else:
        space = name.removeprefix("to_")
        expected = Signature(
            Type.other(f"__{space} int *"), (Param(Type("int"), "out"),)
        )
        if space == "local":
            # Each workgroup contains one invocation, which writes its own element.
            shared = [
                (
                    "__local int cache[1];"
                    if dialect.language == "opencl"
                    else "shared int cache[1];"
                )
            ]
            before.append("cache[0] = iin[i];")
            expression = "cache[0]"
        elif space == "private":
            before.append("int item = iin[i];")
            expression = "item"
        if not baseline:
            expression = f"{name}(&{expression})[0]"
    if signature != expected:
        raise ProbeError(f"no bounded probe for this {name} overload")
    body = [*before, f"outp[i] = {expression};"]
    inputs = [(scalar, source), (result, "outp")]
    kernel = dialect.kernel(inputs, body, declarations=shared)
    return kernel, (scalar, f"-> {Type(result)!r}")


def event_kernel(dialect: Dialect, name: str, signature: Signature, baseline: bool):
    """Each work-group owns its scratch space. Access at most four words past the invocation ID."""
    event = Type.other("event_t")
    strided = name == "async_work_group_strided_copy"
    wait = name == "wait_group_events"
    if wait:
        expected = Signature(
            Type.other("void"), (Param(Type("int")), Param(Type.other("event_t *")))
        )
    else:
        size = Param(Type("uint64"))
        expected = Signature(
            event,
            (
                Param(Type.other("__local float *")),
                Param(Type.other("const __global float *")),
                size,
                *((size,) if strided else ()),
                Param(event),
            ),
        )
    if signature != expected:
        raise ProbeError(f"no bounded event probe for this {name} overload")

    stride = 2 if strided else 1
    body = []
    if baseline:
        body = [f"tile[{j}] = fin[i + {j*stride}u];" for j in range(3)]
    else:
        if wait:
            # Associate two disjoint transfers with a single event. The wait must observe both.
            body = [
                "event_t first = async_work_group_copy(tile, &fin[i], 2u, 0);",
                "event_t done = async_work_group_copy(&tile[2], &fin[i + 2u], 1u, first);",
            ]
        else:
            step = "2u, " if strided else ""
            body = [f"event_t done = {name}(tile, &fin[i], 3u, {step}0);"]
        body.append("wait_group_events(1, &done);")
    body.append("outp[i] = tile[0] + tile[1] * 2.0f + tile[2] * 4.0f;")
    space = "__local" if dialect.language == "opencl" else "shared"
    kernel = dialect.kernel(
        [("float", "fin"), ("float", "outp")],
        body,
        declarations=[f"{space} float tile[3];"],
    )
    return kernel, ("float", f"-> {Type('float')!r}")


def pipe_kernel(dialect: Dialect, name: str, signature: Signature, baseline: bool):
    """Move one int per successful reservation and commit at its original scope.

    A one-item work-group lets every member of each collective execute the same
    reservation and commit, and gives the only lane exclusive use of index zero.
    """
    calls = OPENCL_PIPE_FUNCTIONS[name]
    read = "write_pipe" not in calls
    mode = "read" if read else "write"
    packet = Type("int")
    reservation = Type.other("reserve_id_t")
    pipe = Param(Type.other(f"{mode}_only pipe int"))
    query = name.startswith("get_pipe_")
    valid = name == "is_valid_reserve_id"
    if query:
        expected = Signature(Type("uint"), (pipe,))
    elif valid:
        expected = Signature(Type("bool"), (Param(reservation),))
    elif len(calls) == 1:
        expected = Signature(
            packet, (pipe, Param(packet, "out" if read else "address"))
        )
    elif "reserve_" in name:
        expected = Signature(reservation, (pipe, Param(Type("uint"))))
    else:
        expected = Signature(VOID, (pipe, Param(reservation)))
    if signature != expected:
        raise ProbeError(f"no bounded pipe probe for this {name} overload")

    arg, rid = ("a0_pipe", "a0") if valid else ("a0", "a1")
    scalar = "uint" if query else "int"
    body = []
    if query:
        result = "i" if baseline else f"{name}({arg})"
    else:
        body = ["int item = iin[i];", "int status = -1;"]
        if not baseline:
            if len(calls) == 1:
                body.append(f"status = {name}({arg}, &item);")
            else:
                reserve, check, move, commit = calls
                body += [
                    f"reserve_id_t {rid} = {reserve}({arg}, 1u);",
                    f"if ({check}({rid})) {{",
                    f"    status = {move}({arg}, {rid}, 0u, &item);",
                    f"    {commit}({arg}, {rid});",
                    "}",
                ]
        result = "item" if baseline else "status == 0 ? item : status"
    body.append(f"outp[i] = {result};")
    buffers = [] if query else [("int", "iin")]
    buffers.append((scalar, "outp"))
    if dialect.language == "opencl":
        kernel = dialect.kernel(buffers, body, params=[f"{mode}_only pipe int {arg}"])
    else:
        params = [
            f"@group(0) @binding({slot}) var<storage, read_write> {buffer}: array<{kind}>"
            for slot, (kind, buffer) in enumerate(buffers)
        ]
        params.append(f"opencl_{mode}_pipe<int> {arg}")
        lines = [
            "@compute @workgroup_size(1, 1, 1)",
            f"fn {dialect.entry}({', '.join(params)}) {{",
            "    uint i = gl_GlobalInvocationID.x;",
            *(f"    {line}" for line in body),
            "}",
        ]
        kernel = "\n".join(lines) + "\n"
    inputs = () if query else ("int",)
    return kernel, (*inputs, f"-> {Type(scalar)!r}")
