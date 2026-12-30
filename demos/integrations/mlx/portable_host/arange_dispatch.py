"""Dispatch lazily translated ``arange`` kernels.

The native host passes ``start`` and ``step`` as one-element constants of the
output type and ``out`` as one element per invocation, in a launch of at most
65535 one-thread groups. The output carries a trailing guard and the readback
is decoded exactly into MLX's storage.
"""

import ctypes
import hashlib

from crosstl.project import build_native_loader_dispatch_request, pack_uniform_block
from demos.integrations.mlx.portable_host.arange_packages import signature
from demos.integrations.mlx.portable_host.element_storage import (
    CTYPES,
    GUARD_COUNT,
    buffer_words,
    guard_words,
    packet,
    supplied_buffers,
    unpack,
)
from demos.integrations.mlx.portable_host.elementwise_dispatch import bind
from demos.integrations.mlx.portable_host.gather_dispatch import execute
from demos.integrations.mlx.portable_host.trace_records import write_trace

# backend.cpp refuses an arange of more than 65535 elements.
MAX_VECTOR = 65535
SCALARS = ("start", "step")
OUTPUT = "out"


def operand_types(entry):
    """Every source parameter's element type; all three are the output type."""
    dtype = signature(entry)
    return {name: dtype for name in (*SCALARS, OUTPUT)}


def validate(entry, buffers, threads, execution):
    """Check one launch: two scalar constants and one element per invocation."""
    dtype = signature(entry)
    if type(threads) is not int or not 0 < threads <= MAX_VECTOR:
        raise ValueError("Arange size exceeds the host contract")
    if set(buffers) != {*SCALARS, OUTPUT}:
        raise ValueError("Arange buffers do not match their kernel")
    size = ctypes.sizeof(CTYPES[dtype])
    for name, buffer in buffers.items():
        if (
            buffer.dtype != dtype.encode("ascii")
            or not buffer.data
            or buffer.data % size
            or buffer.count != (threads if name == OUTPUT else 1)
            or buffer.output != int(name == OUTPUT)
        ):
            raise ValueError(
                "Arange buffer type, extent, alignment or direction differs"
            )
    if execution != {"workgroupCount": [threads, 1, 1], "workgroupSize": [1, 1, 1]}:
        raise ValueError("Arange launch does not match its output")
    return {"dtype": dtype}


def packed_constants(target, entry, bindings, dtype, values):
    """The start and step blocks that GLSL reads as bytes of one uvec4 each.

    A widened scalar remains on the ordinary reflected binding path. In a
    packed block, the low bits hold the original storage, even for half.
    """
    blocks = [
        b
        for b in bindings
        if b.get("kind") == "constant-buffer"
        and b["scalarLayout"].get("payloadEncoding") == "uint32-le-words"
    ]
    if not blocks:
        return {}
    if (
        target != "opengl"
        or dtype not in ("uint8", "uint16", "int8", "int16", "float16")
        or len(blocks) != len(SCALARS)
    ):
        raise ValueError("Unexpected packed arange constants")
    result = {}
    mask = (1 << (8 * ctypes.sizeof(CTYPES[dtype]))) - 1
    for slot, name in enumerate(SCALARS):
        physical = f"{entry}_{name}_Args"
        match = next((b for b in blocks if b["name"] == physical), None)
        if (
            match is None
            or sum(b["name"] == physical for b in bindings) != 1
            or match.get("access") != "read"
            or match.get("namespace") != "uniform-buffer"
            or match.get("coordinates") != {"set": 0, "binding": slot}
        ):
            raise ValueError(f"Arange binding differs for {name}")
        layout = match["scalarLayout"]
        members = layout.get("blockMembers", [])
        if (
            layout.get("storageLayout") != "std140"
            or layout.get("blockSizeBytes") != 16
            or len(members) != 1
            or members[0].get("offsetBytes") != 0
            or members[0].get("physicalType") != "uvec4"
            or members[0].get("elementType") != "uint32"
            or members[0].get("vectorWidth") != 4
            or members[0].get("arrayLength") != 1
        ):
            raise ValueError(f"Arange block differs for {name}")
        (value,) = values[name]
        if type(value) is not int or CTYPES[dtype](value).value != value:
            raise ValueError(f"Arange storage differs for {name}")
        words = pack_uniform_block(
            layout, {members[0]["name"]: [[value & mask, 0, 0, 0]]}
        )
        result[physical] = (name, {"dtype": "uint32", "shape": [4], "values": words})
    return result


def dispatch(host, entry, buffers, count, threads, launch):
    from demos.integrations.mlx.portable_host.runtime import DISPATCH_VERSION

    if host.aranges is None or launch is None or not buffers or count != 3:
        raise ValueError(
            "Arange dispatch requires complete buffers, pinned sources and launch "
            "geometry"
        )
    supplied = supplied_buffers(buffers, count, "Arange")
    execution = launch.execution()
    metadata = validate(entry, supplied, threads, execution)
    dtype, target = metadata["dtype"], host.target
    values = {name: buffer_words(supplied[name], dtype) for name in SCALARS}
    # A fresh output is filled with guards, so the readback is never stale.
    initial = guard_words(dtype, threads)
    tail = guard_words(dtype)
    uploads = {
        **{name: packet(dtype, target, words) for name, words in values.items()},
        OUTPUT: packet(dtype, target, initial + tail),
    }
    descriptor, directory = host.aranges.get(entry)
    packed = packed_constants(target, entry, descriptor["bindings"], dtype, values)
    # Leave every other reflected parameter, including out, on the
    # elementwise path with the same storage and extent checks.
    regular = descriptor
    if packed:
        regular = dict(
            descriptor,
            bindings=[b for b in descriptor["bindings"] if b["name"] not in packed],
        )
        supplied = {OUTPUT: supplied[OUTPUT]}
    inputs, outputs, observed, matched = bind(
        entry, regular, supplied, uploads, OUTPUT, operand_types(entry)
    )
    for physical, (_, data) in packed.items():
        inputs[physical] = data
        observed.append(physical)
    request = build_native_loader_dispatch_request(
        descriptor,
        directory,
        inputs,
        outputs,
        execution,
        expected_target=target,
        observe_inputs=tuple(observed),
    )
    result = execute(host, request)
    binding = matched[OUTPUT]
    if result.status != "ok" or set(result.outputs) != {binding}:
        raise RuntimeError("Native arange kernel did not return its output")
    returned, expected = result.outputs[binding], outputs[binding]
    if any(
        returned.get(key) != expected.get(key) for key in ("dtype", "encoding", "shape")
    ):
        raise RuntimeError("Native arange output layout differs")
    words = returned.get("values")
    if not isinstance(words, list):
        raise RuntimeError("Native arange output extent differs")
    words = unpack(dtype, target, words)
    if len(words) != threads + GUARD_COUNT:
        raise RuntimeError("Native arange output extent differs")
    if words[threads:] != tail:
        raise RuntimeError("Native arange kernel changed its output guard")
    words = words[:threads]
    payload = bytes((CTYPES[dtype] * threads)(*words))
    write_trace(
        host,
        {
            "entry": entry,
            "target": target,
            "threads": threads,
            **execution,
            "dispatchVersion": DISPATCH_VERSION,
            "artifact": descriptor["artifact"],
            "packageRoot": str(directory),
            "details": result.details,
            "arangeMetadata": metadata,
            "inputs": inputs,
            "operandValues": values,
            "initialValues": initial,
            "outputValues": words,
            "outputHash": hashlib.sha256(payload).hexdigest(),
        },
    )
    ctypes.memmove(supplied[OUTPUT].data, payload, len(payload))
    host.dispatch_count += 1
