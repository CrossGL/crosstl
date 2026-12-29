"""Scalar defaults for host-writable CUDA and HIP constant memory.

A shader translated on its own retains static initialization. Project artifacts
have a binding manifest as well as the shader, so their host can initialize the
original constant slot or supply a replacement. Capture the imported declaration
after the shared source cache and before lowering a uniform to a program constant.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar

from .. import ast as A
from ..codegen.scalar_constant_folding import round_to_binary32

TARGETS = ("directx", "metal", "opengl", "vulkan", "wgsl")
_records = ContextVar("constant_memory_defaults", default=None)


@contextmanager
def recording_defaults():
    """Collect host inputs for this project's translation only."""
    records = []
    token = _records.set(records)
    try:
        yield records
    finally:
        _records.reset(token)


def _literal(variable):
    expr = variable.initial_value
    negative = isinstance(expr, A.UnaryOpNode) and expr.operator == "-"
    if negative:
        expr = expr.operand
    if not isinstance(expr, A.LiteralNode) or type(expr.value) not in (int, float):
        return None
    value = -expr.value if negative else expr.value
    name = getattr(variable.var_type, "name", None)
    if name == "f32" and (type(value) is float or abs(value) <= 2**53):
        value = round_to_binary32(float(value))
        if math.isfinite(value):
            return "float32", value
    if type(value) is int:
        if name == "u32" and 0 <= value < 2**32:
            return "uint32", value
        if name == "i32" and -(2**31) <= value < 2**31:
            return "int32", value
    return None


def keep_host_bindings(program, source, target):
    """Keep an imported scalar's resource slot and carry its literal to the host."""
    records = _records.get()
    if records is None or source not in {"cuda", "hip"} or target not in TARGETS:
        return
    for var in program.global_variables or []:
        if not (
            getattr(var, "is_var_address_space", False)
            and var.qualifiers == ["uniform"]
        ):
            continue
        initial = _literal(var)
        if initial is None:
            continue
        slots = {
            attr.name: attr.arguments[0].value
            for attr in var.attributes
            if len(attr.arguments) == 1 and isinstance(attr.arguments[0], A.LiteralNode)
        }
        if slots.get("group") != 0 or type(slots.get("binding")) is not int:
            continue
        dtype, value = initial
        records.append(
            {
                "name": var.name,
                "set": 0,
                "binding": slots["binding"],
                "dtype": dtype,
                "value": value,
            }
        )
        var.initial_value = None


def record_block_name(variable, block):
    """Keep the name allocated by the constant-block pass after a collision."""
    if block.name != f"{variable.name}_block":
        for record in _records.get() or ():
            if record["name"] == variable.name:
                record["blockName"] = block.name
                break
