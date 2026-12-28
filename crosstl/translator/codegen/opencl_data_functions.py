"""OpenCL C integer concatenation, vector shuffles and storage lane counts."""

from .. import ast as A
from ..semantics.hub_types import type_from_name
from ..semantics.opencl_intrinsics import DATA_FUNCTIONS
from .opencl_refusals import refuse
from .opencl_types import INT, value


def _vec_step(gen, operand):
    """An unevaluated expression or type. A three-vector has four storage lanes."""
    shape = None
    if isinstance(operand, A.IdentifierNode) and gen.lookup(operand.name) is None:
        shape = type_from_name(operand.name)
    if shape is None:
        _, t = gen.expression(operand)
        shape = t.value if t.is_value else None
    if shape is None or shape.kind == "b":
        refuse("function: vec_step takes a numeric scalar or vector")
    return str(4 if shape.lanes == 3 else shape.lanes), INT


def _upsample(high, low):
    """The upper word supplies the sign, the lower word is always unsigned."""
    if (
        not high.is_integer
        or high.value.bits not in (8, 16, 32)
        or low != value("u", high.value.bits, high.lanes)
    ):
        refuse(
            "function: upsample takes equal-width integers with an unsigned low word"
        )
    return value(high.value.kind, high.value.bits * 2, high.lanes)


def _shuffle(name, types):
    src, mask = types[0], types[-1]
    if (
        src.lanes not in (2, 4)
        or src.is_bool
        or any(t != src for t in types[1:-1])
        or mask.lanes not in (2, 4)
        or mask != value("u", src.value.bits, mask.lanes)
    ):
        refuse(
            f"function: {name} takes matching numeric vectors and an unsigned mask "
            "with the same element width, each with two or four lanes"
        )
    return src.with_lanes(mask.lanes)


def lower_data_call(gen, name, arguments):
    expected = DATA_FUNCTIONS[name]
    if len(arguments) != expected:
        refuse(f"function: {name} takes {expected} arguments, not {len(arguments)}")
    if name == "vec_step":
        return _vec_step(gen, arguments[0])
    texts, types = zip(*(gen.expression(arg) for arg in arguments))
    result = _upsample(*types) if name == "upsample" else _shuffle(name, types)
    return f"{name}({', '.join(texts)})", result
