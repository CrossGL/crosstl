"""Explicit CrossGL conversion modes native OpenCL C can implement without a helper.

The hub resolves int and uint results before emission. Wider integral results and directed
floating-point results need their own destination precision. An intervening cast can lose
both the high bits and the information needed to round in the requested direction.
"""

import re

from .opencl_refusals import refuse
from .opencl_types import spell, value

# The scalar destination in the intrinsic follows the lanes of its input.
_DESTINATIONS = {
    "long": value("i", 64),
    "ulong": value("u", 64),
    "half": value("f", 16),
    "float": value("f", 32),
    "double": value("f", 64),
}
CONVERSION_PREFIXES = tuple("__cgl_convert_" + kind for kind in _DESTINATIONS)
_CONVERT = re.compile(r"__cgl_convert_(u?long|half|float|double)(_sat)?(_rt[enzp])?")


def explicit_conversion(gen, name, arguments):
    """Retain both modifiers and choose the matching scalar or vector overload (OpenCL C 6.4.3)."""
    match = _CONVERT.fullmatch(name)
    if not match:
        refuse(f"function: {name} has no native OpenCL C conversion")
    destination, saturation, rounding = match.groups()
    result = _DESTINATIONS[destination]
    if saturation and result.is_float:
        refuse("conversion: saturation requires an integer destination")
    if len(arguments) != 1:
        refuse(f"function: {name} takes one numeric operand")
    text, source = gen.expression(arguments[0])
    if not (source.is_float or source.is_integer):
        refuse(f"function: {name} takes one numeric operand")
    result = result.with_lanes(source.lanes)
    gen.note_type(result)
    return f"convert_{spell(result)}{saturation or ''}{rounding or ''}({text})", result
