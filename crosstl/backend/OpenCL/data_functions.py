"""OpenCL C built-ins that rearrange, combine or reinterpret the lanes and bytes of their arguments.

Each becomes a CrossGL helper function for the argument types it is called with, declared once, so an argument is
evaluated once as in OpenCL C.

- ``upsample(hi, lo)`` (OpenCL C 3.0 section 6.15.3) joins two integers into one of twice the width.
- ``shuffle(x, mask)`` and ``shuffle2(x, y, mask)`` (section 6.15.13) pick each lane by the low bits of the mask's lane.
- ``vec_step`` (section 6.15.13) is a constant: the lanes of the operand's type, 4 for a three-lane vector.
- ``dot``, ``dot_acc_sat`` and the ``4x8packed`` functions of ``cl_khr_integer_dot_product`` (section 6.15.3) add
  32-bit products of the zero- or sign-extended lanes; ``dot_acc_sat`` saturates the final sum with the accumulator.
- ``as_<type>`` (section 6.4.4.2) between types of one size and different lane counts moves the bits, the first lane
  in the low bits. A three-lane vector has the size of a four-lane one; its fourth lane is undefined and reads zero.

Vectors of 8 and 16 lanes leave the call to the paths that refuse it.
"""

from __future__ import annotations

import re

from crosstl.backend.HIP.HipAst import BinaryOpNode

from .scalar_types import opencl_scalar_type

__all__ = ["OpenCLDataFunctionMixin"]

_COMPONENTS = ("x", "y", "z", "w")
_BITS = {
    f"{kind}{bits}": bits
    for kind, widths in (
        ("i", (8, 16, 32, 64)),
        ("u", (8, 16, 32, 64)),
        ("f", (16, 32, 64)),
    )
    for bits in widths
}
_UPSAMPLED = {
    ("i8", "u8"): "i16",
    ("u8", "u8"): "u16",
    ("i16", "u16"): "i32",
    ("u16", "u16"): "u32",
    ("i32", "u32"): "i64",
    ("u32", "u32"): "u64",
}
# How the bits of a floating-point value are read as, and made from, an unsigned integer of its width.
_FLOAT_TO_BITS = {
    "f16": "asuint16({})",
    "f32": "floatBitsToUint({})",
    "f64": "u64(doubleBitsToLong({}))",
}
_FLOAT_FROM_BITS = {
    "f16": "asfloat16({})",
    "f32": "uintBitsToFloat({})",
    "f64": "longBitsToDouble(i64({}))",
}
_SHUFFLES = {"shuffle": 2, "shuffle2": 3}
_DOT_OPERANDS = {(4, "i8"), (4, "u8"), (2, "i16"), (2, "u16")}
_IMAGE_READS = {
    "read_imagef": "f32",
    "read_imageh": "f16",
    "read_imagei": "i32",
    "read_imageui": "u32",
}
# The atomic functions that return the value the memory held.
_OLD_VALUE_ATOMIC = re.compile(
    r"atom(?:ic)?_(?:add|sub|xchg|inc|dec|cmpxchg|min|max|and|or|xor)"
    r"|atomic_(?:load|exchange|fetch_(?:add|sub|min|max|and|or|xor))(?:_explicit)?"
)
_PACKED_DOT = re.compile(
    r"dot(?P<sat>_acc_sat)?_4x8packed_(?P<x>[us])(?P<y>[us])_u?int"
)
_VECTOR_NAME = re.compile(
    r"(?:u?char|u?short|u?int|u?long|half|float|double)(2|3|4|8|16)"
)


def _typed(lanes, element):
    return element if lanes == 1 else f"vec{lanes}<{element}>"


def _storage_lanes(lanes):
    return 4 if lanes == 3 else lanes


class OpenCLDataFunctionMixin:
    """Converter methods for the built-ins of this module, over the helper table of
    :class:`~crosstl.backend.OpenCL.pointer_results.OpenCLPointerResultMixin`."""

    def format_opencl_data_call(self, func_name, args):
        """The CrossGL expression of one of this module's calls, or ``None`` for any other call or operand type."""
        if self.is_user_defined_function(func_name):
            return None
        if func_name == "vec_step" and len(args) == 1:
            return self.opencl_vec_step(args[0])
        call = self.opencl_data_helper(func_name, args)
        if call is None:
            return None
        key, result, parameters, body = call
        # Keep the native instruction when returning to OpenCL C. Other outputs
        # still need the portable helper, as do two-lane short dot products.
        if getattr(self, "target", None) == "opencl" and (
            func_name in _SHUFFLES
            or func_name == "upsample"
            or _PACKED_DOT.fullmatch(func_name)
            or (func_name in ("dot", "dot_acc_sat") and parameters[0][0] == 4)
        ):
            name = func_name
        else:
            name = self.declare_opencl_data_helper(key, result, parameters, body)
        return f"{name}({', '.join(self.visit(arg) for arg in args)})"

    def opencl_data_result_type(self, func_name, args):
        """The CrossGL type of one of this module's helper calls, or ``None``."""
        if self.is_user_defined_function(func_name):
            return None
        if func_name in _IMAGE_READS and args:
            image_type = self.opencl_image_argument(args[0])[1] or ""
            element = _IMAGE_READS[func_name]
            return element if "depth" in image_type else f"vec4<{element}>"
        if _OLD_VALUE_ATOMIC.fullmatch(func_name) and args:
            pointer = args[0]
            while isinstance(pointer, BinaryOpNode) and pointer.op in ("+", "-"):
                pointer = pointer.left
            pointee = self.indexed_expression_type(
                self.expression_declared_type(pointer)
            )
            known = pointee and self.convert_hip_type_to_crossgl(
                self.strip_type_qualifiers(str(pointee))
            )
            return known if known in ("i32", "u32", "i64", "u64", "f32") else None
        call = self.opencl_data_helper(func_name, args)
        return None if call is None else _typed(*call[1])

    def opencl_data_helper(self, func_name, args):
        """``(key, result shape, parameter shapes, body lines)`` of the helper a call needs, or ``None``."""
        if func_name == "upsample" and len(args) == 2:
            return self.opencl_upsample(args)
        if len(args) == _SHUFFLES.get(func_name):
            return self.opencl_shuffle(func_name, args)
        if func_name in ("dot", "dot_acc_sat"):
            return self.opencl_integer_dot(func_name, args)
        packed = _PACKED_DOT.fullmatch(func_name)
        if packed is not None and len(args) == (3 if packed["sat"] else 2):
            return self.opencl_packed_dot(func_name, packed)
        if func_name.startswith("as_") and len(args) == 1:
            return self.opencl_lane_changing_cast(func_name, args[0])
        return None

    def declare_opencl_data_helper(self, key, result, parameters, body):
        table_key = ("data", key, result, tuple(parameters))
        known = self.opencl_pointer_result_helpers.get(table_key)
        if known is not None:
            return known[0]
        operands = [_typed(*parameter) for parameter in parameters]
        suffix = "_".join(re.sub(r"\W", "", operand) for operand in operands[:1])
        name = self.opencl_unused_helper_name(f"cl_{key}_{suffix}")
        signature = ", ".join(
            f"{operand} {parameter}"
            for operand, parameter in zip(operands, ("x", "y", "z"))
        )
        lines = [f"// OpenCL C {key} on {', '.join(operands)}."]
        lines.append(f"{_typed(*result)} {name}({signature}) {{")
        lines.extend(f"    {line}" for line in body)
        lines.append("}")
        self.opencl_pointer_result_helpers[table_key] = (name, lines)
        return name

    def opencl_vec_step(self, operand):
        """``vec_step(type or value)``, which does not evaluate a value."""
        lanes = None
        if isinstance(operand, str):
            text = self.resolve_opencl_type_alias_chain(operand.strip())
            match = _VECTOR_NAME.fullmatch(text)
            if match is not None:
                lanes = int(match.group(1))
            elif text in _SCALAR_NAMES or opencl_scalar_type(self, operand):
                lanes = 1
        if lanes is None:
            shape = self.opencl_shape(operand)
            lanes = shape[1] if shape is not None else None
        return None if lanes is None else str(_storage_lanes(lanes))

    def opencl_upsample(self, args):
        high, low = (self.opencl_argument_shape(arg) for arg in args)
        if high is None or low is None or high[0] != low[0]:
            return None
        lanes = high[0]
        element = _UPSAMPLED.get((high[1], low[1]))
        if element is None:
            return None
        bits = _BITS[low[1]]
        # The sum is made in a type of at least 32 bits, the narrowest every target shifts.
        wide = element if _BITS[element] >= 32 else f"{element[0]}32"
        lanes_text = [
            f"{element}(({wide}(x{part}) << {bits}u) | {wide}(y{part}))"
            for part in _parts(lanes)
        ]
        return (
            "upsample",
            (lanes, element),
            (high, low),
            [_returned(lanes, element, lanes_text)],
        )

    def opencl_shuffle(self, func_name, args):
        shapes = [self.opencl_argument_shape(arg) for arg in args]
        if None in shapes or shapes[0][0] not in (2, 4) or shapes[-1][0] not in (2, 4):
            return None
        (lanes, element), mask = shapes[0], shapes[-1]
        if func_name == "shuffle2" and shapes[1] != shapes[0]:
            return None
        if mask[1][0] != "u" or _BITS[mask[1]] != _BITS.get(element):
            return None
        picks, body = [], []
        operand = "y" if func_name == "shuffle" else "z"
        count = lanes if func_name == "shuffle" else 2 * lanes
        for part in _COMPONENTS[: mask[0]]:
            index = f"(u32({operand}.{part}) & {count - 1}u)"
            if func_name == "shuffle":
                picks.append(f"x[i32({index})]")
                continue
            body.append(f"u32 {part}_lane = {index};")
            body.append(f"{element} {part}_value = x[i32({part}_lane & {lanes - 1}u)];")
            body.append(f"if ({part}_lane >= {lanes}u) {{")
            body.append(f"    {part}_value = y[i32({part}_lane & {lanes - 1}u)];")
            body.append("}")
            picks.append(f"{part}_value")
        body.append(_returned(mask[0], element, picks))
        return func_name, (mask[0], element), tuple(shapes), body

    def opencl_integer_dot(self, func_name, args):
        if len(args) != (2 if func_name == "dot" else 3):
            return None
        left, right = (self.opencl_argument_shape(arg) for arg in args[:2])
        if (
            left not in _DOT_OPERANDS
            or right not in _DOT_OPERANDS
            or left[0] != right[0]
        ):
            return None
        element = "u32" if left[1][0] == right[1][0] == "u" else "i32"
        products = [
            f"{element}(x{part}) * {element}(y{part})" for part in _parts(left[0])
        ]
        return self.opencl_dot(func_name, element, (left, right), products)

    def opencl_packed_dot(self, func_name, packed):
        element = "u32" if packed["x"] == packed["y"] == "u" else "i32"
        products = [
            f"{_byte('x', packed['x'], lane, element)} * {_byte('y', packed['y'], lane, element)}"
            for lane in range(4)
        ]
        return self.opencl_dot(func_name, element, ((1, "u32"), (1, "u32")), products)

    @staticmethod
    def opencl_dot(func_name, element, operands, products):
        total = " + ".join(f"({product})" for product in products)
        if "acc_sat" not in func_name:
            return func_name, (1, element), operands, [f"return {total};"]
        body = [f"return addsat({total}, z);"]
        return func_name, (1, element), (*operands, (1, element)), body

    def opencl_lane_changing_cast(self, func_name, arg):
        target = re.fullmatch(
            r"(?:vec([234])<(\w+)>|(\w+))",
            self.convert_hip_type_to_crossgl(func_name[3:]) or "",
        )
        source = self.opencl_argument_shape(arg)
        if target is None or source is None or source[1] not in _BITS:
            return None
        lanes, element = int(target[1] or 1), target[2] or target[3]
        source_lanes, source_element = source
        if element not in _BITS or lanes == source_lanes:
            return None
        size, source_size = _BITS[element], _BITS[source_element]
        if size * _storage_lanes(lanes) != source_size * _storage_lanes(source_lanes):
            return None
        words = [_bits(f"x{part}", source_element) for part in _parts(source_lanes)]
        if source_lanes == 3:
            words.append(f"u{source_size}(0)")
        values = []
        for lane in range(lanes):
            if size < source_size:
                ratio = source_size // size
                word, shift = words[lane // ratio], size * (lane % ratio)
                bits = f"u{size}({word} >> {shift}u)" if shift else f"u{size}({word})"
            else:
                ratio = size // source_size
                # Words of 8 and 16 bits join in 32 bits, the narrowest every target shifts.
                wide = f"u{max(size, 32)}"
                bits = " | ".join(
                    (
                        f"({wide}({words[lane * ratio + part]}) << {source_size * part}u)"
                        if part
                        else f"{wide}({words[lane * ratio]})"
                    )
                    for part in range(ratio)
                )
                bits = f"u{size}({bits})" if ratio > 1 else words[lane]
            values.append(_from_bits(bits, element))
        return (
            func_name,
            (lanes, element),
            (source,),
            [_returned(lanes, element, values)],
        )


_SCALAR_NAMES = frozenset(
    "bool char uchar short ushort int uint long ulong half float double size_t".split()
)


def _parts(lanes):
    """The member suffixes of a value's lanes: none for a scalar."""
    return [""] if lanes == 1 else [f".{name}" for name in _COMPONENTS[:lanes]]


def _returned(lanes, element, values):
    if lanes == 1:
        return f"return {values[0]};"
    return f"return {_typed(lanes, element)}({', '.join(values)});"


def _bits(value, element):
    """The bits of ``value`` as an unsigned integer of its width."""
    if element[0] == "f":
        return _FLOAT_TO_BITS[element].format(value)
    return value if element[0] == "u" else f"u{element[1:]}({value})"


def _from_bits(bits, element):
    if element[0] == "f":
        return _FLOAT_FROM_BITS[element].format(bits)
    return bits if element[0] == "u" else f"{element}({bits})"


def _byte(value, sign, lane, element):
    """Byte ``lane`` of the packed ``value``, sign- or zero-extended to ``element``."""
    if sign == "s":
        shifted = f"{value} << {24 - 8 * lane}u" if lane < 3 else value
        return f"(i32({shifted}) >> 24u)"
    byte = f"(({value} >> {8 * lane}u) & 255u)" if lane else f"({value} & 255u)"
    return byte if element == "u32" else f"i32{byte}"
