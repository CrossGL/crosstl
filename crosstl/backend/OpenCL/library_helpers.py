"""OpenCL C built-ins that CrossGL writes with its portable built-ins, most of them through a helper function.

CrossGL has no built-in for these, or has one only as another language's spelling that most targets do not define,
so the importer declares a CrossGL helper per argument type and calls it. A helper reads each argument once, so an
argument with side effects is still evaluated once. A vector helper applies the scalar helper to each component.

Integer functions (OpenCL C 3.0 section 6.15.3), on 8-, 16-, 32- and 64-bit integers:

- ``popcount``, ``clz`` and ``ctz`` count with ``bitCount``, ``findMSB`` and ``findLSB`` on the unsigned 32-bit
  value of the argument's bits. ``clz`` and ``ctz`` of zero are the width of the type.
- ``hadd`` is ``(x + y) >> 1`` and ``rhadd`` is ``(x + y + 1) >> 1`` without overflow of the sum:
  ``(x >> 1) + (y >> 1)`` plus the carry of the low bits.
- ``rotate(v, i)`` rotates the bits of ``v`` left by ``i`` modulo the width.
- ``mul24`` and ``mad24`` (32-bit only) multiply operands that must fit 24 bits, so the product is the 32-bit product
  (a product of operands outside that range is implementation-defined). They need no helper.

Math functions (OpenCL C 3.0 section 6.15.2, with the special values of section 7.5.1), on ``half``, ``float`` and
``double``:

- ``maxmag(x, y)`` is ``x`` when ``|x| > |y|``, ``y`` when ``|y| > |x|``, otherwise ``fmax(x, y)``; ``minmag`` is
  the same with ``<`` and ``fmin``.
- ``pown(x, n)`` is CrossGL's ``powi``, which has the rules of section 7.5.1 for an integral exponent.
- ``rootn(x, n)`` is a NaN for ``n == 0`` and for a negative ``x`` with even ``n``, else the ``n``-th root of ``|x|``
  with the sign of ``x`` for odd ``n``.
- ``logb(x)`` is ``ilogb(x)`` as a floating-point value, except that ``logb`` of a zero is ``-inf``, of an infinity
  ``+inf`` and of a NaN the NaN (``half`` and ``float`` only: CrossGL's ``ilogb`` has no ``double`` helper).
- ``nan(nancode)`` is a quiet NaN of the floating-point type of the code's width. A ``uint`` code is placed in the
  low bits of the ``float`` significand, as the function allows.

Conversions (OpenCL C 3.0 section 6.4.3) that the ``convert_sat`` rule family does not cover:

- to ``long`` or ``ulong`` with ``_sat`` or a rounding mode. A floating-point operand is rounded in the named mode
  (``rtz`` and no mode truncate), then clamped to the range, and a NaN becomes 0. As for the 32-bit conversions, a
  rounding mode without ``_sat`` saturates too: OpenCL C makes the out-of-range result implementation-defined, and
  saturation is a defined choice. An integer operand needs no rounding; ``_sat`` clamps it.
- to a floating-point type with ``_rtn``, ``_rtp`` or ``_rtz``. A conversion that is exact, such as ``float`` to
  ``double`` or ``short`` to ``float``, is the CrossGL constructor. An inexact one from ``double`` or ``float`` to a
  narrower type, from a 32-bit integer to ``float`` or from a 16-bit integer to ``half`` rounds to nearest, compares
  the result with the operand in a type that holds both exactly, and steps one unit in the last place toward the
  named direction when rounding went the other way.

Any other operand type, such as a vector of 8 or 16 lanes, leaves the call to the paths that refuse it.
"""

from __future__ import annotations

import re

from .scalar_types import opencl_scalar_type

__all__ = ["OpenCLLibraryHelperMixin"]

_INTEGER_WIDTHS = {
    "i8": 8,
    "u8": 8,
    "i16": 16,
    "u16": 16,
    "i32": 32,
    "u32": 32,
    "i64": 64,
    "u64": 64,
}
_FLOAT_MANTISSAS = {"f16": 11, "f32": 24, "f64": 53}
_FLOAT_BITS = {
    "f16": ("u16", "as_type<ushort>", "as_type<half>"),
    "f32": ("u32", "floatBitsToUint", "uintBitsToFloat"),
}
_COMPONENTS = ("x", "y", "z", "w")
_SHAPE = re.compile(r"(?:vec(?P<lanes>[234])<(?P<element>\w+)>|(?P<scalar>\w+))")
_QUIET_NAN = "uintBitsToFloat(0x7FC00000u)"

_INTEGER_FUNCTIONS = {
    "popcount": 1,
    "clz": 1,
    "ctz": 1,
    "hadd": 2,
    "rhadd": 2,
    "rotate": 2,
}
_FLOAT_FUNCTIONS = {"maxmag": 2, "minmag": 2}
_LOGB_ELEMENTS = frozenset({"f16", "f32"})
_SECTIONS = dict.fromkeys(_INTEGER_FUNCTIONS, "6.15.3")
_NAN_RESULTS = {"u16": "f16", "u32": "f32", "u64": "f64"}

_CONVERSION = re.compile(
    r"convert_(?P<type>u?char|u?short|u?int|u?long|float|double|half)"
    r"(?P<lanes>2|3|4)?(?P<sat>_sat)?(?:_(?P<mode>rte|rtz|rtp|rtn))?"
)
_CONVERSION_ELEMENTS = {
    "long": "i64",
    "ulong": "u64",
    "float": "f32",
    "double": "f64",
    "half": "f16",
}
_ROUNDING = {"rte": "roundEven", "rtp": "ceil", "rtn": "floor", "rtz": "trunc"}
# The bounds of each 64-bit integer type as CrossGL expressions; CrossGL integer literals are 32-bit.
_LIMITS = {
    "i64": ("(i64(1) << 63u)", "(~(i64(1) << 63u))"),
    "u64": ("u64(0)", "(~u64(0))"),
}
# Floating-point values one past each end of the range: 2^63 and 2^64 are exact in every floating-point type wider
# than half, which cannot reach them.
_FLOAT_LIMITS = {
    "i64": ("-9223372036854775808.0", "9223372036854775808.0"),
    "u64": ("0.0", "18446744073709551616.0"),
}


def _shape(type_name):
    """``(lanes, element)`` of a CrossGL scalar or vector type name, or ``None``."""
    match = _SHAPE.fullmatch(type_name or "")
    if match is None:
        return None
    if match["lanes"]:
        return int(match["lanes"]), match["element"]
    return 1, match["scalar"]


def _typed(lanes, element):
    return element if lanes == 1 else f"vec{lanes}<{element}>"


def _unsigned(element):
    return "u" + element[1:]


class OpenCLLibraryHelperMixin:
    """Converter methods for the OpenCL C built-ins of this module. They share the helper table of
    :class:`~crosstl.backend.OpenCL.pointer_results.OpenCLPointerResultMixin`, which declares every helper.
    """

    def format_opencl_helper_call(self, func_name, args):
        """The CrossGL call for one of this module's functions, or ``None`` for any other call or operand type."""
        if self.is_user_defined_function(func_name):
            return None
        if func_name in ("mul24", "mad24"):
            return self.format_opencl_mul24(func_name, args)
        if func_name in _INTEGER_FUNCTIONS:
            if len(args) != _INTEGER_FUNCTIONS[func_name]:
                return None
            shape = self.opencl_uniform_argument_shape(args, _INTEGER_WIDTHS)
            if shape is None:
                return None
            return self.opencl_helper_call(func_name, shape, (shape,) * len(args), args)
        if func_name in _FLOAT_FUNCTIONS:
            if len(args) != _FLOAT_FUNCTIONS[func_name]:
                return None
            shape = self.opencl_uniform_argument_shape(args, _FLOAT_MANTISSAS)
            if shape is None:
                return None
            return self.opencl_helper_call(func_name, shape, (shape, shape), args)
        if func_name in ("pown", "rootn") and len(args) == 2:
            shape = self.opencl_argument_shape(args[0])
            exponent = self.opencl_argument_shape(args[1])
            if (
                shape is None
                or shape[1] not in _FLOAT_MANTISSAS
                or exponent != (shape[0], "i32")
            ):
                return None
            return self.opencl_helper_call(func_name, shape, (shape, exponent), args)
        if func_name == "logb" and len(args) == 1:
            shape = self.opencl_uniform_argument_shape(args, _LOGB_ELEMENTS)
            if shape is None:
                return None
            return self.opencl_helper_call(func_name, shape, (shape,), args)
        if func_name == "nan" and len(args) == 1:
            code = self.opencl_argument_shape(args[0])
            if code is None or code[1] not in _NAN_RESULTS:
                return None
            result = (code[0], _NAN_RESULTS[code[1]])
            return self.opencl_helper_call(func_name, result, (code,), args)
        return None

    def opencl_argument_shape(self, arg):
        """``(lanes, element)`` of the argument ``arg``, a literal or arithmetic on scalars included, or ``None``."""
        known = self.opencl_expression_vector_type(arg)
        return _shape(known if known is not None else opencl_scalar_type(self, arg))

    def opencl_uniform_argument_shape(self, args, elements):
        """The shape all ``args`` share when its element is one of ``elements``, else ``None``."""
        shapes = {self.opencl_argument_shape(arg) for arg in args}
        if len(shapes) != 1:
            return None
        shape = shapes.pop()
        return shape if shape is not None and shape[1] in elements else None

    def format_opencl_mul24(self, func_name, args):
        """``mul24(x, y)`` and ``mad24(x, y, z)`` on 32-bit integers, whose 24-bit operands make the product exact."""
        if len(args) != (2 if func_name == "mul24" else 3):
            return None
        shape = self.opencl_uniform_argument_shape(args, ("i32", "u32"))
        if shape is None:
            return None
        values = [f"({self.visit(arg)})" for arg in args]
        product = f"{values[0]} * {values[1]}"
        return f"({product})" if func_name == "mul24" else f"({product} + {values[2]})"

    def format_opencl_helper_conversion(self, func_name, arg):
        """A ``convert_*`` built-in of this module's conversions as a CrossGL expression, or ``None`` when the
        generic conversion path handles (or refuses) it."""
        match = _CONVERSION.fullmatch(func_name)
        if match is None or self.is_user_defined_function(func_name):
            return None
        element = _CONVERSION_ELEMENTS.get(match["type"])
        lanes = int(match["lanes"] or 1)
        saturate, mode = match["sat"] is not None, match["mode"]
        source = self.opencl_argument_shape(arg)
        if element is None or source is None or source[0] != lanes:
            return None
        source_element = source[1]
        if (
            source_element not in _INTEGER_WIDTHS
            and source_element not in _FLOAT_MANTISSAS
        ):
            return None
        destination = _typed(lanes, element)
        if element in _LIMITS:
            if not saturate and mode in (None, "rtz"):
                return None
            if (
                source_element in _INTEGER_WIDTHS
                and not self.opencl_integer_conversion_clamps(
                    source_element, element, saturate
                )
            ):
                return f"{destination}({self.visit(arg)})"
            key = f"convert_{match['type']}{'_sat' if saturate else ''}{'_' + mode if mode else ''}"
            return self.opencl_helper_call(key, (lanes, element), (source,), [arg])
        if saturate or mode in (None, "rte"):
            return None
        if self.opencl_float_conversion_is_exact(source_element, element):
            return f"{destination}({self.visit(arg)})"
        if self.opencl_float_comparison_type(source_element, element) is None:
            return None
        return self.opencl_helper_call(
            f"convert_{match['type']}_{mode}", (lanes, element), (source,), [arg]
        )

    @staticmethod
    def opencl_integer_conversion_clamps(source, destination, saturate):
        """Whether converting the integer type ``source`` to the 64-bit ``destination`` needs a clamp."""
        if not saturate:
            return False
        if destination == "i64":
            return source == "u64"
        return source[0] == "i"

    @staticmethod
    def opencl_float_conversion_is_exact(source, destination):
        """Whether every value of ``source`` is a value of the floating-point type ``destination``."""
        mantissa = _FLOAT_MANTISSAS[destination]
        if source in _FLOAT_MANTISSAS:
            return _FLOAT_MANTISSAS[source] <= mantissa
        magnitude_bits = _INTEGER_WIDTHS[source] - (1 if source[0] == "i" else 0)
        return magnitude_bits <= mantissa

    @staticmethod
    def opencl_float_comparison_type(source, destination):
        """A type that holds every value of ``source`` and of ``destination`` exactly, or ``None``."""
        if destination not in _FLOAT_BITS:
            return None
        if source in _FLOAT_MANTISSAS:
            return source
        if destination == "f32" and _INTEGER_WIDTHS[source] == 32:
            return "i64"
        if destination == "f16" and _INTEGER_WIDTHS[source] == 16:
            return "f32"
        return None

    def opencl_helper_call(self, key, result, parameters, args):
        """Call the helper ``key`` with ``args``, declaring it (and its scalar helper) on first use."""
        name = self.require_opencl_library_helper(key, result, parameters)
        values = ", ".join(self.visit(arg) for arg in args)
        return f"{name}({values})"

    def require_opencl_library_helper(self, key, result, parameters):
        """The name of the helper ``key`` from ``parameters`` (``(lanes, element)`` each) to ``result``."""
        table_key = ("library", key, result, tuple(parameters))
        known = self.opencl_pointer_result_helpers.get(table_key)
        if known is not None:
            return known[0]
        lanes = result[0]
        if lanes > 1:
            scalar = self.require_opencl_library_helper(
                key, (1, result[1]), [(1, element) for _, element in parameters]
            )
        # A conversion is named after its operand type, every other helper after its result type.
        element = parameters[0][1] if key.startswith("convert_") else result[1]
        stem = f"cl_{key}_{element}" if lanes == 1 else f"cl_{key}_vec{lanes}_{element}"
        name = self.opencl_unused_helper_name(stem)
        names = ("x", "y", "z")[: len(parameters)]
        signature = ", ".join(
            f"{_typed(*parameter)} {parameter_name}"
            for parameter, parameter_name in zip(parameters, names)
        )
        result_type = _typed(*result)
        if lanes == 1:
            body = self.opencl_library_helper_body(
                key, result[1], [element for _, element in parameters]
            )
        else:
            components = ", ".join(
                f"{scalar}({', '.join(f'{parameter_name}.{component}' for parameter_name in names)})"
                for component in _COMPONENTS[:lanes]
            )
            body = [f"return {result_type}({components});"]
        operands = ", ".join(_typed(*parameter) for parameter in parameters)
        section = _SECTIONS.get(
            key, "6.4.3" if key.startswith("convert_") else "6.15.2"
        )
        lines = [f"// OpenCL C {key} on {operands} (OpenCL C 3.0 section {section})."]
        lines.append(f"{result_type} {name}({signature}) {{")
        lines.extend(f"    {line}" for line in body)
        lines.append("}")
        self.opencl_pointer_result_helpers[table_key] = (name, lines)
        return name

    def opencl_library_helper_body(self, key, result, parameters):
        """The statements of the scalar helper ``key`` with parameters ``x``, ``y``, ... of types ``parameters``."""
        if key in _INTEGER_FUNCTIONS:
            return _integer_body(key, result, _INTEGER_WIDTHS[result])
        if key in _FLOAT_FUNCTIONS:
            larger = ">" if key == "maxmag" else "<"
            fallback = self.convert_hip_builtin_function(
                "fmax" if key == "maxmag" else "fmin"
            )
            return [
                f"if (abs(x) {larger} abs(y)) {{",
                "    return x;",
                "}",
                f"if (abs(y) {larger} abs(x)) {{",
                "    return y;",
                "}",
                f"return {fallback}(x, y);",
            ]
        if key == "rootn":
            return _rootn_body(result)
        if key == "pown":
            return _pown_body(result)
        if key == "logb":
            return _logb_body(result)
        if key == "nan":
            if result == "f32":
                return ["return uintBitsToFloat(0x7FC00000u | (x & 0x003FFFFFu));"]
            return [f"return {result}({_QUIET_NAN});"]
        if result in _LIMITS:
            return _integer_conversion_body(key, result, parameters[0])
        return _float_conversion_body(
            key.rsplit("_", 1)[1],
            result,
            parameters[0],
            self.opencl_float_comparison_type(parameters[0], result),
        )


def _integer_body(key, element, width):
    if key == "popcount":
        if width == 64:
            return [f"return {element}(bitCount(u32(x)) + bitCount(u32(x >> 32u)));"]
        return [f"return {element}(bitCount({_low_bits('x', width)}));"]
    if key == "clz":
        if width == 64:
            return [
                "var high: u32 = u32(x >> 32u);",
                "if (high != 0u) {",
                f"    return {element}(31 - findMSB(high));",
                "}",
                f"return {element}(63 - findMSB(u32(x)));",
            ]
        return [f"return {element}({width - 1} - findMSB({_low_bits('x', width)}));"]
    if key == "ctz":
        if width == 64:
            return [
                "var low: u32 = u32(x);",
                "if (low != 0u) {",
                f"    return {element}(findLSB(low));",
                "}",
                f"return {element}(min(u32(findLSB(u32(x >> 32u))), 32u) + 32u);",
            ]
        # findLSB of zero is -1, which min turns into the width.
        return [f"return {element}(min(u32(findLSB(u32(x))), {width}u));"]
    if key in ("hadd", "rhadd"):
        carry = "x & y" if key == "hadd" else "x | y"
        return [
            f"return {element}((x >> 1u) + (y >> 1u) + (({carry}) & {element}(1)));"
        ]
    unsigned = _unsigned(element)
    return [
        f"var bits: {unsigned} = {unsigned}(x);",
        # The low bits of the count are the same in every width, so a u32 holds them.
        f"var count: u32 = u32(y) & {width - 1}u;",
        f"return {element}((bits << count) | (bits >> (({width}u - count) & {width - 1}u)));",
    ]


def _low_bits(value, width):
    """The bits of the integer ``value`` of ``width`` bits as a zero-extended ``u32``."""
    if width == 32:
        return f"u32({value})"
    return f"(u32({value}) & {(1 << width) - 1}u)"


def _nan(element):
    return _QUIET_NAN if element == "f32" else f"{element}({_QUIET_NAN})"


def _pown_body(element):
    """``pown(x, y)``: repeated squaring of ``|x|`` (of ``1/|x|`` for a negative ``y``) in pairs ``h + l``.

    A plain product rounds once per multiplication and each rounding is raised to the rest of the power, so ``powi``
    loses about ``|y| / 2`` units in the last place. Here every product and square keeps its rounding error in ``l``
    (``fma`` gives it exactly), so the pair carries about twice the working precision and the result rounds once. An
    infinite product stays infinite with a zero ``l``. A ``half`` power computes in ``float``.
    """
    w = "f32" if element == "f16" else element
    result = "r" if w == element else f"{element}(r)"
    return [
        "if (y == 0) {",
        f"    return {element}(1.0);",
        "}",
        "if (isnan(x)) {",
        "    return x;",
        "}",
        "var odd: bool = (y & 1) != 0;",
        # C17 F.10.4.4: a zero or infinite base gives a zero or an infinity, with the base's sign for an odd power.
        f"if (x == {element}(0.0) || isinf(x)) {{",
        f"    var edge: {element} = ((x == {element}(0.0)) == (y < 0)) ? {_infinity(element)} : {element}(0.0);",
        "    return odd ? copysign(edge, x) : edge;",
        "}",
        "var m: u32 = (y < 0) ? (u32(-(y + 1)) + 1u) : u32(y);",
        f"var a: {w} = {w}(abs(x));",
        f"var bh: {w} = a;",
        f"var bl: {w} = {w}(0.0);",
        "if (y < 0) {",
        f"    bh = {w}(1.0) / a;",
        f"    bl = fma(-bh, a, {w}(1.0)) / a;",
        "    if (isinf(bh)) {",
        f"        bl = {w}(0.0);",
        "    }",
        "}",
        f"var rh: {w} = {w}(1.0);",
        f"var rl: {w} = {w}(0.0);",
        "for (var i: i32 = 0; (i < 32); (i++)) {",
        "    if ((m & 1u) != 0u) {",
        f"        var p: {w} = rh * bh;",
        "        if (isinf(p)) {",
        "            rh = p;",
        f"            rl = {w}(0.0);",
        "        } else {",
        "            var e: " + w + " = fma(rh, bh, -p) + (rh * bl + rl * bh);",
        "            rh = p + e;",
        "            rl = (p - rh) + e;",
        "        }",
        "    }",
        "    m = m >> 1u;",
        "    if (m == 0u) {",
        "        break;",
        "    }",
        f"    var s: {w} = bh * bh;",
        "    if (isinf(s)) {",
        "        bh = s;",
        f"        bl = {w}(0.0);",
        "    } else {",
        f"        var t: {w} = fma(bh, bh, -s) + {w}(2.0) * bh * bl;",
        "        bh = s + t;",
        "        bl = (s - bh) + t;",
        "    }",
        "}",
        f"var r: {w} = rh + rl;",
        f"return odd ? copysign({result}, x) : {result};",
    ]


def _rootn_body(element):
    # A half root is computed in float, whose error is far below a half unit in the last place.
    work = "f32" if element == "f16" else element
    result = "magnitude" if work == element else f"{element}(magnitude)"
    return [
        "if (y == 0) {",
        f"    return {_nan(element)};",
        "}",
        f"var a: {work} = {work}(abs(x));",
        f"var q: {work} = {work}(1.0) / {work}(y);",
        f"var magnitude: {work} = pow(a, q);",
        # q is 1/y rounded, which costs up to |log(a)| units in the last place. The root is
        # a^q * a^((1 - q*y)/y), and the second factor is 1 + (1 - q*y) * log(a) / y well within one unit.
        f"if (a > {work}(0.0) && !isinf(a)) {{",
        f"    magnitude = fma(magnitude, fma(-q, {work}(y), {work}(1.0)) * log(a) / {work}(y), magnitude);",
        "}",
        "if ((y & 1) != 0) {",
        f"    return copysign({result}, x);",
        "}",
        f"if (x < {element}(0.0)) {{",
        f"    return {_nan(element)};",
        "}",
        f"return {result};",
    ]


def _logb_body(element):
    return [
        "if (isnan(x)) {",
        "    return x;",
        "}",
        "if (isinf(x)) {",
        "    return abs(x);",
        "}",
        f"if (x == {element}(0.0)) {{",
        f"    return -{_infinity(element)};",
        "}",
        f"return {element}(ilogb(x));",
    ]


def _infinity(element):
    infinity = "uintBitsToFloat(0x7F800000u)"
    return infinity if element == "f32" else f"{element}({infinity})"


def _integer_conversion_body(key, element, source):
    low, high = _LIMITS[element]
    if source in _INTEGER_WIDTHS:
        if element == "i64":
            # Only a u64 operand can exceed the i64 range.
            return [
                f"if (x > u64({high})) {{",
                f"    return {high};",
                "}",
                "return i64(x);",
            ]
        return [f"if (x < {source}(0)) {{", "    return u64(0);", "}", "return u64(x);"]
    rounding = _ROUNDING.get(key.rsplit("_", 1)[1], "trunc")
    wide = "f32" if source == "f16" else source
    below, above = _FLOAT_LIMITS[element]
    value = "x" if wide == source else f"{wide}(x)"
    lines = [
        "if (isnan(x)) {",
        f"    return {element}(0);",
        "}",
        f"var rounded: {wide} = {rounding}({value});",
        f"if (rounded >= {wide}({above})) {{",
        f"    return {high};",
        "}",
    ]
    if element == "i64":
        lines += [f"if (rounded < {wide}({below})) {{", f"    return {low};", "}"]
    else:
        lines += [f"if (rounded < {wide}({below})) {{", "    return u64(0);", "}"]
    lines.append(f"return {element}(rounded);")
    return lines


def _float_conversion_body(mode, element, source, comparison):
    bits_type, to_bits, from_bits = _FLOAT_BITS[element]
    value = "x" if comparison == source else f"{comparison}(x)"
    lines = [
        f"var rounded: {element} = {element}(x);",
        f"var back: {comparison} = {comparison}(rounded);",
        f"var exact: {comparison} = {value};",
    ]
    down = (
        "back > exact" if mode == "rtn" else f"back > exact && exact > {comparison}(0)"
    )
    up = "back < exact" if mode == "rtp" else f"back < exact && exact < {comparison}(0)"
    one = f"{bits_type}(1)"
    smallest = f"{from_bits}({bits_type}(1))"
    # One unit in the last place down or up; from a zero, the smallest subnormal of the other sign or this one.
    step_down = [
        "if (rounded == " + f"{element}(0.0)) {{",
        f"    return -{smallest};",
        "}",
        f"if (rounded > {element}(0.0)) {{",
        f"    return {from_bits}({bits_type}({to_bits}(rounded) - {one}));",
        "}",
        f"return {from_bits}({bits_type}({to_bits}(rounded) + {one}));",
    ]
    step_up = [
        "if (rounded == " + f"{element}(0.0)) {{",
        f"    return {smallest};",
        "}",
        f"if (rounded > {element}(0.0)) {{",
        f"    return {from_bits}({bits_type}({to_bits}(rounded) + {one}));",
        "}",
        f"return {from_bits}({bits_type}({to_bits}(rounded) - {one}));",
    ]
    if mode in ("rtn", "rtz"):
        lines.append(f"if ({down}) {{")
        lines.extend(f"    {line}" for line in step_down)
        lines.append("}")
    if mode in ("rtp", "rtz"):
        lines.append(f"if ({up}) {{")
        lines.extend(f"    {line}" for line in step_up)
        lines.append("}")
    lines.append("return rounded;")
    return lines
