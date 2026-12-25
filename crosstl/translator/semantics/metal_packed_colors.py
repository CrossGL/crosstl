"""Metal's packing functions of colours, as CrossGL helper functions.

MSL 4.1 section 6.13 has ``pack_float_to_unorm10a2``, ``unpack_unorm4x8_srgb_to_float`` and their relatives, and the
same functions of ``half`` vectors. The first component is in the low bits, as in the pixel formats ``RGB10A2Unorm``
and ``RGBA8Unorm_sRGB``. A normalized value rounds to the nearest integer, and the sRGB forms convert red, green and
blue by the formula of IEC 61966-2-1 and leave alpha linear.

The packed forms of the ``565`` format are not here: the specification does not say which component is in the low bits.
"""

from __future__ import annotations

import re

__all__ = ["METAL_PACKS", "metal_pack_definition"]

_PREFIX = "cgl_rule_builtin_"
_LAYOUTS = {"10a2": (10, 10, 10, 2), "4x8": (8, 8, 8, 8), "2x16": (16, 16)}
_TO_SRGB = f"""float {_PREFIX}to_srgb(float x) {{
    return x <= 0.0031308 ? 12.92 * x : 1.055 * pow(x, 0.4166666666666667) - 0.055;
}}"""
_FROM_SRGB = f"""float {_PREFIX}from_srgb(float x) {{
    return x <= 0.04045 ? x / 12.92 : pow((x + 0.055) / 1.055, 2.4);
}}"""


def _names():
    """Function -> ``(packs, scalar type, form, layout)``; ``srgb`` is an unsigned form."""
    found = {}
    for scalar in ("float", "half"):
        forms = [("snorm", "10a2"), ("unorm", "10a2"), ("srgb_unorm", "4x8")]
        if scalar == "half":
            forms += [(s, l) for s in ("snorm", "unorm") for l in ("4x8", "2x16")]
        for form, layout in forms:
            found[f"pack_{scalar}_to_{form}{layout}"] = (True, scalar, form, layout)
            stored = re.sub(r"srgb_unorm(\w+)", r"unorm\1_srgb", form + layout)
            found[f"unpack_{stored}_to_{scalar}"] = (False, scalar, form, layout)
    return found


METAL_PACKS = _names()


def metal_pack_definition(name):
    """``(helper, its sources by name, lanes)`` of the function ``name`` for a ``float`` vector."""
    packs, _scalar, form, layout = METAL_PACKS[name]
    widths = _LAYOUTS[layout]
    signed, srgb = form == "snorm", form.startswith("srgb")
    fields, shift = [], 0
    for lane, bits in enumerate(widths):
        mask = (1 << bits) - 1
        scale = float(mask >> 1 if signed else mask)
        curve = srgb and lane < 3
        if packs:
            value = f"clamp(v.{'xyzw'[lane]}, {'-1.0' if signed else '0.0'}, 1.0)"
            if curve:
                value = f"{_PREFIX}to_srgb({value})"
            number = f"floor({value} * {scale} + 0.5)"
            number = f"uint(int({number})) & {mask}u" if signed else f"uint({number})"
            fields.append(f"(({number}) << {shift}u)")
        elif signed:
            number = f"int(p << {32 - bits - shift}u) >> {32 - bits}u"
            fields.append(f"max(float({number}) / {scale}, -1.0)")
        else:
            value = f"float((p >> {shift}u) & {mask}u) / {scale}"
            fields.append(f"{_PREFIX}from_srgb({value})" if curve else value)
        shift += bits
    vector = f"vec{len(widths)}"
    helper = f"{_PREFIX}{'pack' if packs else 'unpack'}_{form}{layout}"
    sources = {}
    if srgb:
        curve_name = "to_srgb" if packs else "from_srgb"
        sources[_PREFIX + curve_name] = _TO_SRGB if packs else _FROM_SRGB
    sources[helper] = (
        f"uint {helper}({vector} v) {{\n    return {' | '.join(fields)};\n}}"
        if packs
        else f"{vector} {helper}(uint p) {{\n    return {vector}({', '.join(fields)});\n}}"
    )
    return helper, sources, len(widths)
