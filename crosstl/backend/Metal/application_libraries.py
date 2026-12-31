"""The types of SwiftUI and Core Image that shaders of Apple's app frameworks take, as ordinary Metal structures.

An app hands SwiftUI or Core Image single functions instead of whole shader stages: ``[[stitchable]]`` functions, or
functions in ``extern "C"`` for Core Image. Their parameters have types of the frameworks' headers, which are not part of
Metal's library:

* ``SwiftUI::Layer`` (``<SwiftUI/SwiftUI.h>``) holds the picture of a view. ``sample(p)`` takes a position in the view's
  coordinates, not in the texture's.
* ``coreimage::sampler`` and ``coreimage::sampler_h`` hold an input image of a kernel. ``transform`` takes a position of
  the working space to the sampler's space, in which ``sample`` reads.
* ``coreimage::destination`` knows the pixel that a kernel computes, and ``coreimage::sample_t`` and
  ``coreimage::sample_h`` are the colour of the input there (Metal Shading Language for Core Image Kernels).

:func:`declare_application_types` declares the ones that a unit uses. ``SwiftUI::Layer`` has the members that SwiftUI's
header gives it, so its bytes are the same. Core Image does not publish its members. The structures here have what their
functions need, for the program that calls the kernel to fill.

:func:`read_c_linkage` drops ``extern "C"``, which changes the names in a compiled library and nothing else.
"""

from __future__ import annotations

import re

from crosstl.translator.refusals import MetalSourceRefusal

from .text_scanners import mask_comments_and_literals

__all__ = [
    "MetalApplicationTypeError",
    "declare_application_types",
    "read_c_linkage",
]


class MetalApplicationTypeError(MetalSourceRefusal):
    """A type or function of SwiftUI or Core Image that has no meaning outside its framework."""


_LINKAGE = re.compile(r'\bextern\s*"C(?:\+\+)?"\s*(\{)?')


def _closing_brace(masked, opening):
    depth = 0
    for match in re.compile(r"[{}]").finditer(masked, opening):
        depth += 1 if match.group() == "{" else -1
        if not depth:
            return match.start()
    return None


def read_c_linkage(code):
    """``code`` without its ``extern "C"``, blocks as well as single declarations. Every other character stays."""
    if "extern" not in code:
        return code
    masked = mask_comments_and_literals(code)
    blanks = []
    for match in _LINKAGE.finditer(code):
        if masked[match.start() : match.start() + len("extern")] != "extern":
            continue
        blanks.append(match.span())
        if match.group(1):
            closing = _closing_brace(masked, match.end() - 1)
            if closing is not None:
                blanks.append((closing, closing + 1))
    text = list(code)
    for start, end in blanks:
        text[start:end] = [" " if text[i] != "\n" else "\n" for i in range(start, end)]
    return "".join(text)


# SwiftUI's header: three vectors of an affine map from the view's coordinates to the texture's, and the corners of the
# part of the texture that belongs to the layer.
_LAYER = """struct SwiftUI_Layer {
    metal::texture2d<half> tex;
    float2 info[5];
    half4 sample(float2 p) const {
        float2 uv = metal::clamp(
            metal::fma(p.x, info[0], metal::fma(p.y, info[1], info[2])), info[3], info[4]);
        return tex.sample(metal::sampler(metal::filter::linear), uv);
    }
};
"""

# A Core Image sampler interpolates linearly and is transparent outside its image, unless the app sets another mode.
_SAMPLER = """struct coreimage_{name} {{
    metal::texture2d<{type}> tex;
    float2 axes[3];
    float2 position;
    float4 bounds;
{methods}}};
"""
# Its methods in order, and the one that another needs. A unit declares those that it calls.
_SAMPLER_METHODS = {
    "transform": (
        "float2 transform(float2 p) const {{ return p.x * axes[0] + p.y * axes[1] + axes[2]; }}"
    ),
    "coord": "float2 coord() const {{ return transform(position); }}",
    "extent": "float4 extent() const {{ return bounds; }}",
    "origin": "float2 origin() const {{ return bounds.xy; }}",
    "size": "float2 size() const {{ return bounds.zw; }}",
    "sample": "{type}4 sample(float2 p) const {{ return tex.sample({state}, p); }}",
    **{
        f"gather{channel.upper()}": (
            f"{{type}}4 gather{channel.upper()}(float2 p) const "
            f"{{{{ return tex.gather({{state}}, p, int2(0), metal::component::{channel}); }}}}"
        )
        for channel in "xyzw"
    },
}
_STATE = "metal::sampler(metal::address::clamp_to_zero, metal::filter::linear)"

_DESTINATION = """struct coreimage_destination {
    float2 position;
    float2 coord() const { return position; }
};
"""

# The functions of Core Image's header, each for float and half.
_FUNCTIONS = {
    "compare": (
        """
{type} coreimage_compare({type} c, {type} a, {type} b) {{ return c < 0 ? a : b; }}
{type}2 coreimage_compare({type}2 c, {type}2 a, {type}2 b) {{ return metal::select(b, a, c < 0); }}
{type}3 coreimage_compare({type}3 c, {type}3 a, {type}3 b) {{ return metal::select(b, a, c < 0); }}
{type}4 coreimage_compare({type}4 c, {type}4 a, {type}4 b) {{ return metal::select(b, a, c < 0); }}
"""
    ),
    "sincos": (
        "\nfloat2 coreimage_sincos(float angle) {{ return float2(metal::sin(angle), metal::cos(angle)); }}\n"
    ),
    "cossin": (
        "\nfloat2 coreimage_cossin(float angle) {{ return float2(metal::cos(angle), metal::sin(angle)); }}\n"
    ),
    "premultiply": (
        "\n{type}4 coreimage_premultiply({type}4 s) {{ return {type}4(s.rgb * s.a, s.a); }}\n"
    ),
    "unpremultiply": (
        """
{type}4 coreimage_unpremultiply({type}4 s) {{ return s.a > 0 ? {type}4(s.rgb / s.a, s.a) : s; }}
"""
    ),
    "srgb_to_linear": (
        """
{type}3 coreimage_srgb_to_linear({type}3 s) {{
    float3 x = float3(s), size = metal::abs(x);
    float3 curve = metal::sign(x) * metal::pow(size * 0.947867298578199f + 0.052132701421801f, 2.4f);
    return {type}3(metal::select(curve, x / 12.92f, size < 0.04045f));
}}
{type}4 coreimage_srgb_to_linear({type}4 s) {{
    {type}4 color = coreimage_unpremultiply(s);
    return coreimage_premultiply({type}4(coreimage_srgb_to_linear(color.rgb), color.a));
}}
"""
    ),
    "linear_to_srgb": (
        """
{type}3 coreimage_linear_to_srgb({type}3 s) {{
    float3 x = float3(s), size = metal::abs(x);
    float3 curve = metal::sign(x) * (metal::pow(size, 1.0f / 2.4f) * 1.055f - 0.055f);
    return {type}3(metal::select(curve, x * 12.92f, size < 0.0031308f));
}}
{type}4 coreimage_linear_to_srgb({type}4 s) {{
    {type}4 color = coreimage_unpremultiply(s);
    return coreimage_premultiply({type}4(coreimage_linear_to_srgb(color.rgb), color.a));
}}
"""
    ),
}
_NEEDS = {
    "srgb_to_linear": ("premultiply", "unpremultiply"),
    "linear_to_srgb": ("premultiply", "unpremultiply"),
}
_TYPES = ("sampler_h", "sampler", "destination", "sample_t", "sample_h")
_VALUES = {"sample_t": "float4", "sample_h": "half4"}


def _namespace_spans(masked, name):
    """The bodies of ``namespace NAME { }`` in ``masked``."""
    spans = []
    for match in re.finditer(rf"\bnamespace\s+{name}\s*\{{", masked):
        end = _closing_brace(masked, match.end() - 1)
        spans.append((match.end(), len(masked) if end is None else end))
    return spans


def _uses(masked):
    """``(start, end, name)`` of each use of a name of Core Image's header."""
    named = "|".join((*_TYPES, *_FUNCTIONS))
    qualified = re.compile(rf"(?<![\w:])(?:::\s*)?coreimage\s*::\s*({named})\b")
    uses = [(*match.span(), match.group(1)) for match in qualified.finditer(masked)]
    spans = _namespace_spans(masked, "coreimage")
    imported = re.search(r"\busing\s+namespace\s+coreimage\s*;", masked)
    if not spans and not imported:
        return uses
    # A type stands before a name, and a function before its arguments.
    bare = re.compile(
        rf"(?<![\w:.])(?:({'|'.join(_TYPES)})(?=\s+[A-Za-z_]|\s*[&,)])|({'|'.join(_FUNCTIONS)})(?=\s*\())"
    )
    for match in bare.finditer(masked):
        inside = any(start <= match.start() < end for start, end in spans)
        name = match.group(1) or match.group(2)
        # Outside the namespace `sampler` is Metal's own.
        if inside or (imported and name != "sampler"):
            uses.append((*match.span(), name))
    return sorted(uses)


def _methods(masked, scalar):
    called = set(re.findall(r"\.\s*(\w+)\s*\(", masked))
    if "coord" in called:
        called.add("transform")
    return "".join(
        f"    {text.format(type=scalar, state=_STATE)}\n"
        for name, text in _SAMPLER_METHODS.items()
        if name in called
    )


def _core_image(code, masked):
    group = re.search(r"\b(?:coreimage\s*::\s*)?group\s*::\s*(\w+)", masked)
    if group:
        raise MetalApplicationTypeError(
            f"Core Image's 'group::{group.group(1)}' writes a block of four pixels, whose places Core Image chooses"
        )
    uses = _uses(masked)
    for start, end, name in reversed(uses):
        code = code[:start] + _VALUES.get(name, f"coreimage_{name}") + code[end:]
    names = {name for _start, _end, name in uses}
    for name in tuple(names):
        names.update(_NEEDS.get(name, ()))
    declared = [_DESTINATION] if "destination" in names else []
    for name, scalar in (("sampler", "float"), ("sampler_h", "half")):
        if name in names:
            declared.append(
                _SAMPLER.format(
                    name=name, type=scalar, methods=_methods(masked, scalar)
                )
            )
    for name, text in _FUNCTIONS.items():
        if name in names:
            types = ("float", "half") if "{type}" in text else ("float",)
            declared.extend(text.format(type=scalar) for scalar in types)
    return code, declared


def _swift_ui(code, masked):
    names = re.compile(r"(?<![\w:])(?:::\s*)?SwiftUI\s*::\s*Layer\b")
    if re.search(r"\busing\s+namespace\s+SwiftUI\s*;", masked):
        names = re.compile(names.pattern + r"|(?<![\w:.])Layer(?=\s+[A-Za-z_]|\s*&)")
    uses = [match.span() for match in names.finditer(masked)]
    for start, end in reversed(uses):
        code = code[:start] + "SwiftUI_Layer" + code[end:]
    return code, [_LAYER] if uses else []


# Their headers are part of Apple's SDKs. No other compiler finds one.
_HEADERS = re.compile(
    r"^[ \t]*#[ \t]*(?:include|import)[ \t]*<(?:SwiftUI|CoreImage)/[^>\n]*>", re.M
)


def declare_application_types(code):
    """``code`` with the types of SwiftUI and Core Image that it uses declared before its first declaration."""
    declared = []
    code = _HEADERS.sub("", code)
    for library, rewrite in (("SwiftUI", _swift_ui), ("coreimage", _core_image)):
        masked = mask_comments_and_literals(code)
        # A program that brings the header has the declarations already.
        if not re.search(rf"\b{library}\b", masked) or _brings(masked, library):
            continue
        code, texts = rewrite(code, masked)
        declared.extend(texts)
        code = re.sub(rf"\busing\s+namespace\s+{library}\s*;", "", code)
    if not declared:
        return code
    first = re.search(r"^[ \t]*(?=[^\s#])", mask_comments_and_literals(code), re.M)
    start = first.start() if first else len(code)
    return code[:start] + "".join(declared) + code[start:]


def _brings(masked, library):
    name = "Layer" if library == "SwiftUI" else "destination"
    return any(
        re.search(rf"\b(?:struct|class)\s+{name}\b", masked[start:end])
        for start, end in _namespace_spans(masked, library)
    )
