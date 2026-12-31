"""Reads of colour attachments in OpenGL and GLSL ES output, through framebuffer fetch where the driver has it.

:mod:`crosstl.translator.semantics.colour_attachment_inputs` reads an attachment as a texture bound at the fragment's own
pixel. That is exact for texels no draw since the last ``glTextureBarrier`` wrote, but overlapping triangles of one draw
are outside it. GL_EXT_shader_framebuffer_fetch reads the attachment in primitive order, as Metal's programmable blending
does: an ``inout`` fragment output holds the attachment's value until the shader writes it.

:func:`write_framebuffer_fetch` writes both forms into rendered OpenGL output. A driver that has the extension defines
its macro and compiles the first, for which the host binds nothing; every other one compiles the texture read::

    #ifdef GL_EXT_shader_framebuffer_fetch
    #extension GL_EXT_shader_framebuffer_fetch : require
    #define CROSSGL_COLOR_OUTPUT inout
    #define CROSSGL_COLOR_INPUT_0 lighting
    #define CROSSGL_COLOR_INPUT_1 cgl_color_input_1
    #else
    #define CROSSGL_COLOR_OUTPUT out
    #define CROSSGL_COLOR_INPUT_0 texelFetch(cgl_color_input_0, ivec2(gl_FragCoord.xy), 0)
    ...
    #endif
    layout(location = 0) CROSSGL_COLOR_OUTPUT vec4 lighting;

An output with fewer components, as in ``float depth``, is read as ``vec4(depth, 0, 0, 1)``.

An attachment the shader reads but does not write gets an ``inout`` output of its own. OpenGL leaves an attachment without
a written output undefined, unlike Metal, so the host turns its colour writes off (``glColorMaski``), with either form;
drivers do drop a write that stores the value just read. OpenGL ES has no texture barrier, so GLSL ES output requires the extension.
"""

from __future__ import annotations

import re

from ..semantics.colour_attachment_inputs import ANNOTATION

__all__ = ["write_framebuffer_fetch"]

_EXTENSION = "GL_EXT_shader_framebuffer_fetch"
_OUTPUT = "CROSSGL_COLOR_OUTPUT"
_VECTORS = {"sampler2D": "vec4", "isampler2D": "ivec4", "usampler2D": "uvec4"}
_FRAGMENT_OUTPUT = re.compile(
    r"^(?P<head>[ \t]*layout\(location = (?P<location>\d+)\) )out "
    r"(?P<type>\w+) (?P<name>\w+)(?P<array>\[[^;]*)?;$",
    re.M,
)


def _outputs(code):
    """The fragment outputs of rendered ``code`` by location; a vertex stage's outputs stay under its stage guard."""
    found = {}
    stage = None
    for line in code.splitlines():
        guard = re.match(r"#ifdef GL_(\w+)_SHADER", line)
        if guard:
            stage = guard.group(1)
        elif line.startswith("#endif"):
            stage = None
        match = _FRAGMENT_OUTPUT.match(line)
        if match and stage in (None, "FRAGMENT"):
            found[int(match.group("location"))] = match
    return found


def _as_vector(name, written, vector, code, fetch):
    """The output ``name`` of type ``written`` as the ``vector`` that ``fetch`` gives, or ``None``.

    An output with fewer components holds only these, so every read has to select among them.
    """
    if written == vector:
        return name
    scalar = {"vec4": "float", "ivec4": "int", "uvec4": "uint"}[vector]
    size = {scalar: 1, f"{vector[:-1]}2": 2, f"{vector[:-1]}3": 3}.get(written)
    if size is None:
        return None
    reads = re.findall(rf"{re.escape(fetch)}(?:\.([xyzw]+)\b)?", code)
    if not all(selected and set(selected) <= set("xyzw"[:size]) for selected in reads):
        return None
    return f"{vector}({', '.join([name, *'0' * (3 - size), '1'])})"


def write_framebuffer_fetch(codegen, ast, code):
    """``code`` with its colour attachment reads written for drivers with and without framebuffer fetch."""
    inputs = (getattr(ast, "annotations", None) or {}).get(ANNOTATION)
    if not inputs or not isinstance(code, str):
        return code
    embedded = bool(re.search(r"^#version \d+ es\b", code, re.M))
    outputs = _outputs(code)
    fetched, sampled = [], []
    for texture, location in inputs.items():
        declaration = re.search(
            rf"^[^\n]*\buniform (?:\w+ )?(\w*sampler2D) {texture};\n", code, re.M
        )
        if declaration is None:
            # The selected entry point does not read this attachment.
            continue
        vector = _VECTORS[declaration.group(1)]
        output = outputs.get(location)
        read = f"CROSSGL_COLOR_INPUT_{location}"
        fetch = f"texelFetch({texture}, ivec2(gl_FragCoord.xy), 0)"
        if output is None:
            place = texture
            own = f"layout(location = {location}) inout {vector} {texture};\n"
        else:
            written = output.group("type")
            name, own = output.group("name"), ""
            place = (
                None
                if output.group("array")
                else _as_vector(name, written, vector, code, fetch)
            )
            if place is None:
                codegen.refuse_lowering(
                    f"colour attachment {location} is read as {vector} and written as {written}"
                    f"{output.group('array') or ''}; an inout fragment output has one type"
                )
                return code
            code = code.replace(
                output.group(),
                f"{output.group('head')}{_OUTPUT} {written} {name};",
            )
        fetched.append(f"#define {read} {place}")
        sampled.append(f"#define {read} {fetch}")
        if embedded:
            replacement = own
        elif own:
            replacement = (
                f"#ifdef {_EXTENSION}\n{own}#else\n{declaration.group()}#endif\n"
            )
        else:
            replacement = f"#ifndef {_EXTENSION}\n{declaration.group()}#endif\n"
        code = code.replace(declaration.group(), replacement).replace(fetch, read)
    if not fetched:
        return code
    masked = sorted(
        location
        for texture, location in inputs.items()
        if location not in outputs and re.search(rf"\b{texture}\b", code)
    )
    note = (
        [
            f"// Read but not written: turn colour writes of attachment {', '.join(map(str, masked))} off (glColorMaski)."
        ]
        if masked
        else []
    )
    require = f"#extension {_EXTENSION} : require"
    if embedded:
        prelude = [require, f"#define {_OUTPUT} inout", *fetched]
    else:
        prelude = [
            f"#ifdef {_EXTENSION}",
            require,
            f"#define {_OUTPUT} inout",
            *fetched,
            "#else",
            "// Without framebuffer fetch, bind each attachment read here as a texture too, and call glTextureBarrier",
            "// before every draw that covers pixels written since the last call.",
            f"#define {_OUTPUT} out",
            *sampled,
            "#endif",
        ]
    # A comment for the host may stand before the version, which stays the first directive.
    version = re.search(r"^#version[^\n]*\n", code, re.M).end()
    return code[:version] + "\n".join([*note, *prelude, code[version:]])
