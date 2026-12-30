"""Draws with the shaders of a program that CrossTL translated, to see which values arrive in the fragment shader.

:func:`linked_pixels` translates a program, compiles its stages to SPIR-V with the target's compiler and draws one
triangle over a 4 x 4 image on the host's Vulkan driver.
"""

import re
import struct
import subprocess

import pytest

import crosstl
from tests.conformance import toolchains
from tests.test_translator.test_memory_pointers import _vulkan_runtime

STAGES = {"vertex": "vert", "geometry": "geom", "fragment": "frag"}
LINK_TARGETS = ("vulkan", "opengl", "directx", "slang", "wgsl", "metal")
_PROFILES = {"vertex": "vs_6_0", "geometry": "gs_6_0", "fragment": "ps_6_0"}
_ENTRIES = {"vertex": "VSMain", "geometry": "GSMain", "fragment": "PSMain"}


def _run(name, *arguments):
    tool = toolchains.tool(name)
    if not tool.available:
        pytest.skip(tool.reason)
    result = subprocess.run(
        [*map(str, tool.command), *map(str, arguments)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def translated(tmp_path, source, suffix, target):
    """``source`` in ``target``; the vertex indices of a D3D draw start at 0 here."""
    path = tmp_path / f"source{suffix}"
    path.write_text(source)
    options = {"zero_base_vertex": True} if suffix in (".hlsl", ".slang") else {}
    return crosstl.translate(
        str(path), target, format_output=False, source_options=options
    )


def _one_stage(assembly, stage):
    """``assembly`` with the entry point of ``stage`` only, called ``main``."""
    lines, kept = assembly.split("\n"), []
    entry = re.compile(r'\s*OpEntryPoint (\w+) (%\S+) "[^"]*"(.*)')
    others = {
        found[2]
        for found in map(entry.match, lines)
        if found and found[1] != stage.capitalize()
    }
    for line in lines:
        words = line.split()
        if words[:1] == ["OpExecutionMode"] and words[1] in others:
            continue
        found = entry.match(line)
        if found and found[2] in others:
            continue
        if found:
            line = f'OpEntryPoint {found[1]} {found[2]} "main"{found[3]}'
        kept.append(line)
    return "\n".join(kept)


def _spirv(tmp_path, code, target, stage):
    """The path of ``code``'s stage as SPIR-V, whose entry point is called ``main``."""
    module, text = tmp_path / f"{stage}.spv", tmp_path / f"{stage}.spvasm"
    written = tmp_path / f"{stage}.{target}"
    if target == "opengl":
        code = code.replace("gl_VertexID", "gl_VertexIndex")
    written.write_text(code)
    if target == "vulkan":
        text.write_text(_one_stage(code, stage))
    elif target == "opengl":
        kind = STAGES[stage]
        _run("glslangValidator", "-V", "-S", kind, written, "-o", module)
    elif target == "directx":
        profile, entry = _PROFILES[stage], _ENTRIES[stage]
        renamed = "-fspv-entrypoint-name=main"
        _run(
            "dxc", "-spirv", renamed, "-T", profile, "-E", entry, written, "-Fo", module
        )
    elif target == "slang":
        named = rf'\[shader\("{stage}"\)\]\s*\w+\s+(\w+)\s*\('
        entry = re.search(named, code)[1]
        arguments = ("-target", "spirv", "-entry", entry, "-stage", stage)
        _run("slangc", written, *arguments, "-o", module)
    else:
        _run("naga", written, module)
        text.write_text(_one_stage(_run("spirv-dis", "--raw-id", module), stage))
    if text.exists():
        _run("spirv-as", "--target-env", "vulkan1.2", text, "-o", module)
    if target == "vulkan":
        _run("spirv-val", "--target-env", "vulkan1.2", module)
    return module


def _link_by_semantic(tmp_path, modules):
    """Give the inputs of the second of DXC's shaders the locations of the outputs with the same semantics.

    Direct3D links by semantic, while DXC numbers the locations of its SPIR-V in the order of each shader.
    """
    texts, tables = [], []
    for module, side in zip(modules, ("out", "in")):
        text = _run("spirv-dis", "--raw-id", module)
        semantics = {
            found[1]: (found[2].upper(), int(found[3] or 0))
            for found in re.finditer(
                rf'OpName (%\S+) "{side}\.var\.([^"]+?)(\d*)"', text
            )
        }
        places = re.findall(r"OpDecorate (%\S+) Location (\d+)", text)
        tables.append(
            {
                semantics[each]: (each, int(at))
                for each, at in places
                if each in semantics
            }
        )
        texts.append(text)
    written, read = tables
    text = texts[1]
    for (name, index), (each, location) in read.items():
        # An array covers the indices after its own.
        first = max(at for other, at in written if other == name and at <= index)
        linked = written[name, first][1] + index - first
        old, new = (f"OpDecorate {each} Location {at}\n" for at in (location, linked))
        text = text.replace(old, new)
    path = tmp_path / "linked.spvasm"
    path.write_text(text)
    numbers = "--preserve-numeric-ids"
    _run("spirv-as", numbers, "--target-env", "vulkan1.2", path, "-o", modules[1])


def linked_pixels(tmp_path, sources, target):
    """The pixels that ``sources`` draw in ``target``: ``{".hlsl": program}``, or ``{".vert": ..., ".frag": ...}``.

    A program with a function ``GSMain`` draws points, of which that geometry shader makes triangles.
    """
    environment = _vulkan_runtime()
    if environment is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    has_geometry = any("GSMain" in source for source in sources.values())
    codes = {
        suffix: translated(tmp_path, source, suffix, target)
        for suffix, source in sources.items()
    }
    if target == "metal":
        # No compiler for Metal here: read it again.
        codes = {
            suffix: translated(tmp_path, code, ".metal", "vulkan")
            for suffix, code in codes.items()
        }
        target = "vulkan"
    whole = next(iter(codes.values()))
    modules = [
        _spirv(tmp_path, codes.get(f".{short}", whole), target, stage)
        for stage, short in STAGES.items()
        if stage != "geometry" or has_geometry
    ]
    if target == "directx":
        for pair in zip(modules, modules[1:]):
            _link_by_semantic(tmp_path, pair)
    image = tmp_path / "pixels.bin"
    vertex, *geometry, fragment = modules
    mode = "--capture-vertices" if geometry else "--draw"
    runner = environment["CROSSTL_CONFORMANCE_VKRUN"]
    result = subprocess.run(
        [runner, mode, vertex, fragment, "main", image, *geometry],
        env=environment,
        capture_output=True,
        text=True,
    )
    assert result.stdout.startswith("ok"), result.stdout + result.stderr
    pixels = list(struct.iter_unpack("<4f", image.read_bytes()))
    # The capture draws the second row only, once for each of its pixels.
    return pixels[4:8] if geometry else pixels
